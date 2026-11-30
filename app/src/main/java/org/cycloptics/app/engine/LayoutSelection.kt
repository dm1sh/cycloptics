package org.cycloptics.app.engine

/**
 * Layout candidates, their default selection, and how the Markdown is assembled
 * from them.
 *
 * Deliberately free of Android types: the box is plain floats rather than
 * `RectF`, so the selection rules and the assembly order can be tested on the
 * host. Those two things decide what the user actually gets, and getting them
 * wrong silently drops text.
 */

/** Axis-aligned box in source-image pixels. */
data class LayoutBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top
}

/**
 * One detected rectangle. [id] is stable for the lifetime of a run so the UI can
 * toggle it and the engine can recognise which one is meant.
 */
data class LayoutCandidate(
    val id: Int,
    val label: String,
    val score: Float,
    val box: LayoutBox,
    val order: Int,
    val enabled: Boolean,
)

/**
 * Everything the layout tab needs for one page.
 *
 * The preview is stored as JPEG bytes rather than a Bitmap: a 30-page document
 * would otherwise hold 30 full-size bitmaps alive for the whole run. Bytes are
 * two orders of magnitude smaller and the UI decodes only the page it shows.
 */
class LayoutPage(
    val pageIndex: Int,
    val width: Int,
    val height: Int,
    val previewJpeg: ByteArray,
    val candidates: List<LayoutCandidate>,
) {
    /**
     * Same page, new reading order. [pageIndex] and every candidate's [id] are
     * deliberately untouched: ids were assigned from the source page and the
     * detection index, so they survive reordering and the ViewModel's block map
     * stays valid. Re-deriving ids from list position would silently swap the
     * text of two regions.
     */
    fun withCandidates(reordered: List<LayoutCandidate>): LayoutPage =
        LayoutPage(pageIndex, width, height, previewJpeg, reordered)
}

/** Pure list moves, shared by the region rows and the page cards. */
object Reorder {
    fun <T> move(list: List<T>, from: Int, to: Int): List<T> {
        if (from !in list.indices || to !in list.indices || from == to) return list
        val out = list.toMutableList()
        out.add(to, out.removeAt(from))
        return out
    }

    /** One step in [direction], clamped at the ends. Returns the same list if it cannot move. */
    fun <T> step(list: List<T>, index: Int, direction: Int): List<T> =
        move(list, index, (index + direction).coerceIn(0, (list.size - 1).coerceAtLeast(0)))

    fun indexOfId(page: LayoutPage, regionId: Int): Int =
        page.candidates.indexOfFirst { it.id == regionId }
}

/**
 * The types a region can be changed to.
 *
 * The label is not cosmetic: it selects the recognition task, the token budget
 * and how the raw output is rendered. Retyping a table the detector called "text"
 * is the difference between a Markdown table and a paragraph of OTSL tokens.
 */
object RegionTypes {

    /** Most useful first; the tail is the rest of the PP-DocLayoutV3 classes. */
    val CHOICES: List<String> = listOf(
        "text", "doc_title", "paragraph_title", "table",
        "display_formula", "inline_formula", "chart", "seal", "image",
        "abstract", "algorithm", "aside_text", "figure_title", "footnote",
        "formula_number", "reference", "reference_content", "vertical_text",
        "header", "footer", "number", "content",
        "header_image", "footer_image", "vision_footnote",
        LayoutRules.WHOLE_PAGE,
    )

    fun describe(label: String): String = when (label) {
        "text" -> "Read as plain text"
        "doc_title" -> "Read as a top-level heading"
        "paragraph_title" -> "Read as a sub-heading"
        "table" -> "Read as a table and convert to Markdown"
        "display_formula" -> "Read as a block formula"
        "inline_formula" -> "Read as an inline formula"
        "chart" -> "Read as a chart"
        "seal" -> "Read as a stamp or seal"
        LayoutRules.WHOLE_PAGE -> "Read the whole page in one pass"
        in LayoutRules.IMAGE_LABELS -> "Keep as an image, do not read"
        in LayoutRules.FURNITURE -> "Page furniture: short budget, off by default"
        else -> "Read as plain text"
    }
}

/**
 * Which region to read next.
 *
 * A scan rather than a fixed list, and that is the whole point: it is re-evaluated
 * after every region, so a rectangle ticked mid-run — or long after the run
 * finished — is picked up, and a reorder takes effect immediately. Nothing is
 * captured up front, so nothing can go stale.
 *
 * Document order wins: pages in their current order, then regions in theirs.
 */
object WorkQueue {
    fun nextRegion(
        pages: List<LayoutPage>,
        queued: Set<Int>,
        read: Set<Int>,
    ): Pair<LayoutPage, LayoutCandidate>? {
        for (p in pages) {
            for (c in p.candidates) {
                if (c.id in queued && c.id !in read) return p to c
            }
        }
        return null
    }
}

/**
 * Turns a tap on the zoomed preview into a region id.
 *
 * Kept free of Android types so the coordinate maths can be tested on the host:
 * getting it wrong means tapping one rectangle toggles another, which is worse
 * than not being able to tap at all.
 */
object LayoutHitTest {

    /**
     * Inverts the preview transform and the letterbox fit, giving a point in
     * source-image pixels, or null when the tap landed outside the image.
     *
     * The graphicsLayer pivots about the centre of the view, so a point maps as
     * `screen = centre + (local - centre) * scale + translation`. This is the
     * inverse of that, then of the ContentScale.Fit letterbox.
     */
    fun imagePoint(
        tapX: Float,
        tapY: Float,
        viewW: Float,
        viewH: Float,
        scale: Float,
        translationX: Float,
        translationY: Float,
        pageW: Int,
        pageH: Int,
    ): FloatArray? {
        if (viewW <= 0f || viewH <= 0f || pageW <= 0 || pageH <= 0 || scale <= 0f) return null
        val cx = viewW / 2f
        val cy = viewH / 2f
        val localX = cx + (tapX - cx - translationX) / scale
        val localY = cy + (tapY - cy - translationY) / scale
        val fit = minOf(viewW / pageW, viewH / pageH)
        if (fit <= 0f) return null
        val dx = (viewW - pageW * fit) / 2f
        val dy = (viewH - pageH * fit) / 2f
        val ix = (localX - dx) / fit
        val iy = (localY - dy) / fit
        if (ix < 0f || iy < 0f || ix > pageW || iy > pageH) return null
        return floatArrayOf(ix, iy)
    }

    /**
     * The region a tap belongs to, or null.
     *
     * Two rules matter. The caption strip at the top of a box is **not** a click
     * target — it is a label, and tapping it to toggle was a mis-hit. And when
     * boxes overlap, the smallest one wins, so a small rectangle sitting inside a
     * large one stays reachable.
     *
     * [captionBand] is the caption height in source-image pixels. It is capped at
     * half the box height so a short box does not become entirely unclickable.
     */
    /**
     * Zoom and pan that frames one box, for "tap a row to see its region".
     *
     * Returns [scale, translationX, translationY] for the same centre-pivoted
     * graphicsLayer that [imagePoint] inverts, or null when the view is not
     * measured yet. [margin] leaves breathing room so the box is not flush
     * against the edges.
     */
    fun frameBox(
        box: LayoutBox,
        pageW: Int,
        pageH: Int,
        viewW: Float,
        viewH: Float,
        maxScale: Float = 8f,
        margin: Float = 0.65f,
    ): FloatArray? {
        if (viewW <= 0f || viewH <= 0f || pageW <= 0 || pageH <= 0) return null
        val fit = minOf(viewW / pageW, viewH / pageH)
        if (fit <= 0f) return null
        val bw = box.width * fit
        val bh = box.height * fit
        if (bw <= 0f || bh <= 0f) return floatArrayOf(1f, 0f, 0f)
        val scale = (minOf(viewW / bw, viewH / bh) * margin).coerceIn(1f, maxScale)
        val dx = (viewW - pageW * fit) / 2f
        val dy = (viewH - pageH * fit) / 2f
        // Box centre in the untransformed view space.
        val lx = dx + (box.left + box.right) / 2f * fit
        val ly = dy + (box.top + box.bottom) / 2f * fit
        val cx = viewW / 2f
        val cy = viewH / 2f
        // screen = c + (local - c) * scale + t; asking for screen == c gives this.
        val mx = (scale - 1f) * cx
        val my = (scale - 1f) * cy
        val tx = (-(lx - cx) * scale).coerceIn(-mx, mx)
        val ty = (-(ly - cy) * scale).coerceIn(-my, my)
        return floatArrayOf(scale, tx, ty)
    }

    fun hit(
        candidates: List<LayoutCandidate>,
        x: Float,
        y: Float,
        captionBand: Float,
    ): Int? {
        var best: LayoutCandidate? = null
        var bestArea = Float.MAX_VALUE
        for (c in candidates) {
            val b = c.box
            if (x < b.left || x > b.right || y < b.top || y > b.bottom) continue
            val band = minOf(captionBand, b.height * 0.5f)
            if (band > 0f && y < b.top + band) continue
            val area = b.width * b.height
            if (area < bestArea) {
                bestArea = area
                best = c
            }
        }
        return best?.id
    }
}

/** What the engine asks before spending time on a region. */
fun interface RegionSelection {
    fun isEnabled(id: Int): Boolean
}

object LayoutRules {

    /** Running heads, footers, page numbers and the contents block. */
    val FURNITURE = setOf("header", "footer", "number", "content")

    /** Regions kept as an image instead of being read. */
    val IMAGE_LABELS = setOf("image", "header_image", "footer_image", "vision_footnote")

    /**
     * Detections are collected down to this floor, far below the display
     * threshold, so the layout tab can show what the detector actually saw and
     * let the user rescue a title the threshold would have dropped. A real
     * device run scored a doc_title at 0.37 and silently discarded it.
     */
    const val DETECTION_FLOOR = 0.05f

    /** Label for the synthetic whole-page region used when nothing is detected. */
    const val WHOLE_PAGE = "whole page"

    /**
     * The selection the user starts with, identical to the previous automatic
     * behaviour: everything at or above the threshold, minus page furniture. If
     * that leaves nothing, fall back to every non-furniture region rather than
     * reading the whole page in one expensive encode.
     */
    fun defaultSelection(
        candidates: List<LayoutCandidate>,
        threshold: Float,
        dropFurniture: Boolean,
    ): List<LayoutCandidate> {
        fun furniture(label: String) = dropFurniture && label in FURNITURE
        val strict = candidates.map {
            it.copy(enabled = it.score >= threshold && !furniture(it.label))
        }
        if (strict.any { it.enabled }) return strict
        return candidates.map { it.copy(enabled = !furniture(it.label)) }
    }
}

/**
 * Builds the document from per-region blocks and the live selection.
 *
 * The ViewModel owns this rather than the engine, so toggling a rectangle
 * re-assembles the Markdown immediately — including removing text that was
 * already read, and restoring it without reading the page again.
 */
object MarkdownAssembly {

    /**
     * A one-line preview of a region's text for its row in the layout list, so a
     * read region can be identified without leaving the tab.
     *
     * Markdown scaffolding is stripped because a row showing `$$` or `![Figure](…)`
     * tells the user nothing. An image region has no text, so it says so.
     */
    fun snippet(block: String, max: Int = 90): String {
        val t = block.trim()
        if (t.isEmpty()) return ""
        if (t.startsWith("![")) return "figure"
        val plain = t
            .replace(Regex("^#{1,6}\\s*"), "")
            .replace("$$", "")
            .replace("**", "")
            .replace(Regex("\\s+"), " ")
            .trim()
        if (plain.isEmpty()) return ""
        return if (plain.length <= max) plain else plain.take((max - 1).coerceAtLeast(1)) + "…"
    }

    fun page(
        page: LayoutPage,
        blocks: Map<Int, String>,
        enabled: Map<Int, Boolean>,
    ): String = page.candidates
        .filter { enabled[it.id] ?: it.enabled }
        .mapNotNull { blocks[it.id]?.trim()?.takeIf { s -> s.isNotEmpty() } }
        .joinToString("\n\n")

    fun document(
        pages: List<LayoutPage>,
        blocks: Map<Int, String>,
        enabled: Map<Int, Boolean>,
        /**
         * Passed in rather than derived from pages.size: during a run the pages
         * arrive one at a time, and deriving it would drop the page markers on
         * page 1 of a long document and then add them back on page 2.
         */
        multiPage: Boolean = pages.size > 1,
    ): String {
        // Numbered by position in the assembled document, not by source page:
        // after the user reorders pages, "page 1" has to mean the first page of
        // the output. The source index is kept only when it differs, so a
        // reordered document is still traceable back to the file it came from.
        return pages.mapIndexed { i, p ->
            val body = page(p, blocks, enabled)
            if (!multiPage) {
                body
            } else {
                val src = if (p.pageIndex != i) " (source ${p.pageIndex + 1})" else ""
                "<!-- page ${i + 1}$src -->\n\n$body"
            }
        }.filter { it.isNotBlank() }.joinToString("\n\n---\n\n")
    }
}
