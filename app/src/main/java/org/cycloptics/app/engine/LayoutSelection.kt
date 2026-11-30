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
)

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
        val multi = multiPage
        return pages.map { p ->
            val body = page(p, blocks, enabled)
            if (multi) "<!-- page ${p.pageIndex + 1} -->\n\n$body" else body
        }.filter { it.isNotBlank() }.joinToString("\n\n---\n\n")
    }
}
