import kotlin.math.abs
import org.cycloptics.app.markdown.InlineMath
import org.cycloptics.app.engine.LayoutBox
import org.cycloptics.app.engine.LayoutCandidate
import org.cycloptics.app.engine.LayoutPage
import org.cycloptics.app.engine.LayoutRules
import org.cycloptics.app.engine.LayoutHitTest
import org.cycloptics.app.engine.MarkdownAssembly
import org.cycloptics.app.engine.RegionTypes
import org.cycloptics.app.engine.Reorder
import org.cycloptics.app.engine.WorkQueue

/**
 * Selection defaults and Markdown assembly, checked against the scores from real
 * device runs. Those two runs are the reason the layout tab exists:
 *
 *   1457x2048 -> [doc_title:0.37, header:0.42, text:0.30, text:0.52, text:0.62,
 *                 text:0.32, text:0.80]  kept 3, silently dropped the title
 *   2424x1080 -> [text:0.41, text:0.40, content:0.54, text:0.38, text:0.39,
 *                 text:0.35, text:0.38, text:0.47]  kept 7 via the relaxed rule
 *
 *   kotlinc app/src/main/java/org/cycloptics/app/engine/LayoutSelection.kt \
 *           tests/layout_selection_check.kt -include-runtime -d layout.jar
 *   java -jar layout.jar
 */
private var fails = 0

private fun check(label: String, ok: Boolean, extra: String = "") {
    println("$label -> ${if (ok) "PASS" else "FAIL"}${if (extra.isEmpty()) "" else " ($extra)"}")
    if (!ok) fails++
}

private fun cand(id: Int, label: String, score: Float, order: Int = id) =
    LayoutCandidate(id, label, score, LayoutBox(0f, 0f, 100f, 40f), order, enabled = false)

private fun page(index: Int, candidates: List<LayoutCandidate>) =
    LayoutPage(index, 1000, 1400, ByteArray(0), candidates)

fun main() {
    val threshold = 0.5f

    // ---- the document-title run ----
    val docRun = listOf(
        cand(0, "doc_title", 0.37f),
        cand(1, "header", 0.42f),
        cand(2, "text", 0.30f),
        cand(3, "text", 0.52f),
        cand(4, "text", 0.62f),
        cand(5, "text", 0.32f),
        cand(6, "text", 0.80f),
    )
    val docSel = LayoutRules.defaultSelection(docRun, threshold, dropFurniture = true)
    println("document page (threshold 0.50):")
    check("  keeps exactly the 3 the device kept", docSel.count { it.enabled } == 3,
        docSel.filter { it.enabled }.joinToString { "${it.label}:${it.score}" })
    check("  the 0.37 title is off by default", !docSel[0].enabled)
    check("  but it is still present, so it can be switched on", docSel.size == 7)
    check("  furniture stays off", !docSel[1].enabled)
    check("  enabling the title is a one-flag change",
        docSel.map { if (it.id == 0) it.copy(enabled = true) else it }.count { it.enabled } == 4)

    // ---- the screenshot run, where nothing clears the threshold ----
    val shotRun = listOf(
        cand(0, "text", 0.41f), cand(1, "text", 0.40f), cand(2, "content", 0.54f),
        cand(3, "text", 0.38f), cand(4, "text", 0.39f), cand(5, "text", 0.35f),
        cand(6, "text", 0.38f), cand(7, "text", 0.47f),
    )
    val shotSel = LayoutRules.defaultSelection(shotRun, threshold, dropFurniture = true)
    println("\nscreenshot page (nothing above threshold):")
    check("  falls back to the 7 the device kept", shotSel.count { it.enabled } == 7)
    check("  the content block is still dropped as furniture", !shotSel[2].enabled)
    // Keeping furniture makes content:0.54 eligible, so the strict rule now has a
    // winner and the relaxed fallback no longer applies: exactly one region.
    val keepFurniture = LayoutRules.defaultSelection(shotRun, threshold, dropFurniture = false)
    check("  keeping furniture lets the 0.54 content block through", keepFurniture[2].enabled)
    check("  and the strict rule then applies, not the relaxed one",
        keepFurniture.count { it.enabled } == 1, "${keepFurniture.count { it.enabled }} enabled")

    // ---- detection floor ----
    println("\ndetection floor:")
    check("  floor is far below the display threshold", LayoutRules.DETECTION_FLOOR < threshold)
    check("  floor still excludes pure noise", LayoutRules.DETECTION_FLOOR > 0f)

    // ---- assembly ----
    println("\nmarkdown assembly:")
    val p0 = page(0, docSel)
    val blocks = mapOf(0 to "# Title", 3 to "first", 4 to "second", 6 to "third")
    val enabled = docSel.associate { it.id to it.enabled }

    val base = MarkdownAssembly.document(listOf(p0), blocks, enabled)
    check("  only selected regions appear", base == "first\n\nsecond\n\nthird", base.replace("\n", "\\n"))
    check("  the dropped title is absent", !base.contains("# Title"))

    val withTitle = MarkdownAssembly.document(listOf(p0), blocks, enabled + (0 to true))
    check("  enabling a region adds its text", withTitle.startsWith("# Title"))
    check("  reading order is kept, not map order",
        withTitle == "# Title\n\nfirst\n\nsecond\n\nthird", withTitle.replace("\n", "\\n"))

    val offAgain = MarkdownAssembly.document(listOf(p0), blocks, enabled + (0 to true) + (4 to false))
    check("  disabling removes text already read", !offAgain.contains("second"))
    check("  the block is retained, so re-enabling needs no re-read",
        MarkdownAssembly.document(listOf(p0), blocks, enabled + (0 to true) + (4 to true)) == withTitle)

    val allOff = MarkdownAssembly.document(listOf(p0), blocks, enabled.mapValues { false })
    check("  everything off yields an empty document", allOff.isEmpty())

    val blankBlocks = mapOf(3 to "   ", 4 to "kept")
    check("  blank blocks are skipped, not emitted as empty paragraphs",
        MarkdownAssembly.document(listOf(p0), blankBlocks, enabled) == "kept")

    // ---- multi-page ----
    println("\nmulti-page:")
    val p1 = page(1, listOf(cand(10000, "text", 0.9f)))
    val twoPages = listOf(p0, p1)
    val multiBlocks = blocks + (10000 to "page two text")
    val multiEnabled = enabled + (10000 to true)
    val multi = MarkdownAssembly.document(twoPages, multiBlocks, multiEnabled, multiPage = true)
    check("  pages are marked", multi.contains("<!-- page 1 -->") && multi.contains("<!-- page 2 -->"))
    check("  pages are separated", multi.contains("\n\n---\n\n"))
    check("  page two content survives", multi.contains("page two text"))
    // The flag is passed in because pages arrive one at a time during a run.
    val firstOnly = MarkdownAssembly.document(listOf(p0), blocks, enabled, multiPage = true)
    check("  page 1 keeps its marker while page 2 is still pending",
        firstOnly.startsWith("<!-- page 1 -->"))
    val single = MarkdownAssembly.document(listOf(p0), blocks, enabled, multiPage = false)
    check("  a single-page document has no marker", !single.contains("<!-- page"))

    // ---- reordering: ids must not follow list position ----
    println("\nreordering (ids must not follow position):")
    val ra = LayoutCandidate(101, "text", 0.9f, LayoutBox(0f, 0f, 10f, 10f), 0, true)
    val rb = LayoutCandidate(102, "text", 0.8f, LayoutBox(0f, 20f, 10f, 30f), 1, true)
    val rc = LayoutCandidate(103, "text", 0.7f, LayoutBox(0f, 40f, 10f, 50f), 2, true)
    val rp = LayoutPage(0, 100, 100, ByteArray(0), listOf(ra, rb, rc))
    val rblocks = mapOf(101 to "first", 102 to "second", 103 to "third")
    val allOn = mapOf(101 to true, 102 to true, 103 to true)
    val moved = rp.withCandidates(Reorder.move(rp.candidates, 2, 0))
    check("  ids are unchanged by a move", moved.candidates.map { it.id } == listOf(103, 101, 102))
    check("  markdown follows the new order",
        MarkdownAssembly.page(moved, rblocks, allOn) == "third\n\nfirst\n\nsecond",
        MarkdownAssembly.page(moved, rblocks, allOn))
    check("  each id still maps to its own text",
        rblocks[moved.candidates.first().id] == "third")
    check("  a move to the same index is a no-op", Reorder.move(rp.candidates, 1, 1) == rp.candidates)
    check("  out-of-range moves are ignored", Reorder.move(rp.candidates, 0, 9) == rp.candidates)
    check("  step clamps at the start", Reorder.step(rp.candidates, 0, -1) == rp.candidates)
    check("  step clamps at the end", Reorder.step(rp.candidates, 2, 1) == rp.candidates)
    check("  step moves one place", Reorder.step(rp.candidates, 0, 1).map { it.id } == listOf(102, 101, 103))
    val rpages = listOf(rp, LayoutPage(1, 100, 100, ByteArray(0), listOf(ra)))
    check("  pages reorder too", Reorder.move(rpages, 1, 0).map { it.pageIndex } == listOf(1, 0))
    check("  the page marker follows document position, not source index",
        MarkdownAssembly.document(Reorder.move(rpages, 1, 0), mapOf(101 to "x"), allOn, multiPage = true)
            .startsWith("<!-- page 1"),
        MarkdownAssembly.document(Reorder.move(rpages, 1, 0), mapOf(101 to "x"), allOn, multiPage = true)
            .lineSequence().first())

    // ---- tap hit testing ----
    println("\ntap hit testing:")
    val big = LayoutCandidate(1, "text", 0.9f, LayoutBox(0f, 0f, 100f, 100f), 0, true)
    val small = LayoutCandidate(2, "title", 0.4f, LayoutBox(40f, 40f, 60f, 60f), 1, true)
    val cands = listOf(big, small)
    check("  a tap inside the small box picks the small one",
        LayoutHitTest.hit(cands, 50f, 50f) == 2)
    check("  a tap outside it picks the enclosing box",
        LayoutHitTest.hit(cands, 10f, 80f) == 1)
    // The caption sits inside the box, so tapping it selects that box.
    check("  a tap on the small box's caption selects it",
        LayoutHitTest.hit(cands, 50f, 42f) == 2)
    check("  a tap on the big box's caption selects it",
        LayoutHitTest.hit(cands, 10f, 3f) == 1)
    check("  a tap outside every box hits nothing",
        LayoutHitTest.hit(cands, 200f, 200f) == null)
    val short = LayoutCandidate(3, "text", 0.9f, LayoutBox(0f, 0f, 100f, 8f), 0, true)
    check("  a short box is tappable anywhere inside it",
        LayoutHitTest.hit(listOf(short), 50f, 6f) == 3)

    // ---- zoom coordinate inversion ----
    println("\nzoom coordinate inversion:")
    // 200x100 view showing a 100x100 page: fit=1, letterboxed 50px each side.
    val unzoomed = LayoutHitTest.imagePoint(100f, 50f, 200f, 100f, 1f, 0f, 0f, 100, 100)
    check("  unzoomed centre maps to page centre",
        unzoomed != null && abs(unzoomed[0] - 50f) < 0.01f && abs(unzoomed[1] - 50f) < 0.01f,
        unzoomed?.toList().toString())
    check("  a tap in the letterbox is outside the page",
        LayoutHitTest.imagePoint(10f, 50f, 200f, 100f, 1f, 0f, 0f, 100, 100) == null)
    val zoomed = LayoutHitTest.imagePoint(100f, 50f, 200f, 100f, 2f, 0f, 0f, 100, 100)
    check("  zoom keeps the pivot fixed",
        zoomed != null && abs(zoomed[0] - 50f) < 0.01f && abs(zoomed[1] - 50f) < 0.01f,
        zoomed?.toList().toString())
    val zoff = LayoutHitTest.imagePoint(110f, 50f, 200f, 100f, 2f, 0f, 0f, 100, 100)
    check("  zoom scales the offset", zoff != null && abs(zoff[0] - 55f) < 0.01f, zoff?.toList().toString())
    // Panning 20 screen px right moves the content right, so a tap at the view
    // centre now sits 20/2 = 10 page px left of the page centre: 50 - 10 = 40.
    val panned = LayoutHitTest.imagePoint(100f, 50f, 200f, 100f, 2f, 20f, 0f, 100, 100)
    check("  pan is inverted too", panned != null && abs(panned[0] - 40f) < 0.01f, panned?.toList().toString())
    check("  a reorder keeps the source page traceable",
        MarkdownAssembly.document(Reorder.move(rpages, 1, 0), mapOf(101 to "x"), allOn, multiPage = true)
            .contains("(source 2)"))
    check("  a zero-size view is rejected",
        LayoutHitTest.imagePoint(1f, 1f, 0f, 0f, 1f, 0f, 0f, 100, 100) == null)

    // ---- the work queue ----
    println("\nwork queue:")
    val q1 = LayoutCandidate(201, "text", 0.9f, LayoutBox(0f, 0f, 10f, 10f), 0, true)
    val q2 = LayoutCandidate(202, "text", 0.8f, LayoutBox(0f, 20f, 10f, 30f), 1, true)
    val qp1 = LayoutPage(0, 100, 100, ByteArray(0), listOf(q1, q2))
    val q3 = LayoutCandidate(301, "text", 0.9f, LayoutBox(0f, 0f, 10f, 10f), 0, true)
    val qp2 = LayoutPage(1, 100, 100, ByteArray(0), listOf(q3))
    val qpages = listOf(qp1, qp2)
    val allQueued = setOf(201, 202, 301)
    check("  first queued region of the first page goes first",
        WorkQueue.nextRegion(qpages, allQueued, emptySet())?.second?.id == 201)
    check("  already-read regions are skipped",
        WorkQueue.nextRegion(qpages, allQueued, setOf(201))?.second?.id == 202)
    check("  unqueued regions are skipped",
        WorkQueue.nextRegion(qpages, setOf(301), emptySet())?.second?.id == 301)
    check("  page order is respected",
        WorkQueue.nextRegion(qpages, allQueued, setOf(201, 202))?.second?.id == 301)
    check("  region order inside a page is respected after a reorder",
        WorkQueue.nextRegion(
            listOf(qp1.withCandidates(Reorder.move(qp1.candidates, 1, 0)), qp2),
            allQueued, emptySet(),
        )?.second?.id == 202)
    check("  page reorder changes which page is read first",
        WorkQueue.nextRegion(Reorder.move(qpages, 1, 0), allQueued, emptySet())?.second?.id == 301)
    check("  nothing queued yields no work",
        WorkQueue.nextRegion(qpages, emptySet(), emptySet()) == null)
    check("  everything read yields no work",
        WorkQueue.nextRegion(qpages, allQueued, allQueued) == null)
    // The requirement that motivated the scan. 202 was unticked for the whole
    // run, so it was never read; ticking it after the run finished must queue it.
    val runFinishedHavingReadOthers = setOf(201, 301)
    check("  a region ticked after everything finished is still picked up",
        WorkQueue.nextRegion(qpages, allQueued, runFinishedHavingReadOthers)?.second?.id == 202)
    // And the converse: re-ticking something already read restores its block
    // without reading the image again, so it must NOT be handed back as work.
    check("  re-ticking an already-read region does not re-read it",
        WorkQueue.nextRegion(qpages, allQueued, allQueued) == null)
    check("  a removed page contributes no work",
        WorkQueue.nextRegion(listOf(qp2), allQueued, setOf(301)) == null)

    // ---- region types ----
    println("\nregion types:")
    // The 25 PP-DocLayoutV3 classes, in model index order. Every one must be
    // offered, or a mis-detected region cannot be corrected to its real class.
    val detectorLabels = listOf(
        "abstract", "algorithm", "aside_text", "chart", "content",
        "display_formula", "doc_title", "figure_title", "footer", "footer_image",
        "footnote", "formula_number", "header", "header_image", "image",
        "inline_formula", "number", "paragraph_title", "reference", "reference_content",
        "seal", "table", "text", "vertical_text", "vision_footnote",
    )
    val offered = RegionTypes.CHOICES.toSet()
    check("  every detector class can be chosen", offered.containsAll(detectorLabels),
        (detectorLabels - offered).toString())
    check("  the whole-page fallback can be chosen", LayoutRules.WHOLE_PAGE in offered)
    check("  no duplicate choices", RegionTypes.CHOICES.size == offered.size)
    check("  every choice is described", RegionTypes.CHOICES.all { RegionTypes.describe(it).isNotBlank() })
    check("  an image type says it is not read",
        RegionTypes.describe("image").contains("not read"))
    check("  a table says it becomes Markdown", RegionTypes.describe("table").contains("Markdown"))
    check("  furniture is flagged as furniture", RegionTypes.describe("header").contains("furniture"))

    // ---- zoom-to-region framing ----
    println("\nzoom to a region:")
    // 200x100 view, 100x100 page: fit=1, letterboxed 50px left/right.
    val centred = LayoutHitTest.frameBox(LayoutBox(40f, 40f, 60f, 60f), 100, 100, 200f, 100f)
    check("  a centred box needs no pan",
        centred != null && abs(centred[1]) < 0.01f && abs(centred[2]) < 0.01f,
        centred?.toList().toString())
    check("  the box is enlarged to fill the view",
        centred != null && centred[0] > 3f && centred[0] < 4f, centred?.toList().toString())
    // Round trip: framing then tapping the view centre must land on the box centre.
    val back = LayoutHitTest.imagePoint(
        100f, 50f, 200f, 100f, centred!![0], centred[1], centred[2], 100, 100,
    )
    check("  framing round-trips through the hit test",
        back != null && abs(back[0] - 50f) < 0.05f && abs(back[1] - 50f) < 0.05f,
        back?.toList().toString())
    val corner = LayoutHitTest.frameBox(LayoutBox(0f, 0f, 20f, 20f), 100, 100, 200f, 100f)
    check("  a corner box pans towards it",
        corner != null && corner[1] > 0f && corner[2] > 0f, corner?.toList().toString())
    check("  the pan is clamped to the content",
        corner != null && corner[2] <= (corner[0] - 1f) * 50f + 0.01f, corner?.toList().toString())
    val whole = LayoutHitTest.frameBox(LayoutBox(0f, 0f, 100f, 100f), 100, 100, 200f, 100f)
    check("  a full-page box stays at 1x", whole != null && abs(whole[0] - 1f) < 0.01f)
    val tiny = LayoutHitTest.frameBox(LayoutBox(50f, 50f, 51f, 51f), 100, 100, 200f, 100f)
    check("  a tiny box is capped at the zoom limit", tiny != null && tiny[0] <= 8f)
    check("  an unmeasured view is rejected",
        LayoutHitTest.frameBox(LayoutBox(0f, 0f, 10f, 10f), 100, 100, 0f, 0f) == null)

    // ---- row snippets ----
    println("\nregion text snippets:")
    check("  a heading loses its hashes", MarkdownAssembly.snippet("# Title") == "Title")
    check("  a sub-heading too", MarkdownAssembly.snippet("## Sub") == "Sub")
    check("  formula delimiters are stripped", MarkdownAssembly.snippet("\$\$x+y\$\$") == "x+y")
    check("  bold markers are stripped", MarkdownAssembly.snippet("**SEAL**") == "SEAL")
    check("  an image region says figure",
        MarkdownAssembly.snippet("![Figure](images/p1-fig1.png)") == "figure")
    check("  newlines collapse to one line",
        MarkdownAssembly.snippet("first\nsecond\n\nthird") == "first second third")
    check("  long text is truncated with an ellipsis",
        MarkdownAssembly.snippet("x".repeat(200), max = 10) == "x".repeat(9) + "…",
        MarkdownAssembly.snippet("x".repeat(200), max = 10))
    check("  short text is untouched", MarkdownAssembly.snippet("hello", max = 10) == "hello")
    check("  empty yields empty", MarkdownAssembly.snippet("   ") == "")
    check("  markup-only yields empty", MarkdownAssembly.snippet("\$\$\$\$") == "")

    // ---- single-dollar inline maths ----
    println("\ninline maths:")
    fun conv(s: String) = InlineMath.toMarkwon(s)
    check("  a symbol becomes Markwon inline maths", conv("value \$x\$ here") == "value \$\$x\$\$ here", conv("value \$x\$ here"))
    check("  a command is recognised", conv("\$\\alpha\$") == "\$\$\\alpha\$\$")
    check("  a superscript is recognised", conv("\$E=mc^2\$") == "\$\$E=mc^2\$\$")
    check("  a subscript is recognised", conv("\$a_1\$") == "\$\$a_1\$\$")
    check("  a spaced relation is recognised", conv("\$a + b\$") == "\$\$a + b\$\$")
    check("  two spans on one line both convert",
        conv("\$x\$ and \$y\$") == "\$\$x\$\$ and \$\$y\$\$")
    // Money must survive: this is the reason the rewrite is conservative.
    check("  a price pair is left alone", conv("costs \$5 and \$10") == "costs \$5 and \$10", conv("costs \$5 and \$10"))
    check("  a bare amount is left alone", conv("paid \$5\$") == "paid \$5\$")
    check("  prose between dollars is left alone",
        conv("\$some long prose sentence here\$") == "\$some long prose sentence here\$")
    check("  an existing block is untouched",
        conv("\$\$\\n\\frac{a}{b}\\n\$\$") == "\$\$\\n\\frac{a}{b}\\n\$\$")
    check("  an existing inline double is untouched", conv("\$\$x\$\$") == "\$\$x\$\$")
    check("  a dollar in inline code is untouched", conv("`\$x\$`") == "`\$x\$`")
    check("  a dollar in a fenced block is untouched",
        conv("```\\n\$x\$\\n```") == "```\\n\$x\$\\n```")
    check("  an escaped dollar is untouched", conv("\\\$x\\\$") == "\\\$x\\\$")
    check("  text with no dollars is returned as-is", conv("plain text") == "plain text")
    // A real newline: inline maths must not swallow a line break, or a stray
    // dollar in one paragraph would pair with one several lines later.
    check("  a multiline span is not converted", conv("\$a\nb\$") == "\$a\nb\$")
    check("  a backslash-n inside one line is still maths", conv("\$a\\nb\$") == "\$\$a\\nb\$\$")
    check("  looksLikeMath rejects empty", !InlineMath.looksLikeMath("  "))
    check("  looksLikeMath accepts a backslash command", InlineMath.looksLikeMath("\\frac{1}{2}"))

    println(if (fails == 0) "\nall checks passed" else "\n$fails FAILURES")
    if (fails != 0) kotlin.system.exitProcess(1)
}
