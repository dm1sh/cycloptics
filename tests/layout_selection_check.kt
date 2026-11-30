import org.cycloptics.app.engine.LayoutBox
import org.cycloptics.app.engine.LayoutCandidate
import org.cycloptics.app.engine.LayoutPage
import org.cycloptics.app.engine.LayoutRules
import org.cycloptics.app.engine.MarkdownAssembly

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

    println(if (fails == 0) "\nall checks passed" else "\n$fails FAILURES")
    if (fails != 0) kotlin.system.exitProcess(1)
}
