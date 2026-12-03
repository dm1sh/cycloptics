import java.io.File
import kotlin.math.abs
import kotlin.system.exitProcess
import org.cycloptics.app.engine.LayoutBox
import org.cycloptics.app.engine.LayoutQuad
import org.cycloptics.app.engine.LayoutV4Decode

/**
 * PP-DocLayoutV4 decode, checked against the Python reference on real ONNX
 * outputs. The fixtures in tests/fixtures/layout_v4 were produced by
 * conversion/make_layout_fixtures.py from the official export.
 *
 *   kotlinc app/src/main/java/org/cycloptics/app/engine/LayoutSelection.kt \
 *           app/src/main/java/org/cycloptics/app/engine/LayoutV4Decode.kt \
 *           tests/layout_v4_check.kt -include-runtime -d v4.jar
 *   java -jar v4.jar tests/fixtures/layout_v4
 */
private var fails = 0
private var checks = 0

private fun check(label: String, ok: Boolean, extra: String = "") {
    checks++
    if (!ok) {
        fails++
        println("FAIL $label${if (extra.isEmpty()) "" else " ($extra)"}")
    }
}

private fun close(a: Float, b: Float, eps: Float = 1e-3f) = abs(a - b) <= eps

private class Case(val name: String) {
    var width = 0
    var height = 0
    var queries = 0
    val rows = ArrayList<FloatArray>()
    var qi = IntArray(0)
    lateinit var rel: FloatArray
    lateinit var roor: FloatArray
    val expectations = ArrayList<Expectation>()

    class Expectation(
        val threshold: Float,
        val above: Int,
        val afterNms: Int,
        val dropped: Int,
        val regions: ArrayList<E>,
    )

    class E(
        val cls: Int,
        val score: Float,
        val box: LayoutBox,
        val order: Int,
        val row: Int,
    )

    fun flatRows(): FloatArray {
        val out = FloatArray(rows.size * 10)
        for (i in rows.indices) rows[i].copyInto(out, i * 10)
        return out
    }
}

private fun parse(path: File): Case {
    val c = Case(path.nameWithoutExtension)
    var cur: Case.Expectation? = null
    for (line in path.readLines()) {
        if (line.isBlank()) continue
        val t = line.trim().split(Regex("\\s+"))
        when (t[0]) {
            "V4FIX" -> {}
            "name" -> {}
            "size" -> {
                c.width = t[1].toInt()
                c.height = t[2].toInt()
            }
            "rows" -> {}
            "queries" -> {
                c.queries = t[1].toInt()
                c.rel = FloatArray(c.queries * c.queries)
                c.roor = FloatArray(c.queries * c.queries)
            }
            "r" -> c.rows.add(FloatArray(10) { t[it + 1].toFloat() })
            "qi" -> c.qi = IntArray(t.size - 1) { t[it + 1].toInt() }
            "rel", "roor" -> fillNext(
                if (t[0] == "rel") c.rel else c.roor, c.queries, t,
            )
            "expect" -> {
                cur = Case.Expectation(t[1].toFloat(), t[2].toInt(), t[3].toInt(),
                                       t[4].toInt(), ArrayList())
                c.expectations.add(cur)
            }
            "e" -> cur!!.regions.add(
                Case.E(
                    t[1].toInt(), t[2].toFloat(),
                    LayoutBox(t[3].toFloat(), t[4].toFloat(), t[5].toFloat(), t[6].toFloat()),
                    t[7].toInt(), t[8].toInt(),
                )
            )
        }
    }
    return c
}

// The matrices are written row by row; a row can legitimately be all zeros, so
// the cursor is kept outside the data rather than inferred from its contents.
private val cursors = HashMap<FloatArray, Int>()

private fun fillNext(dst: FloatArray, n: Int, t: List<String>) {
    val at = cursors.getOrPut(dst) { 0 }
    for (j in 0 until n) dst[at * n + j] = t[j + 1].toFloat()
    cursors[dst] = at + 1
}

private fun runCase(c: Case) {
    val rows = c.flatRows()
    for (exp in c.expectations) {
        val (regions, stats) = LayoutV4Decode.decode(
            rows, c.qi, c.rel, c.roor, c.width, c.height, exp.threshold,
        )
        val tag = "${c.name}@${exp.threshold}"
        check("$tag aboveThreshold", stats.aboveThreshold == exp.above,
              "${stats.aboveThreshold} != ${exp.above}")
        check("$tag afterNms", stats.afterNms == exp.afterNms,
              "${stats.afterNms} != ${exp.afterNms}")
        check("$tag droppedFullPage", stats.droppedFullPage == exp.dropped,
              "${stats.droppedFullPage} != ${exp.dropped}")
        check("$tag count", regions.size == exp.regions.size,
              "${regions.size} != ${exp.regions.size}")
        if (regions.size != exp.regions.size) continue
        for (i in regions.indices) {
            val got = regions[i]
            val want = exp.regions[i]
            val t = "$tag[$i]"
            check("$t class", got.labelIndex == want.cls, "${got.labelIndex} != ${want.cls}")
            check("$t label", got.label == LayoutV4Decode.LABELS.getOrElse(want.cls) { "?" })
            check("$t score", close(got.score, want.score, 1e-4f), "${got.score} != ${want.score}")
            check("$t order", got.order == want.order, "${got.order} != ${want.order}")
            check("$t row", got.row == want.row, "${got.row} != ${want.row}")
            check("$t box", close(got.box.left, want.box.left) &&
                close(got.box.top, want.box.top) &&
                close(got.box.right, want.box.right) &&
                close(got.box.bottom, want.box.bottom),
                "${got.box} != ${want.box}")
        }
        // Ranks must be dense and non-decreasing in the emitted order.
        val orders = regions.map { it.order }
        check("$tag sorted", orders == orders.sorted())
    }
}

/** Targeted checks the fixtures cannot reach: ties, cycles, duplicate queries. */
private fun unitChecks() {
    // A duplicate query id must give both rows the same rank.
    val n = 3
    val roor = FloatArray(n * n)
    val rel = FloatArray(n * n)
    roor[0 * n + 1] = 2f
    roor[1 * n + 2] = 2f
    rel[0 * n + 1] = 3f
    rel[1 * n + 0] = -3f
    rel[1 * n + 2] = 3f
    rel[2 * n + 1] = -3f
    val ranks = LayoutV4Decode.computeReadingOrder(intArrayOf(0, 0, 1, 2), rel, roor, n)
    check("duplicate query shares rank", ranks[0] == ranks[1], ranks.joinToString())
    check("chain order", ranks[0] < ranks[2] && ranks[2] < ranks[3], ranks.joinToString())

    // A two-node cycle must be broken, not hang or drop a node.
    val c = FloatArray(4)
    c[0 * 2 + 1] = 1f
    c[1 * 2 + 0] = 5f
    val r2 = LayoutV4Decode.computeReadingOrder(intArrayOf(0, 1), FloatArray(4), c, 2)
    check("cycle broken", r2.toSet().size == 2, r2.joinToString())
    check("weaker cycle edge removed", r2[0] == 1 && r2[1] == 0, r2.joinToString())

    // Masked logits at +-1e4 must not produce NaN through the sigmoid.
    val big = FloatArray(4)
    big[0 * 2 + 1] = 1e4f
    big[1 * 2 + 0] = -1e4f
    val r3 = LayoutV4Decode.computeReadingOrder(intArrayOf(0, 1), big, FloatArray(4), 2)
    check("extreme logits stay finite", r3.all { it in 0..1 }, r3.joinToString())

    // Quad area and clipping on a known square.
    val sq = LayoutQuad(floatArrayOf(0f, 0f, 10f, 0f, 10f, 10f, 0f, 10f))
    check("unit square area", close(sq.area(), 100f), sq.area().toString())
    val half = LayoutQuad(floatArrayOf(5f, 0f, 15f, 0f, 15f, 10f, 5f, 10f))
    check("half overlap", close(LayoutV4Decode.intersectionArea(sq, half), 50f),
          LayoutV4Decode.intersectionArea(sq, half).toString())
    check("iou of half overlap", close(LayoutV4Decode.iou(sq, half, 100f, 100f), 1f / 3f))
    val far = LayoutQuad(floatArrayOf(50f, 50f, 60f, 50f, 60f, 60f, 50f, 60f))
    check("disjoint quads", LayoutV4Decode.intersectionArea(sq, far) == 0f)

    // A rotated quad keeps its area.
    val rot = LayoutQuad(floatArrayOf(0f, 0f, 10f, 10f, 0f, 20f, -10f, 10f))
    check("rotated quad area", close(rot.area(), 200f, 1e-2f), rot.area().toString())
    check("rotated bounds", close(rot.minX(), -10f) && close(rot.maxX(), 10f) &&
        close(rot.minY(), 0f) && close(rot.maxY(), 20f))

    // Same-class NMS at 0.6 suppresses; cross-class needs 0.98.
    fun rows(vararg b: FloatArray) = FloatArray(b.size * 10).also { out ->
        for (i in b.indices) b[i].copyInto(out, i * 10)
    }
    fun det(cls: Float, score: Float, l: Float, t: Float, r: Float, bo: Float) = floatArrayOf(
        cls, score, l, t, r, t, r, bo, l, bo,
    )
    val text = LayoutV4Decode.LABELS.indexOf("text").toFloat()
    val table = LayoutV4Decode.LABELS.indexOf("table").toFloat()
    val overlapping = rows(
        det(text, 0.9f, 0f, 0f, 100f, 100f),
        det(text, 0.8f, 10f, 10f, 110f, 110f),
    )
    val (same, s1) = LayoutV4Decode.decode(
        overlapping, intArrayOf(0, 1), FloatArray(4), FloatArray(4), 400, 400, 0.5f,
    )
    check("same-class NMS suppresses", same.size == 1 && s1.afterNms == 1, "${same.size}")
    val mixed = rows(
        det(text, 0.9f, 0f, 0f, 100f, 100f),
        det(table, 0.8f, 10f, 10f, 110f, 110f),
    )
    val (cross, _) = LayoutV4Decode.decode(
        mixed, intArrayOf(0, 1), FloatArray(4), FloatArray(4), 400, 400, 0.5f,
    )
    check("cross-class survives 0.6 overlap", cross.size == 2, "${cross.size}")

    // A full-page image box is dropped on a portrait page, but kept if alone.
    val img = LayoutV4Decode.LABELS.indexOf("image").toFloat()
    val fullPage = rows(
        det(img, 0.95f, 0f, 0f, 1000f, 1400f),
        det(text, 0.8f, 100f, 100f, 900f, 200f),
    )
    val (kept, st) = LayoutV4Decode.decode(
        fullPage, intArrayOf(0, 1), FloatArray(4), FloatArray(4), 1000, 1400, 0.5f,
    )
    check("full-page image dropped", kept.size == 1 && kept[0].labelIndex == text.toInt() &&
        st.droppedFullPage == 1, "${kept.map { it.label }}")
    val (alone, st2) = LayoutV4Decode.decode(
        rows(det(img, 0.95f, 0f, 0f, 1000f, 1400f)),
        intArrayOf(0), FloatArray(1), FloatArray(1), 1000, 1400, 0.5f,
    )
    check("lone full-page image kept", alone.size == 1 && st2.droppedFullPage == 0)

    // Landscape uses the tighter 0.82 limit.
    val land = rows(
        det(img, 0.95f, 0f, 0f, 1400f, 900f),
        det(text, 0.8f, 100f, 100f, 900f, 200f),
    )
    val (lk, lst) = LayoutV4Decode.decode(
        land, intArrayOf(0, 1), FloatArray(4), FloatArray(4), 1400, 1000, 0.5f,
    )
    check("landscape full-page dropped", lk.size == 1 && lst.droppedFullPage == 1)

    // Empty and degenerate inputs must not throw.
    val (none, _) = LayoutV4Decode.decode(
        FloatArray(0), IntArray(0), FloatArray(0), FloatArray(0), 100, 100, 0.5f,
    )
    check("empty output", none.isEmpty())
    val (zero, _) = LayoutV4Decode.decode(
        rows(det(text, 0.9f, 10f, 10f, 10f, 10f)),
        intArrayOf(0), FloatArray(1), FloatArray(1), 100, 100, 0.5f,
    )
    check("degenerate box dropped", zero.isEmpty())
    val (oob, _) = LayoutV4Decode.decode(
        rows(det(text, 0.9f, -50f, -50f, 500f, 500f)),
        intArrayOf(0), FloatArray(1), FloatArray(1), 100, 100, 0.5f,
    )
    check("out-of-bounds clamped", oob.size == 1 &&
        oob[0].box == LayoutBox(0f, 0f, 100f, 100f), "${oob.firstOrNull()?.box}")
}

fun main(args: Array<String>) {
    val dir = File(if (args.isNotEmpty()) args[0] else "tests/fixtures/layout_v4")
    if (!dir.isDirectory) {
        println("fixture directory not found: ${dir.absolutePath}")
        exitProcess(2)
    }
    val files = dir.listFiles { f -> f.extension == "txt" }!!.sortedBy { it.name }
    if (files.isEmpty()) {
        println("no fixtures in $dir")
        exitProcess(2)
    }
    for (f in files) {
        cursors.clear()
        val c = parse(f)
        println("${c.name}: ${c.rows.size} rows, ${c.queries} queries, " +
            "${c.expectations.size} thresholds")
        runCase(c)
    }
    unitChecks()
    println("\n$checks checks, $fails failed")
    if (fails > 0) exitProcess(1)
    println("ALL PASS")
}
