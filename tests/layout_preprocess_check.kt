import java.io.File
import kotlin.math.abs
import kotlin.system.exitProcess
import org.cycloptics.app.engine.LayoutPreprocess

/**
 * Preprocessing parity against Pillow's float bicubic. The layout graph reacts
 * to the resampler, so "close enough" is not good enough here: bilinear input
 * changes the decoded regions on most reference pages.
 *
 *   kotlinc app/src/main/java/org/cycloptics/app/engine/LayoutPreprocess.kt \
 *           tests/layout_preprocess_check.kt -include-runtime -d pp.jar
 *   java -jar pp.jar tests/fixtures/layout_preprocess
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

private fun runCase(path: File) {
    var w = 0
    var h = 0
    var size = 0
    val pixels = ArrayList<Int>()
    lateinit var want: Array<FloatArray>
    val cursors = IntArray(3)
    for (line in path.readLines()) {
        if (line.isBlank()) continue
        val t = line.trim().split(Regex("\\s+"))
        when (t[0]) {
            "in" -> {
                w = t[1].toInt()
                h = t[2].toInt()
            }
            "out" -> {
                size = t[1].toInt()
                want = Array(3) { FloatArray(size * size) }
            }
            "p" -> for (i in 1 until t.size) pixels.add(t[i].toLong().toInt())
            "c0", "c1", "c2" -> {
                val c = t[0][1] - '0'
                val row = cursors[c]++
                for (j in 0 until size) want[c][row * size + j] = t[j + 1].toFloat()
            }
        }
    }
    val name = path.nameWithoutExtension
    check("$name pixel count", pixels.size == w * h, "${pixels.size} != ${w * h}")
    val got = LayoutPreprocess.chw(pixels.toIntArray(), w, h, size)
    var worst = 0f
    var worstAt = -1
    for (i in want.indices) {
        val base = i * size * size
        for (j in 0 until size * size) {
            val d = abs(got[base + j] - want[i][j])
            if (d > worst) {
                worst = d
                worstAt = base + j
            }
        }
    }
    // Pillow works in float32 too; the only differences should be summation
    // order in the separable passes.
    check("$name max abs diff <= 2e-6", worst <= 2e-6f, "worst=$worst at $worstAt")
    println("$name: ${w}x$h -> ${size}x$size, worst diff $worst")
}

private fun unitChecks() {
    // A constant image must stay constant: the weights have to sum to 1.
    val flat = IntArray(20 * 30) { 0xFF808080.toInt() }
    val out = LayoutPreprocess.chw(flat, 20, 30, 16)
    check("constant preserved", out.all { abs(it - 128f / 255f) < 1e-5f },
          "range ${out.min()}..${out.max()}")

    // Identity size is a copy.
    val src = FloatArray(9) { it / 8f }
    val same = LayoutPreprocess.resizePlane(src, 3, 3, 3, 3)
    check("identity resize", same.contentEquals(src))

    // Channel order is RGB, not the ARGB the bitmap hands over.
    val one = intArrayOf(0xFF1020FF.toInt())
    val planes = LayoutPreprocess.toPlanes(one, 1, 1)
    check("red channel", abs(planes[0][0] - 0x10 / 255f) < 1e-6f)
    check("green channel", abs(planes[1][0] - 0x20 / 255f) < 1e-6f)
    check("blue channel", abs(planes[2][0] - 0xFF / 255f) < 1e-6f)

    // The cubic kernel overshoots; the result must still be in [0,1].
    val sharp = IntArray(16 * 16) { if ((it / 16 + it % 16) % 2 == 0) 0xFF000000.toInt() else 0xFFFFFFFF.toInt() }
    val clipped = LayoutPreprocess.chw(sharp, 16, 16, 24)
    check("output clamped to [0,1]", clipped.all { it in 0f..1f },
          "range ${clipped.min()}..${clipped.max()}")
}

fun main(args: Array<String>) {
    val dir = File(if (args.isNotEmpty()) args[0] else "tests/fixtures/layout_preprocess")
    if (!dir.isDirectory) {
        println("fixture directory not found: ${dir.absolutePath}")
        exitProcess(2)
    }
    val files = dir.listFiles { f -> f.extension == "txt" }!!.sortedBy { it.name }
    if (files.isEmpty()) {
        println("no fixtures in $dir")
        exitProcess(2)
    }
    for (f in files) runCase(f)
    unitChecks()
    println("\n$checks checks, $fails failed")
    if (fails > 0) exitProcess(1)
    println("ALL PASS")
}
