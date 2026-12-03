import android.graphics.Bitmap
import java.io.File
import javax.imageio.ImageIO
import kotlin.system.exitProcess
import org.cycloptics.app.engine.LayoutAnalyzer
import org.cycloptics.app.engine.LayoutModelKind

/**
 * End-to-end check of the real Android code path on the JVM: the actual ONNX
 * graph through ONNX Runtime, the actual Kotlin preprocessing, output lookup by
 * name, the int64 query index, and the V4 decode.
 *
 * The Android Bitmap is replaced by a host stand-in backed by the same pixel
 * array, so everything above the bitmap is the shipped code. This is a
 * development tool, not part of the CI host tests: it needs the 137 MB model,
 * which is never committed.
 *
 *   kotlinc -cp onnxruntime.jar stubs.kt LayoutAnalyzer.kt LayoutV4Decode.kt \
 *           LayoutPreprocess.kt LayoutSelection.kt layout_jvm_e2e.kt \
 *           -include-runtime -d e2e.jar
 *   java -cp e2e.jar:onnxruntime.jar Layout_jvm_e2eKt <model.onnx> <images> <expected>
 */
fun main(args: Array<String>) {
    if (args.size < 3) {
        println("usage: <model.onnx> <images-dir> <reference-json-dir> [threshold]")
        exitProcess(2)
    }
    // The app decodes at LayoutRules.DETECTION_FLOOR (0.05) and filters later,
    // so that is the operating point that matters, not the 0.5 default.
    val threshold = if (args.size > 3) args[3].toFloat() else 0.5f
    val analyzer = LayoutAnalyzer.create(args[0], 1, false)
    val images = File(args[1])
    val refs = File(args[2])
    var fails = 0
    var checked = 0

    for (img in images.listFiles { f -> f.extension == "png" }!!.sortedBy { it.name }) {
        val ref = File(refs, img.nameWithoutExtension + ".json")
        if (!ref.isFile) continue
        val bi = ImageIO.read(img)
        val px = IntArray(bi.width * bi.height)
        bi.getRGB(0, 0, bi.width, bi.height, px, 0, bi.width)
        val bmp = Bitmap(bi.width, bi.height, px)

        val t0 = System.currentTimeMillis()
        val regions = analyzer.analyze(bmp, threshold)
        val ms = System.currentTimeMillis() - t0

        // Minimal JSON reading without a dependency: pull the region records.
        val text = ref.readText()
        val want = Regex(
            """"labelIndex":\s*(\d+),\s*"score":\s*([\d.]+),\s*"box":\s*\[\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\s*\],\s*"order":\s*(\d+)""",
        ).findAll(text).map { m ->
            val (c, s, l, t, r, b, o) = m.destructured
            listOf(c.toInt(), s.toFloat(), l.toFloat(), t.toFloat(), r.toFloat(), b.toFloat(), o.toInt())
        }.toList()

        checked++
        println("${img.name} @$threshold: kind=${analyzer.kind} ${regions.size} regions in ${ms}ms " +
            "stats=${analyzer.lastStats}")
        if (analyzer.kind != LayoutModelKind.V4) {
            println("  FAIL: expected V4 detection")
            fails++
        }
        if (regions.size != want.size) {
            println("  FAIL: ${regions.size} regions, reference has ${want.size}")
            fails++
            continue
        }
        for (i in regions.indices) {
            val g = regions[i]
            val w = want[i]
            val ok = g.labelIndex == w[0].toInt() &&
                kotlin.math.abs(g.score - w[1].toFloat()) < 1e-3f &&
                g.box.left == w[2].toFloat() && g.box.top == w[3].toFloat() &&
                g.box.right == w[4].toFloat() && g.box.bottom == w[5].toFloat() &&
                g.order == w[6].toInt()
            if (!ok) {
                println("  FAIL[$i] got ${g.labelIndex} ${g.score} ${g.box} #${g.order} " +
                    "want $w")
                fails++
            }
            if (g.quad == null) {
                println("  FAIL[$i] V4 region has no quad")
                fails++
            }
        }
        println("  order: ${regions.joinToString(" ") { "${it.label}#${it.order}" }}")
    }
    analyzer.close()
    println("\n$checked pages, $fails failures")
    if (fails > 0) exitProcess(1)
    println("E2E ALL PASS")
}
