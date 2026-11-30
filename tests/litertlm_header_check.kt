import org.cycloptics.app.engine.LiteRtLmHeader
import java.io.File

fun main(args: Array<String>) {
    var fails = 0
    for (p in args) {
        val info = LiteRtLmHeader.read(File(p))
        println("=== ${File(p).name}")
        println("  ${info.describe()}")
        println("  fileBytes=${info.fileBytes} tokenizer=${info.hasTokenizer}")
        println("  systemMetadata=${info.systemMetadata}")
        for (s in info.sections) println("  [${s.dataType}] ${s.modelType ?: "-"} ${s.size}")
        val expect = if (p.contains("int8")) LiteRtLmHeader.Variant.INT8_DECODER else LiteRtLmHeader.Variant.FP16_DECODER
        val ok = info.variant == expect && info.hasVision && info.hasTokenizer && info.sections.size == 8
        println("  variant=${info.variant} expected=$expect -> ${if (ok) "PASS" else "FAIL"}")
        if (!ok) fails++
    }
    // A GGUF must be refused with a useful message, not a crash.
    val bogus = File.createTempFile("notlitert", ".gguf")
    bogus.writeBytes("GGUF".toByteArray() + ByteArray(64))
    try {
        LiteRtLmHeader.read(bogus)
        println("rejects a GGUF -> FAIL (no exception)"); fails++
    } catch (e: LiteRtLmHeader.NotLiteRtLm) {
        println("rejects a GGUF -> PASS (${e.message?.take(60)})")
    }
    bogus.delete()
    println(if (fails == 0) "\nall checks passed" else "\n$fails FAILURES")
    if (fails != 0) kotlin.system.exitProcess(1)
}
