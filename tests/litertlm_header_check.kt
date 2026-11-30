import org.cycloptics.app.engine.LiteRtLmHeader
import org.cycloptics.app.engine.LiteRtLmPolicy
import java.io.ByteArrayInputStream
import java.io.File

/**
 * Exercises the app's own header reader against real `.litertlm` headers.
 * See tests/README.md for how to fetch and pad the fixtures.
 *
 *   kotlinc app/src/main/java/org/cycloptics/app/engine/LiteRtLmHeader.kt \
 *           tests/litertlm_header_check.kt -include-runtime -d check.jar
 *   java -jar check.jar full-fp16.litertlm full-int8.litertlm
 */
private var fails = 0

private fun check(label: String, ok: Boolean, extra: String = "") {
    println("$label -> ${if (ok) "PASS" else "FAIL"}${if (extra.isEmpty()) "" else " ($extra)"}")
    if (!ok) fails++
}

fun main(args: Array<String>) {
    if (args.isEmpty()) {
        println("usage: java -jar check.jar <bundle.litertlm>...")
        kotlin.system.exitProcess(2)
    }

    for (p in args) {
        val file = File(p)
        val info = LiteRtLmHeader.read(file)
        println("=== ${file.name}")
        println("  ${info.describe()}")
        println("  fileBytes=${info.fileBytes} tokenizer=${info.hasTokenizer}")
        println("  systemMetadata=${info.systemMetadata}")
        for (s in info.sections) println("  [${s.dataType}] ${s.modelType ?: "-"} ${s.size}")

        val expect =
            if (p.contains("int8")) LiteRtLmHeader.Variant.INT8_DECODER
            else LiteRtLmHeader.Variant.FP16_DECODER
        check(
            "  variant=${info.variant} expected=$expect",
            info.variant == expect && info.hasVision && info.hasTokenizer && info.sections.size == 8,
        )

        // The SAF picker has no File: only a stream and a SIZE column. Both entry
        // points must agree, and an unknown size must still identify the bundle.
        val viaStream = file.inputStream().use { LiteRtLmHeader.read(it, file.length()) }
        check("  stream matches file", viaStream == info)
        val noSize = file.inputStream().use { LiteRtLmHeader.read(it, 0L) }
        check("  stream with unknown size", noSize.variant == expect)

        // The detected variant must drive the backend, and an override must win.
        val auto = LiteRtLmPolicy.backendFor(info.variant)
        val wantGpu = expect == LiteRtLmHeader.Variant.FP16_DECODER
        check("  auto backend = ${auto.label}", auto.useGpu == wantGpu)
        check(
            "  forced CPU overrides",
            LiteRtLmPolicy.resolve(info.variant, LiteRtLmPolicy.Preference.CPU) == LiteRtLmPolicy.Choice.CPU,
        )
        check(
            "  forced GPU overrides",
            LiteRtLmPolicy.resolve(info.variant, LiteRtLmPolicy.Preference.GPU) == LiteRtLmPolicy.Choice.GPU,
        )
        println("  ${LiteRtLmPolicy.explain(info.variant, LiteRtLmPolicy.Preference.AUTO)}")
    }

    // A GGUF must be refused with a useful message, not a crash.
    val bogus = File.createTempFile("notlitert", ".gguf")
    bogus.writeBytes("GGUF".toByteArray() + ByteArray(64))
    try {
        LiteRtLmHeader.read(bogus)
        check("rejects a GGUF", false, "no exception")
    } catch (e: LiteRtLmHeader.NotLiteRtLm) {
        check("rejects a GGUF", true, e.message?.take(60) ?: "")
    }
    bogus.delete()

    // A truncated stream must fail cleanly rather than loop or allocate wildly.
    try {
        ByteArrayInputStream("LITERTLM".toByteArray()).use { LiteRtLmHeader.read(it, 8L) }
        check("rejects a truncated stream", false, "no exception")
    } catch (e: LiteRtLmHeader.NotLiteRtLm) {
        check("rejects a truncated stream", true, e.message ?: "")
    }

    // A header that claims more than the file holds must be refused.
    try {
        File(args[0]).inputStream().use { LiteRtLmHeader.read(it, 64L) }
        check("rejects a header larger than the file", false, "no exception")
    } catch (e: LiteRtLmHeader.NotLiteRtLm) {
        check("rejects a header larger than the file", true, e.message ?: "")
    }

    println(if (fails == 0) "\nall checks passed" else "\n$fails FAILURES")
    if (fails != 0) kotlin.system.exitProcess(1)
}
