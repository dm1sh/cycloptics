package org.cycloptics.app.engine

/**
 * Which backend a `.litertlm` bundle should run on, decided from the bundle
 * itself rather than a filename or a guess about the device.
 *
 * Kept separate from [LiteRtLmEngine] and free of Android and LiteRT imports so
 * the policy can be exercised on a JVM against real headers.
 *
 * Why the variant decides:
 *  * The int8 bundle quantises the decoder's 127 linear layers per output
 *    channel. Those kernels are a CPU path; the GPU delegate wants fp16/fp32
 *    weights and would either refuse them or dequantise on load, losing the
 *    point of the smaller file. Measured on a Galaxy S26, int8 on four CPU
 *    threads reads a page in 3.91 s against 8.72 s for fp16 on the same cores.
 *  * The fp16 bundle is the one the GPU delegate is built for, and the GPU is
 *    where it wins: 1.78 s per page against 2.63 s for fp16 on CPU.
 *
 * The vision encoder is a separate, smaller graph and follows the decoder's
 * backend by default so both halves share one delegate and one weight cache.
 */
object LiteRtLmPolicy {

    /** User-visible override. AUTO is what the bundle asks for. */
    enum class Preference { AUTO, CPU, GPU }

    enum class Choice(val label: String, val useGpu: Boolean) {
        CPU("CPU", false),
        GPU("GPU", true),
    }

    /** What this bundle asks for, ignoring any user override. */
    fun backendFor(variant: LiteRtLmHeader.Variant): Choice = when (variant) {
        LiteRtLmHeader.Variant.INT8_DECODER -> Choice.CPU
        LiteRtLmHeader.Variant.FP16_DECODER -> Choice.GPU
        // Unrecognised quantisation: CPU is the path that always works.
        LiteRtLmHeader.Variant.UNKNOWN -> Choice.CPU
    }

    fun resolve(variant: LiteRtLmHeader.Variant, preference: Preference): Choice =
        when (preference) {
            Preference.AUTO -> backendFor(variant)
            Preference.CPU -> Choice.CPU
            Preference.GPU -> Choice.GPU
        }

    /**
     * One line explaining the decision, for the log and the Models screen.
     * Naming the reason matters: a silent CPU fallback after the user picked
     * "GPU" would otherwise look like a bug.
     */
    fun explain(variant: LiteRtLmHeader.Variant, preference: Preference): String {
        val choice = resolve(variant, preference)
        val quant = when (variant) {
            LiteRtLmHeader.Variant.INT8_DECODER -> "int8 decoder"
            LiteRtLmHeader.Variant.FP16_DECODER -> "fp16 decoder"
            LiteRtLmHeader.Variant.UNKNOWN -> "unknown decoder quantisation"
        }
        val why = when {
            preference != Preference.AUTO -> "forced in Settings"
            variant == LiteRtLmHeader.Variant.INT8_DECODER -> "int8 linears are a CPU path"
            variant == LiteRtLmHeader.Variant.FP16_DECODER -> "fp16 weights suit the GPU delegate"
            else -> "CPU is the safe default"
        }
        return "$quant → ${choice.label} ($why)"
    }
}
