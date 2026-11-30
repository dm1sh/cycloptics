package org.cycloptics.app.engine

import android.os.Build
import java.io.File

/**
 * The native library is compiled for `armv8.2-a+dotprod+fp16` (see
 * app/src/main/cpp/CMakeLists.txt). Without those flags ggml compiles out every
 * fast kernel and recognition takes minutes per crop; with them, an ARMv8.0
 * device would execute an illegal instruction and die.
 *
 * So check before touching the native code and fail with words instead of a
 * signal. Android exposes the ISA in /proc/cpuinfo's `Features` line:
 *   asimddp -> FEAT_DotProd (the `sdot`/`udot` instructions)
 *   asimdhp -> FEAT_FP16    (half-precision vector arithmetic)
 */
object CpuFeatures {

    class Unsupported(message: String) : RuntimeException(message)

    private val features: Set<String> by lazy {
        val out = HashSet<String>()
        runCatching {
            File("/proc/cpuinfo").useLines { lines ->
                for (line in lines) {
                    if (line.startsWith("Features", ignoreCase = true)) {
                        val v = line.substringAfter(':', "")
                        v.split(' ').map { it.trim().lowercase() }
                            .filter { it.isNotEmpty() }
                            .forEach { out += it }
                        break
                    }
                }
            }
        }
        out
    }

    val hasDotProd: Boolean get() = features.contains("asimddp")
    val hasFp16: Boolean get() = features.contains("asimdhp") || features.contains("fphp")

    /** True when /proc/cpuinfo told us nothing usable; do not block on that. */
    private val unknown: Boolean get() = features.isEmpty()

    /**
     * Throws [Unsupported] when this device clearly cannot run the build.
     * An unreadable cpuinfo is treated as "unknown" rather than "unsupported",
     * so a hardened ROM does not lock people out.
     */
    fun requireSupported() {
        if (!Build.SUPPORTED_ABIS.any { it == "arm64-v8a" }) {
            throw Unsupported(
                "Cycloptics needs a 64-bit ARM device (arm64-v8a). " +
                    "This device reports: ${Build.SUPPORTED_ABIS.joinToString()}.",
            )
        }
        if (unknown) return
        if (!hasDotProd || !hasFp16) {
            val missing = buildList {
                if (!hasDotProd) add("dotprod")
                if (!hasFp16) add("fp16")
            }.joinToString(" and ")
            throw Unsupported(
                "This phone's CPU lacks $missing, which the recognition engine needs " +
                    "to run at a usable speed. Cycloptics requires an ARMv8.2 or newer " +
                    "chip (roughly 2018 onwards).",
            )
        }
    }

    /** For the About screen and logs. */
    fun describe(): String = when {
        unknown -> "CPU features unknown"
        else -> "dotprod=${hasDotProd} fp16=${hasFp16}"
    }
}
