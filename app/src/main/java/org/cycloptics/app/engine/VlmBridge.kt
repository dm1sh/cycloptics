package org.cycloptics.app.engine

import android.graphics.Bitmap
import java.io.Closeable

/**
 * Thin, synchronous JNI binding to llama.cpp + mtmd.
 *
 * Everything here blocks; callers must stay off the main thread. A [Session]
 * owns native memory and must be closed.
 */
object VlmBridge {
    init {
        System.loadLibrary("cycloptics")
        nativeInitLogging()
    }

    external fun nativeInitLogging()
    external fun nativeSetLogFile(path: String): Boolean
    external fun nativeSelfTest(threads: Int): String
    external fun nativeVersion(): String
    external fun nativeLastError(): String
    external fun nativeCreate(
        textPath: String,
        mmprojPath: String,
        threads: Int,
        nCtx: Int,
        nBatch: Int,
        imageMaxTokens: Int,
        visionMode: Int,
    ): Long

    external fun nativeRecognize(
        handle: Long,
        rgb: ByteArray,
        width: Int,
        height: Int,
        taskPrompt: String,
        maxTokens: Int,
    ): String?

    external fun nativeCancel(handle: Long)
    external fun nativeFree(handle: Long)

    /**
     * Bit flags for the vision encoder, mirrored in vlm_jni.cpp.
     * Flash attention and the cancellation checkpoints are switchable so a
     * slow device can be A/B tested without a new build.
     */
    object VisionMode {
        const val FLASH_ATTN = 1
        const val CHECKPOINTS = 2
    }

    /** Task prompts understood by PaddleOCR-VL 1.5 / 1.6. */
    object Task {
        const val OCR = "OCR:"
        const val TABLE = "Table Recognition:"
        const val FORMULA = "Formula Recognition:"
        const val CHART = "Chart Recognition:"
        const val SEAL = "Seal Recognition:"
        const val SPOTTING = "Spotting:"
    }

    class Session internal constructor(@Volatile private var handle: Long) : Recognizer {
        val isOpen: Boolean get() = handle != 0L

        /**
         * Serialises recognize against close.
         *
         * nativeFree waits on the session mutex, but recognize checks the handle
         * and only then takes that mutex. Without this gate, close can free the
         * session in that window and recognize then locks freed memory. cancel()
         * deliberately stays outside the gate -- it is a single atomic store and
         * must remain usable while recognize holds the gate, or Cancel would
         * deadlock against the very call it is trying to stop.
         */
        private val gate = Any()

        /**
         * @param bitmap an RGB page crop; converted to packed RGB888 here so the
         *   native side never has to touch Android graphics classes.
         */
        override fun recognize(bitmap: Bitmap, task: String, maxTokens: Int): String = synchronized(gate) {
            val h = handle
            check(h != 0L) { "Session is closed" }
            val w = bitmap.width
            val hgt = bitmap.height
            val pixels = IntArray(w * hgt)
            bitmap.getPixels(pixels, 0, w, 0, 0, w, hgt)
            val rgb = ByteArray(w * hgt * 3)
            var o = 0
            for (p in pixels) {
                rgb[o++] = ((p shr 16) and 0xff).toByte()
                rgb[o++] = ((p shr 8) and 0xff).toByte()
                rgb[o++] = (p and 0xff).toByte()
            }
            nativeRecognize(h, rgb, w, hgt, task, maxTokens)
                ?: throw VlmException(nativeLastError().ifBlank { "Recognition failed" })
        }

        override fun cancel() {
            handle.takeIf { it != 0L }?.let { nativeCancel(it) }
        }

        override fun close() = synchronized(gate) {
            val h = handle
            if (h != 0L) {
                handle = 0
                nativeFree(h)
            }
        }
    }

    /**
     * Opens both GGUF files from paths we own (see ModelFiles). llama.cpp mmaps
     * them, so the files must stay in place for the lifetime of the session.
     */
    fun open(
        textPath: String,
        mmprojPath: String,
        threads: Int,
        contextSize: Int,
        batchSize: Int,
        imageMaxTokens: Int,
        visionMode: Int,
    ): Session {
        val h = nativeCreate(
            textPath, mmprojPath, threads, contextSize, batchSize, imageMaxTokens, visionMode,
        )
        if (h == 0L) throw VlmException(nativeLastError().ifBlank { "Could not load the model" })
        return Session(h)
    }
}

class VlmException(message: String) : RuntimeException(message)
