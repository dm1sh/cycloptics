package org.cycloptics.app.engine

import android.graphics.Bitmap
import java.io.Closeable

/**
 * What [OcrEngine] needs from a recognizer, so the llama.cpp and LiteRT-LM paths
 * are interchangeable. Both are blocking and both are cancellable from another
 * thread while a crop is in flight.
 */
interface Recognizer : Closeable {

    /**
     * Reads one crop. [task] is a PaddleOCR task prompt such as `OCR:`; a generic
     * instruction returns nothing useful.
     *
     * Implementations throw [kotlinx.coroutines.CancellationException] when
     * [cancel] stopped the work, and a RuntimeException with a user-readable
     * message when a deadline was hit.
     */
    fun recognize(bitmap: Bitmap, task: String, maxTokens: Int): String

    /**
     * Interrupts native work. Must be safe to call from the UI thread while
     * [recognize] is running, and must not itself block on that work finishing.
     */
    fun cancel()
}
