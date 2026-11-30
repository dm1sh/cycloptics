package org.cycloptics.app.input

import android.graphics.Bitmap
import java.io.Closeable

/** DjVu decoding via DjVuLibre, compiled from source (see cpp/djvu). */
object DjvuBridge {
    init { System.loadLibrary("cycloptics") }

    external fun nativeVersion(): String
    external fun nativeLastError(): String
    external fun nativeOpen(fd: Int): Long
    external fun nativePageCount(handle: Long): Int
    external fun nativePageSize(handle: Long, index: Int): IntArray?
    external fun nativeRenderPage(handle: Long, index: Int, maxEdge: Int, outSize: IntArray): IntArray?
    external fun nativeClose(handle: Long)

    class Document internal constructor(private var handle: Long) : Closeable {
        val pageCount: Int = if (handle != 0L) nativePageCount(handle) else 0

        fun pageSize(index: Int): Pair<Int, Int> {
            val d = nativePageSize(handle, index) ?: return 0 to 0
            return d[0] to d[1]
        }

        fun render(index: Int, maxEdge: Int): Bitmap {
            val h = handle
            check(h != 0L) { "Document is closed" }
            val size = IntArray(2)
            val argb = nativeRenderPage(h, index, maxEdge, size)
                ?: throw DjvuException(nativeLastError().ifBlank { "Could not render page ${index + 1}" })
            return Bitmap.createBitmap(argb, size[0], size[1], Bitmap.Config.ARGB_8888)
        }

        override fun close() {
            val h = handle
            if (h != 0L) {
                handle = 0
                nativeClose(h)
            }
        }
    }

    fun open(fd: Int): Document {
        val h = nativeOpen(fd)
        if (h == 0L) throw DjvuException(nativeLastError().ifBlank { "Could not open the DjVu file" })
        return Document(h)
    }
}

class DjvuException(message: String) : RuntimeException(message)
