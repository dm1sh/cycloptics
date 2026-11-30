package org.cycloptics.app.input

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.ParcelFileDescriptor
import androidx.exifinterface.media.ExifInterface
import java.io.Closeable
import kotlin.math.max
import kotlin.math.roundToInt

/** Anything that can be turned into a sequence of page bitmaps. */
interface PageSource : Closeable {
    val pageCount: Int
    val displayName: String
    fun render(index: Int, maxEdge: Int): Bitmap
}

class ImagePageSource(
    private val context: Context,
    private val uris: List<Uri>,
    override val displayName: String,
) : PageSource {
    override val pageCount: Int get() = uris.size

    override fun render(index: Int, maxEdge: Int): Bitmap {
        val uri = uris[index]
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val longest = max(bounds.outWidth, bounds.outHeight).coerceAtLeast(1)
        var sample = 1
        while (longest / (sample * 2) >= maxEdge) sample *= 2

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalStateException("Could not decode image ${index + 1}")

        val rotation = resolver.openInputStream(uri)?.use { stream ->
            when (ExifInterface(stream).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL,
            )) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f

        if (rotation == 0f) return decoded
        val m = Matrix().apply { postRotate(rotation) }
        val rotated = Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, m, true)
        if (rotated !== decoded) decoded.recycle()
        return rotated
    }

    override fun close() = Unit
}

class PdfPageSource(
    private val pfd: ParcelFileDescriptor,
    override val displayName: String,
) : PageSource {
    private val renderer = PdfRenderer(pfd)
    override val pageCount: Int get() = renderer.pageCount

    override fun render(index: Int, maxEdge: Int): Bitmap {
        renderer.openPage(index).use { page ->
            val longest = max(page.width, page.height).coerceAtLeast(1)
            val scale = (maxEdge.toFloat() / longest).coerceAtLeast(1f)
            val w = (page.width * scale).roundToInt().coerceAtLeast(1)
            val h = (page.height * scale).roundToInt().coerceAtLeast(1)
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp.eraseColor(Color.WHITE) // PdfRenderer leaves untouched pixels transparent
            page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
            return bmp
        }
    }

    override fun close() {
        runCatching { renderer.close() }
        runCatching { pfd.close() }
    }
}

class DjvuPageSource(
    private val pfd: ParcelFileDescriptor,
    override val displayName: String,
) : PageSource {
    private val doc = DjvuBridge.open(pfd.fd)
    override val pageCount: Int get() = doc.pageCount

    override fun render(index: Int, maxEdge: Int): Bitmap = doc.render(index, maxEdge)

    override fun close() {
        runCatching { doc.close() }
        runCatching { pfd.close() }
    }
}

object PageSources {
    fun images(context: Context, uris: List<Uri>, name: String): PageSource =
        ImagePageSource(context, uris, name)

    /** Dispatches on content, not on the file extension the picker happened to give us. */
    fun document(context: Context, uri: Uri, name: String): PageSource {
        val pfd = context.contentResolver.openFileDescriptor(uri, "r")
            ?: throw IllegalStateException("Could not open the document")
        val header = ByteArray(5)
        val read = runCatching {
            context.contentResolver.openInputStream(uri)?.use { it.read(header) } ?: 0
        }.getOrDefault(0)
        val isPdf = read >= 4 && String(header, 0, 4, Charsets.US_ASCII) == "%PDF"
        val isDjvu = read >= 4 && String(header, 0, 4, Charsets.US_ASCII) == "AT&T"
        return when {
            isPdf -> PdfPageSource(pfd, name)
            isDjvu -> DjvuPageSource(pfd, name)
            name.endsWith(".pdf", true) -> PdfPageSource(pfd, name)
            name.endsWith(".djvu", true) || name.endsWith(".djv", true) -> DjvuPageSource(pfd, name)
            else -> {
                runCatching { pfd.close() }
                throw IllegalStateException("Unsupported document. Cycloptics reads PDF and DjVu.")
            }
        }
    }
}
