package org.cycloptics.app.markdown

import android.graphics.Bitmap
import android.util.Base64
import java.io.ByteArrayOutputStream

/**
 * Figures cropped out of the page.
 *
 * The editable markdown refers to them by a short relative path
 * (`images/p1-fig2.png`) so that the editor stays readable. Base64 embedding
 * happens at export time, which is what the user asked the saved file to
 * contain. Pasted `data:` URIs are honoured too.
 */
class DocumentImages {
    private val pngs = LinkedHashMap<String, ByteArray>()

    val keys: Set<String> get() = pngs.keys

    fun put(key: String, bitmap: Bitmap): String {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        pngs[key] = out.toByteArray()
        return key
    }

    fun get(key: String): ByteArray? = pngs[key]

    fun isEmpty(): Boolean = pngs.isEmpty()

    fun totalBytes(): Long = pngs.values.sumOf { it.size.toLong() }

    /** Rewrites every `images/...` reference into an inline base64 data URI. */
    fun embed(markdown: String): String {
        if (pngs.isEmpty()) return markdown
        val re = Regex("!\\[([^\\]]*)\\]\\(([^)\\s]+)\\)")
        return re.replace(markdown) { m ->
            val alt = m.groupValues[1]
            val target = m.groupValues[2]
            val bytes = pngs[target]
            if (bytes == null) {
                m.value
            } else {
                val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)
                "![${alt}](data:image/png;base64,$b64)"
            }
        }
    }

    companion object {
        fun keyFor(page: Int, figure: Int): String = "images/p${page + 1}-fig${figure + 1}.png"

        /** Decodes a `data:image/...;base64,....` reference. */
        fun decodeDataUri(uri: String): ByteArray? {
            if (!uri.startsWith("data:")) return null
            val comma = uri.indexOf(',')
            if (comma < 0 || !uri.substring(0, comma).contains(";base64")) return null
            return runCatching { Base64.decode(uri.substring(comma + 1), Base64.DEFAULT) }.getOrNull()
        }
    }
}
