package org.cycloptics.app.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.cycloptics.app.data.AppSettings
import org.cycloptics.app.data.ModelSet
import org.cycloptics.app.markdown.DocumentImages
import org.cycloptics.app.markdown.HtmlTable
import java.io.Closeable
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class PageOutcome(
    val markdown: String,
    val regionCount: Int,
    val elapsedMs: Long,
    val usedFallback: Boolean,
)

/**
 * Owns the two loaded models and turns page bitmaps into Markdown.
 *
 * Loading is expensive (a ~1 GB mmap plus a 130 MB ONNX graph), so the engine is
 * kept alive across pages and documents and only torn down on demand.
 */
class OcrEngine(
    private val context: Context,
    private val models: ModelSet,
    private val settings: AppSettings,
) : Closeable {

    private var layout: LayoutAnalyzer? = null
    private var vlm: VlmBridge.Session? = null
    private var textFd: ParcelFileDescriptor? = null
    private var mmprojFd: ParcelFileDescriptor? = null

    val isLoaded: Boolean get() = layout != null && vlm != null

    suspend fun ensureLoaded(onStatus: (String) -> Unit) {
        if (isLoaded) return
        val layoutEntry = models.layout ?: throw OcrException("No layout model selected.")
        val textEntry = models.text ?: throw OcrException("No recognizer decoder selected.")
        val mmprojEntry = models.mmproj ?: throw OcrException("No vision tower (mmproj) selected.")

        onStatus("Loading layout model…")
        if (layout == null) {
            // ORT reads the graph through a path; /proc/self/fd avoids copying 130 MB.
            val fd = openFd(layoutEntry.uri)
            try {
                layout = LayoutAnalyzer.create("/proc/self/fd/${fd.fd}", settings.threads, settings.useNnapi)
            } finally {
                // ORT has finished reading the graph by the time createSession returns.
                runCatching { fd.close() }
            }
        }

        onStatus("Loading recognizer (this can take a while)…")
        if (vlm == null) {
            val t = openFd(textEntry.uri)
            val m = openFd(mmprojEntry.uri)
            try {
                vlm = VlmBridge.open(
                    text = t, mmproj = m,
                    threads = settings.threads,
                    contextSize = settings.contextSize,
                    batchSize = settings.batchSize,
                    imageMaxTokens = settings.imageMaxTokens,
                )
                // Keep the descriptors alive: llama.cpp mmaps them.
                textFd = t
                mmprojFd = m
            } catch (e: Exception) {
                runCatching { t.close() }
                runCatching { m.close() }
                throw e
            }
        }
        onStatus("Models ready")
    }

    private fun openFd(uri: String): ParcelFileDescriptor =
        context.contentResolver.openFileDescriptor(Uri.parse(uri), "r")
            ?: throw OcrException("Lost access to a model file. Re-select it in Models.")

    fun cancel() { vlm?.cancel() }

    suspend fun recognizePage(
        page: Bitmap,
        pageIndex: Int,
        images: DocumentImages,
        onStatus: (String) -> Unit,
        onRegionProgress: (done: Int, total: Int) -> Unit,
    ): PageOutcome {
        val started = System.currentTimeMillis()
        val analyzer = layout ?: throw OcrException("Layout model is not loaded.")
        val session = vlm ?: throw OcrException("Recognizer is not loaded.")

        onStatus("Analysing layout…")
        val regions = analyzer.analyze(page, settings.layoutThreshold)
        val usable = regions.filter { !(settings.dropPageFurniture && it.label in FURNITURE) }

        if (usable.isEmpty()) {
            // A blank layout result usually means a photo of a single paragraph or
            // a scan the detector did not like. Whole-page OCR is a sane fallback.
            onStatus("No regions found — reading the whole page…")
            val text = session.recognize(prepareCrop(page, null), VlmBridge.Task.OCR, settings.maxNewTokens)
            return PageOutcome(
                markdown = normalizeMath(text).trim(),
                regionCount = 0,
                elapsedMs = System.currentTimeMillis() - started,
                usedFallback = true,
            )
        }

        val parts = ArrayList<String>(usable.size)
        var figureIndex = 0
        usable.forEachIndexed { i, region ->
            currentCoroutineContext().ensureActive()
            onRegionProgress(i, usable.size)
            onStatus("Reading ${region.label.replace('_', ' ')} (${i + 1}/${usable.size})")

            if (region.label in IMAGE_LABELS) {
                val crop = prepareCrop(page, region.box)
                val key = DocumentImages.keyFor(pageIndex, figureIndex++)
                images.put(key, crop)
                if (crop !== page) crop.recycle()
                parts += "![Figure]($key)"
                return@forEachIndexed
            }

            val crop = prepareCrop(page, region.box)
            val task = taskFor(region.label)
            val raw = try {
                session.recognize(crop, task, settings.maxNewTokens)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "region ${region.label} failed: ${e.message}")
                ""
            } finally {
                if (crop !== page) crop.recycle()
            }
            val block = render(region.label, raw)
            if (block.isNotBlank()) parts += block
        }
        onRegionProgress(usable.size, usable.size)

        return PageOutcome(
            markdown = parts.joinToString("\n\n").trim(),
            regionCount = usable.size,
            elapsedMs = System.currentTimeMillis() - started,
            usedFallback = false,
        )
    }

    private fun taskFor(label: String): String = when (label) {
        "table" -> VlmBridge.Task.TABLE
        "display_formula", "inline_formula" -> VlmBridge.Task.FORMULA
        "chart" -> VlmBridge.Task.CHART
        "seal" -> VlmBridge.Task.SEAL
        else -> VlmBridge.Task.OCR
    }

    private fun render(label: String, raw: String): String {
        val text = raw.trim()
        if (text.isEmpty()) return ""
        return when (label) {
            "doc_title" -> "# ${stripMarkdownHeading(text)}"
            "paragraph_title" -> "## ${stripMarkdownHeading(text)}"
            "display_formula" -> "$$\n${unwrapMath(text)}\n$$"
            "inline_formula" -> "$${unwrapMath(text)}$"
            "table" -> HtmlTable.toMarkdown(text) ?: normalizeMath(text)
            "seal" -> "**${text.replace("\n", " ")}**"
            else -> normalizeMath(text)
        }
    }

    private fun stripMarkdownHeading(s: String): String =
        s.replace(Regex("^#{1,6}\\s*"), "").trim()

    private fun unwrapMath(s: String): String = s
        .removePrefix("$$").removeSuffix("$$")
        .removePrefix("\\[").removeSuffix("\\]")
        .removePrefix("\\(").removeSuffix("\\)")
        .trim()

    /**
     * Crops with a small margin, then normalises the size. Very small crops are
     * upscaled (the encoder needs strokes, not a handful of pixels) and very
     * large ones are capped so a single figure cannot blow up the patch count.
     */
    private fun prepareCrop(page: Bitmap, box: android.graphics.RectF?): Bitmap {
        if (box == null) return downscale(page, MAX_CROP_EDGE)
        val padX = box.width() * 0.02f
        val padY = box.height() * 0.04f
        val r = Rect(
            (box.left - padX).roundToInt().coerceAtLeast(0),
            (box.top - padY).roundToInt().coerceAtLeast(0),
            (box.right + padX).roundToInt().coerceAtMost(page.width),
            (box.bottom + padY).roundToInt().coerceAtMost(page.height),
        )
        if (r.width() < 2 || r.height() < 2) return downscale(page, MAX_CROP_EDGE)
        val cropped = Bitmap.createBitmap(page, r.left, r.top, r.width(), r.height())
        val longest = max(cropped.width, cropped.height)
        val shortest = min(cropped.width, cropped.height)
        val result = when {
            longest > MAX_CROP_EDGE -> downscale(cropped, MAX_CROP_EDGE)
            shortest < MIN_CROP_EDGE -> {
                val k = min(4f, MIN_CROP_EDGE.toFloat() / shortest)
                Bitmap.createScaledBitmap(
                    cropped,
                    (cropped.width * k).roundToInt().coerceAtLeast(1),
                    (cropped.height * k).roundToInt().coerceAtLeast(1),
                    true,
                )
            }
            else -> cropped
        }
        if (result !== cropped) cropped.recycle()
        return result
    }

    private fun downscale(b: Bitmap, maxEdge: Int): Bitmap {
        val longest = max(b.width, b.height)
        if (longest <= maxEdge) return b
        val k = maxEdge.toFloat() / longest
        return Bitmap.createScaledBitmap(
            b, (b.width * k).roundToInt().coerceAtLeast(1),
            (b.height * k).roundToInt().coerceAtLeast(1), true,
        )
    }

    override fun close() {
        runCatching { vlm?.close() }
        runCatching { layout?.close() }
        runCatching { textFd?.close() }
        runCatching { mmprojFd?.close() }
        vlm = null; layout = null; textFd = null; mmprojFd = null
    }

    companion object {
        private const val TAG = "OcrEngine"
        private const val MAX_CROP_EDGE = 1600
        private const val MIN_CROP_EDGE = 48

        private val FURNITURE = setOf("header", "footer", "number", "content")
        private val IMAGE_LABELS = setOf("image", "header_image", "footer_image", "vision_footnote")

        /** PaddleOCR-VL mixes \( \) / \[ \] with $ / $$; Markwon wants the latter. */
        fun normalizeMath(text: String): String = text
            .replace(Regex("\\\\\\[(.+?)\\\\\\]", RegexOption.DOT_MATCHES_ALL)) { "$$\n${it.groupValues[1].trim()}\n$$" }
            .replace(Regex("\\\\\\((.+?)\\\\\\)", RegexOption.DOT_MATCHES_ALL)) { "$${it.groupValues[1].trim()}$" }
    }
}

class OcrException(message: String) : RuntimeException(message)
