package org.cycloptics.app.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.net.Uri
import android.os.Process
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.cycloptics.app.data.AppSettings
import org.cycloptics.app.data.ModelFiles
import org.cycloptics.app.data.ModelSet
import org.cycloptics.app.data.ModelSlot
import org.cycloptics.app.markdown.DocumentImages
import org.cycloptics.app.markdown.HtmlTable
import org.cycloptics.app.markdown.OtslTable
import java.io.Closeable
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class PageOutcome(
    val markdown: String,
    val regionCount: Int,
    val elapsedMs: Long,
    val usedFallback: Boolean,
    /** Regions that threw, as opposed to regions that read nothing. */
    val failedRegions: Int = 0,
    /** First failure message, so the UI can explain an empty result. */
    val firstFailure: String? = null,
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
    private var vlm: Recognizer? = null

    val isLoaded: Boolean get() = layout != null && vlm != null

    suspend fun ensureLoaded(onStatus: (String) -> Unit) {
        if (isLoaded) return
        val layoutEntry = models.layout ?: throw OcrException("No layout model selected.")
        val bundleEntry = models.litertlm
        if (bundleEntry == null) {
            if (models.text == null) throw OcrException("No recognizer decoder selected.")
            if (models.mmproj == null) throw OcrException("No vision tower (mmproj) selected.")
        }

        // Android confines THREAD_PRIORITY_BACKGROUND threads to the "background"
        // cpuset, which is little-cores-only, and a thread inherits that group from
        // its creator. ggml's worker pool is created inside nativeCreate, so the
        // priority has to be raised BEFORE that or every worker lands on an A520.
        // Measured effect of getting this wrong: ~1 GFLOP/s for the vision tower.
        raiseWorkerPriority("ensureLoaded")

        // Refuse before touching native code if the CPU cannot run this build.
        CpuFeatures.requireSupported()
        DiagLog.i(TAG, "cpu: ${CpuFeatures.describe()}")

        // The native loaders need real paths, so each pick is copied into our
        // own cache once and reused after that. See ModelFiles for why a SAF
        // descriptor cannot be handed to them directly.
        if (layout == null) {
            val f = stage(ModelSlot.LAYOUT, layoutEntry, "layout model", onStatus)
            onStatus("Loading layout model…")
            layout = LayoutAnalyzer.create(f.absolutePath, settings.threads, settings.useNnapi)
        }

        if (vlm == null && bundleEntry != null) {
            val f = stage(ModelSlot.LITERTLM, bundleEntry, "recognizer bundle", onStatus)
            // Read the variant from the staged bytes rather than the stored label,
            // so a replaced file cannot leave a stale backend decision behind.
            val info = LiteRtLmHeader.read(f)
            DiagLog.i(TAG, "bundle: ${info.describe()}")
            onStatus("Loading recognizer (${LiteRtLmPolicy.resolve(info.variant, LiteRtLmPolicy.Preference.AUTO).label})…")
            raiseWorkerPriority("liteRtLmOpen")
            vlm = LiteRtLmEngine.open(
                modelPath = f.absolutePath,
                variant = info.variant,
                // No user override: the bundle's own header decides. int8 is a
                // CPU path, fp16 suits the GPU delegate.
                preference = LiteRtLmPolicy.Preference.AUTO,
                threads = settings.threads,
                maxNumTokens = minOf(settings.contextSize, LITERT_MAX_KV),
                maxOutputTokens = settings.maxNewTokens,
                deadlineMs = REGION_DEADLINE_MS,
                cacheDir = java.io.File(context.cacheDir, "litertlm"),
            )
        } else if (vlm == null) {
            val textEntry = models.text ?: throw OcrException("No recognizer decoder selected.")
            val mmprojEntry = models.mmproj ?: throw OcrException("No vision tower (mmproj) selected.")
            val t = stage(ModelSlot.VLM_TEXT, textEntry, "recognizer decoder", onStatus)
            val m = stage(ModelSlot.VLM_MMPROJ, mmprojEntry, "vision tower", onStatus)
            onStatus("Loading recognizer (this can take a while)…")
            // Re-assert on the thread that actually creates the ggml pool: staging
            // above can suspend, and a coroutine may resume on a different worker.
            raiseWorkerPriority("nativeCreate")
            vlm = VlmBridge.open(
                textPath = t.absolutePath,
                mmprojPath = m.absolutePath,
                threads = settings.threads,
                contextSize = settings.contextSize,
                batchSize = settings.batchSize,
                imageMaxTokens = settings.imageMaxTokens,
                visionMode = (if (settings.visionFlashAttn) VlmBridge.VisionMode.FLASH_ATTN else 0) or
                    (if (settings.visionCheckpoints) VlmBridge.VisionMode.CHECKPOINTS else 0),
            )
        }
        onStatus("Models ready")
    }

    /** Copies one model into the cache, reporting progress in whole percent. */
    private suspend fun stage(
        slot: ModelSlot,
        entry: org.cycloptics.app.data.ModelEntry,
        label: String,
        onStatus: (String) -> Unit,
    ): java.io.File {
        val existing = ModelFiles.target(context, slot, entry)
        if (existing.exists() && entry.sizeBytes > 0 && existing.length() == entry.sizeBytes) {
            return existing
        }
        var lastPercent = -1
        return ModelFiles.stage(context, slot, entry) { done, total ->
            if (total > 0) {
                val pct = (done * 100 / total).toInt()
                if (pct != lastPercent) {
                    lastPercent = pct
                    onStatus("Preparing $label… $pct%")
                }
            } else {
                onStatus("Preparing $label… ${done / (1024 * 1024)} MB")
            }
        }
    }

    fun cancel() { vlm?.cancel() }

    /**
     * Coroutine workers do not inherit the UI thread's scheduling group, so put
     * this thread in the foreground group explicitly. Idempotent and cheap.
     */
    private fun raiseWorkerPriority(where: String) {
        val tid = Process.myTid()
        val before = Process.getThreadPriority(tid)
        Process.setThreadPriority(tid, Process.THREAD_PRIORITY_FOREGROUND)
        DiagLog.i(TAG, "priority[$where] tid=$tid $before -> ${Process.getThreadPriority(tid)}")
    }

    /**
     * Stage 1 for a page: detect every rectangle and decide the starting
     * selection.
     *
     * Split out from recognition so the layout tab is populated before any
     * reading starts, and so the user can change the queue while a run is in
     * flight. Detections are collected down to [LayoutRules.DETECTION_FLOOR],
     * far below the display threshold: a device run scored a doc_title at 0.37
     * and silently dropped it, which is exactly what the tab is there to fix.
     */
    fun analyzeLayout(page: Bitmap, pageIndex: Int): LayoutPage {
        val analyzer = layout ?: throw OcrException("Layout model is not loaded.")
        val t0 = System.currentTimeMillis()
        val detections = analyzer.analyze(page, LayoutRules.DETECTION_FLOOR)
        val raw = detections.mapIndexed { i, r ->
            LayoutCandidate(
                id = regionId(pageIndex, i),
                label = r.label,
                score = r.score,
                box = LayoutBox(r.box.left, r.box.top, r.box.right, r.box.bottom),
                order = r.order,
                enabled = false,
            )
        }
        var candidates = LayoutRules.defaultSelection(
            raw, settings.layoutThreshold, settings.dropPageFurniture,
        )
        if (candidates.isEmpty()) {
            // Nothing detected at all. One synthetic whole-page region, listed
            // in the tab like any other so the user can see it and disable it.
            candidates = listOf(
                LayoutCandidate(
                    id = regionId(pageIndex, 0),
                    label = LayoutRules.WHOLE_PAGE,
                    score = 0f,
                    box = LayoutBox(0f, 0f, page.width.toFloat(), page.height.toFloat()),
                    order = 0,
                    enabled = true,
                ),
            )
        }
        DiagLog.i(
            TAG,
            "layout: ${page.width}x${page.height} -> ${candidates.size} candidates, " +
                "${candidates.count { it.enabled }} selected in ${System.currentTimeMillis() - t0}ms " +
                "[${candidates.joinToString { "${it.label}:${"%.2f".format(it.score)}" }}]",
        )
        return LayoutPage(pageIndex, page.width, page.height, previewJpeg(page), candidates)
    }

    /**
     * Stage 2: read the selected rectangles, reporting each block as it lands.
     *
     * The selection is consulted at the moment a region is reached, not captured
     * up front, so switching a rectangle off skips work that has not happened
     * yet. The ViewModel owns the assembled Markdown, so switching one off also
     * removes text already read, and switching it back restores that text without
     * reading the image again.
     */
    suspend fun recognizeRegions(
        page: Bitmap,
        layoutPage: LayoutPage,
        selection: RegionSelection,
        images: DocumentImages,
        onStatus: (String) -> Unit,
        onRegionProgress: (done: Int, total: Int) -> Unit,
        onRegionResult: (regionId: Int, block: String) -> Unit,
    ): PageOutcome {
        val started = System.currentTimeMillis()
        raiseWorkerPriority("recognizePage")
        val session = vlm ?: throw OcrException("Recognizer is not loaded.")
        val candidates = layoutPage.candidates
        val pageIndex = layoutPage.pageIndex

        var figureIndex = 0
        var failures = 0
        var firstFailure: String? = null
        val finished = HashSet<Int>()

        // Two passes: the first walks the queue in reading order, the second
        // picks up anything switched on after the first pass had gone by.
        // Bounded at two so toggling cannot spin forever.
        for (pass in 0..1) {
            for (c in candidates) {
                currentCoroutineContext().ensureActive()
                if (c.id in finished) continue
                if (!selection.isEnabled(c.id)) continue

                val total = candidates.count { selection.isEnabled(it.id) }
                onRegionProgress(finished.size, total)
                onStatus("Reading ${c.label.replace('_', ' ')} (${finished.size + 1}/$total)")

                val block = if (c.label in LayoutRules.IMAGE_LABELS) {
                    val crop = prepareCrop(page, c.box.toRectF())
                    val key = DocumentImages.keyFor(pageIndex, figureIndex++)
                    images.put(key, crop)
                    if (crop !== page) crop.recycle()
                    "![Figure]($key)"
                } else {
                    val whole = c.label == LayoutRules.WHOLE_PAGE
                    val crop = if (whole) prepareFallback(page) else prepareCrop(page, c.box.toRectF())
                    val task = if (whole) VlmBridge.Task.OCR else taskFor(c.label)
                    val budget = if (whole) {
                        settings.maxNewTokens
                    } else {
                        RegionBudget.maxTokens(c.label, settings.maxNewTokens)
                    }
                    val tRegion = System.currentTimeMillis()
                    DiagLog.i(
                        TAG,
                        "region ${c.id} ${c.label} score=${"%.2f".format(c.score)} " +
                            "box=${c.box.width.toInt()}x${c.box.height.toInt()} " +
                            "crop=${crop.width}x${crop.height} task=$task budget=$budget",
                    )
                    val raw = try {
                        session.recognize(crop, task, budget)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        failures++
                        if (firstFailure == null) firstFailure = e.message ?: e.javaClass.simpleName
                        DiagLog.w(TAG, "region ${c.label} failed: ${e.message}")
                        ""
                    } finally {
                        if (crop !== page) crop.recycle()
                    }
                    DiagLog.i(
                        TAG,
                        "region ${c.id} done in ${System.currentTimeMillis() - tRegion}ms, " +
                            "${raw.length} chars",
                    )
                    if (whole) normalizeMath(raw).trim() else render(c.label, raw)
                }
                finished += c.id
                onRegionResult(c.id, block)
            }
        }
        onRegionProgress(finished.size, finished.size)

        return PageOutcome(
            // Assembled by the ViewModel from the reported blocks, so that a
            // toggle can rebuild it without another engine call.
            markdown = "",
            regionCount = finished.size,
            elapsedMs = System.currentTimeMillis() - started,
            usedFallback = candidates.any { it.label == LayoutRules.WHOLE_PAGE },
            failedRegions = failures,
            firstFailure = firstFailure,
        )
    }

    private fun regionId(pageIndex: Int, index: Int): Int = pageIndex * 10_000 + index

    private fun LayoutBox.toRectF(): android.graphics.RectF =
        android.graphics.RectF(left, top, right, bottom)

    /** A small JPEG for the layout tab; see LayoutPage for why not a Bitmap. */
    private fun previewJpeg(page: Bitmap): ByteArray {
        val small = downscale(page, PREVIEW_MAX_EDGE)
        val out = java.io.ByteArrayOutputStream(64 * 1024)
        small.compress(Bitmap.CompressFormat.JPEG, 82, out)
        if (small !== page) small.recycle()
        return out.toByteArray()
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
            // PaddleOCR-VL emits OTSL, not HTML. Try OTSL first, keep the HTML
            // path for models/exports that do produce <table>, and only fall
            // back to raw text if neither parses.
            "table" -> OtslTable.toMarkdown(text)
                ?: HtmlTable.toMarkdown(text)
                ?: normalizeMath(text)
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
     * Whole-page fallback. Bounded by *area*, not by the long edge, so a tall
     * portrait page cannot sneak past the limit: encoder attention is quadratic
     * in the patch count, and patches are area / 196.
     */
    private fun prepareFallback(page: Bitmap): Bitmap {
        val capped = downscale(page, MAX_FALLBACK_EDGE)
        val px = capped.width.toLong() * capped.height.toLong()
        if (px <= FALLBACK_MAX_PIXELS) return capped
        val k = kotlin.math.sqrt(FALLBACK_MAX_PIXELS.toDouble() / px)
        val out = Bitmap.createScaledBitmap(
            capped,
            (capped.width * k).roundToInt().coerceAtLeast(1),
            (capped.height * k).roundToInt().coerceAtLeast(1),
            true,
        )
        if (out !== capped && capped !== page) capped.recycle()
        DiagLog.i(TAG, "fallback: ${page.width}x${page.height} -> ${out.width}x${out.height}")
        return out
    }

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
        vlm = null; layout = null
    }

    companion object {
        private const val TAG = "OcrEngine"
        private const val MAX_CROP_EDGE = 1600
        // Whole-page fallback only: ~3000 patches / ~760 merged tokens.
        private const val MAX_FALLBACK_EDGE = 1400
        private const val FALLBACK_MAX_PIXELS = 600_000L
        private const val MIN_CROP_EDGE = 48
        // Layout-tab preview. Small enough that a long document does not
        // hold dozens of page bitmaps alive; see LayoutPage.
        private const val PREVIEW_MAX_EDGE = 900
        // The published PaddleOCR-VL bundles carry a 4096-entry KV cache. Asking
        // for the llama.cpp default of 8192 allocates a cache the model cannot use.
        private const val LITERT_MAX_KV = 4096
        // Matches the native llama.cpp deadline so both engines fail the same way.
        private const val REGION_DEADLINE_MS = 60_000L


        /** PaddleOCR-VL mixes \( \) / \[ \] with $ / $$; Markwon wants the latter. */
        fun normalizeMath(text: String): String = text
            .replace(Regex("\\\\\\[(.+?)\\\\\\]", RegexOption.DOT_MATCHES_ALL)) { "$$\n${it.groupValues[1].trim()}\n$$" }
            .replace(Regex("\\\\\\((.+?)\\\\\\)", RegexOption.DOT_MATCHES_ALL)) { "$${it.groupValues[1].trim()}$" }
    }
}

class OcrException(message: String) : RuntimeException(message)
