package org.cycloptics.app.engine

import android.graphics.Bitmap
import android.graphics.RectF
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** A layout region, already in source-image coordinates and reading order. */
data class LayoutRegion(
    val label: String,
    val labelIndex: Int,
    val score: Float,
    val box: RectF,
    val order: Int,
)

class LayoutException(message: String) : RuntimeException(message)

/**
 * PP-DocLayoutV3 through ONNX Runtime.
 *
 * Contract recovered from the official `inference.yml` and cross-checked against
 * two independent implementations:
 *  - resize to 800x800, keep_ratio = false (plain stretch)
 *  - RGB, scale 1/255, no mean subtraction, HWC -> CHW
 *  - inputs  image[1,3,800,800], im_shape[1,2], scale_factor[1,2]
 *  - output  [N,7] = class, score, x1, y1, x2, y2, reading_order (source coords)
 */
class LayoutAnalyzer private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : Closeable {

    private val inputNames: Set<String> = session.inputNames

    fun analyze(source: Bitmap, threshold: Float): List<LayoutRegion> {
        val w = source.width
        val h = source.height
        if (w <= 0 || h <= 0) return emptyList()

        val scaled = Bitmap.createScaledBitmap(source, INPUT, INPUT, true)
        val pixels = IntArray(INPUT * INPUT)
        scaled.getPixels(pixels, 0, INPUT, 0, 0, INPUT, INPUT)
        if (scaled !== source) scaled.recycle()

        val plane = INPUT * INPUT
        val chw = FloatBuffer.allocate(3 * plane)
        for (i in 0 until plane) {
            val p = pixels[i]
            chw.put(i, ((p shr 16) and 0xff) / 255f)
            chw.put(plane + i, ((p shr 8) and 0xff) / 255f)
            chw.put(2 * plane + i, (p and 0xff) / 255f)
        }
        chw.rewind()

        val tensors = ArrayList<OnnxTensor>(3)
        try {
            val image = OnnxTensor.createTensor(env, chw, longArrayOf(1, 3, INPUT.toLong(), INPUT.toLong()))
            tensors += image
            val feeds = LinkedHashMap<String, OnnxTensor>()
            feeds[nameFor("image", 0)] = image

            if (inputNames.contains("im_shape") || inputNames.size > 1) {
                val t = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(floatArrayOf(INPUT.toFloat(), INPUT.toFloat())),
                    longArrayOf(1, 2),
                )
                tensors += t
                feeds[nameFor("im_shape", 1)] = t
            }
            val sf = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(floatArrayOf(INPUT.toFloat() / h, INPUT.toFloat() / w)),
                longArrayOf(1, 2),
            )
            tensors += sf
            feeds[nameFor("scale_factor", 2)] = sf

            session.run(feeds).use { result ->
                val boxes = findBoxOutput(result)
                    ?: throw LayoutException("The layout model produced no [N,7] box output. " +
                        "Is this really PP-DocLayoutV3?")
                return postProcess(boxes, threshold, w, h)
            }
        } catch (e: LayoutException) {
            throw e
        } catch (e: Exception) {
            throw LayoutException(e.message ?: "Layout inference failed")
        } finally {
            tensors.forEach { runCatching { it.close() } }
        }
    }

    private fun nameFor(preferred: String, positional: Int): String {
        if (inputNames.contains(preferred)) return preferred
        return inputNames.elementAtOrElse(positional) { preferred }
    }

    /** Locate the detection output by shape rather than by index. */
    private fun findBoxOutput(result: OrtSession.Result): FloatArray? {
        for (i in 0 until result.size()) {
            val value = result.get(i)
            val tensor = value as? OnnxTensor ?: continue
            // PP-DocLayoutV3 also emits int32 class ids and [N,200,200] masks.
            // Asking one of those for a float buffer throws, so check the type
            // before the shape.
            if (tensor.info.type != TensorInfo.OnnxTensorType.ONNX_TENSOR_TYPE_FLOAT) continue
            val shape = tensor.info.shape
            if (shape.isEmpty()) continue
            val cols = shape.last()
            if (cols != 7L && cols != 8L) continue
            val buf = tensor.floatBuffer ?: continue
            val arr = FloatArray(buf.remaining())
            buf.get(arr)
            return arr
        }
        return null
    }

    private fun postProcess(
        data: FloatArray,
        threshold: Float,
        imageW: Int,
        imageH: Int,
    ): List<LayoutRegion> {
        val cols = if (data.size % 7 == 0) 7 else 8
        val rows = data.size / cols
        val kept = ArrayList<LayoutRegion>(rows)
        for (i in 0 until rows) {
            val o = i * cols
            val score = data[o + 1]
            if (score < threshold) continue
            val idx = data[o].roundToInt().coerceIn(0, LABELS.lastIndex)
            val x1 = data[o + 2].coerceIn(0f, imageW.toFloat())
            val y1 = data[o + 3].coerceIn(0f, imageH.toFloat())
            val x2 = data[o + 4].coerceIn(0f, imageW.toFloat())
            val y2 = data[o + 5].coerceIn(0f, imageH.toFloat())
            if (x2 - x1 < 2f || y2 - y1 < 2f) continue
            kept += LayoutRegion(LABELS[idx], idx, score, RectF(x1, y1, x2, y2), data[o + 6].roundToInt())
        }

        // The model emits its own reading order; that is the whole point of V3.
        kept.sortBy { it.order }
        return crossClassNms(mergeContained(kept))
    }

    private fun mergeContained(items: List<LayoutRegion>): List<LayoutRegion> {
        val out = ArrayList<LayoutRegion>(items.size)
        for (r in items) {
            val swallowed = out.any { k ->
                k.label == r.label && ioMin(k.box, r.box) > 0.6f
            } || items.any { other ->
                other !== r && other.label == r.label &&
                    area(other.box) > area(r.box) && ioMin(other.box, r.box) > 0.6f
            }
            if (!swallowed) out += r
        }
        return out
    }

    private fun crossClassNms(items: List<LayoutRegion>): List<LayoutRegion> {
        val sorted = items.sortedByDescending { it.score }
        val out = ArrayList<LayoutRegion>(sorted.size)
        for (r in sorted) {
            if (out.none { iou(it.box, r.box) > 0.8f }) out += r
        }
        return out.sortedBy { it.order }
    }

    private fun area(r: RectF) = max(0f, r.width()) * max(0f, r.height())

    private fun intersection(a: RectF, b: RectF): Float {
        val w = min(a.right, b.right) - max(a.left, b.left)
        val h = min(a.bottom, b.bottom) - max(a.top, b.top)
        return if (w <= 0 || h <= 0) 0f else w * h
    }

    private fun iou(a: RectF, b: RectF): Float {
        val inter = intersection(a, b)
        val union = area(a) + area(b) - inter
        return if (union <= 0f) 0f else inter / union
    }

    private fun ioMin(a: RectF, b: RectF): Float {
        val inter = intersection(a, b)
        val smallest = min(area(a), area(b))
        return if (smallest <= 0f) 0f else inter / smallest
    }

    override fun close() {
        runCatching { session.close() }
    }

    companion object {
        const val INPUT = 800

        /** The 25 PP-DocLayoutV3 classes, in model index order. */
        val LABELS = listOf(
            "abstract", "algorithm", "aside_text", "chart", "content",
            "display_formula", "doc_title", "figure_title", "footer", "footer_image",
            "footnote", "formula_number", "header", "header_image", "image",
            "inline_formula", "number", "paragraph_title", "reference", "reference_content",
            "seal", "table", "text", "vertical_text", "vision_footnote",
        )

        /**
         * @param modelPath a real filesystem path owned by the app. ORT opens it
         *   with its own file API, so a SAF `/proc/self/fd/N` path fails with
         *   EACCES; ModelFiles stages the pick into the cache first.
         */
        fun create(modelPath: String, threads: Int, useNnapi: Boolean): LayoutAnalyzer {
            val env = OrtEnvironment.getEnvironment()
            // Belt and braces: the app also has no INTERNET permission, so even
            // if this were ignored nothing could be transmitted.
            runCatching { env.setTelemetry(false) }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads.coerceIn(1, 8))
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                if (useNnapi) runCatching { addNnapi() }
            }
            return try {
                LayoutAnalyzer(env, env.createSession(modelPath, opts))
            } catch (e: Exception) {
                opts.close()
                throw LayoutException(
                    "Could not open the layout model: ${e.message ?: e.javaClass.simpleName}",
                )
            }
        }
    }
}
