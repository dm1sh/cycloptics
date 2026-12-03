package org.cycloptics.app.engine

import android.graphics.Bitmap
import android.graphics.RectF
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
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
    /** The predicted corners, when the model emits them (V4). Null for V3. */
    val quad: LayoutQuad? = null,
)

class LayoutException(message: String) : RuntimeException(message)

/** Which PP-DocLayout generation a loaded graph turned out to be. */
enum class LayoutModelKind { V3, V4 }

/**
 * PP-DocLayoutV3 and V4 through ONNX Runtime.
 *
 * Both take `image[1,3,800,800]`, `im_shape[1,2]` and `scale_factor[1,2]`, and
 * both return boxes already in source-image pixels. The outputs differ:
 *
 * ```
 * V3  [N,7]   class, score, x1, y1, x2, y2, order
 * V4  [N,10]  class, score, and four corners (a quad, not a rectangle)
 *     [1,N]     query index, with duplicates
 *     [1,N,N]   relative-order logits
 *     [1,N,N]   reading-order logits
 *     [1,5]     page deformation: roll, confidence, shear, keystone x/y
 * ```
 *
 * V4 has no order column at all. Its reading order comes out of the two
 * relation matrices, decoded in [LayoutV4Decode]; treating the quad columns as
 * a rectangle and looking for a seventh column would silently produce nonsense.
 *
 * The generation is detected from the output shapes on the first run, so either
 * file can be picked without telling the app which one it is.
 *
 * Preprocessing follows the official `inference.yml` (`interp: 2` = bicubic,
 * `keep_ratio: false`, scale 1/255, no mean subtraction). [LayoutPreprocess]
 * implements Pillow's bicubic rather than using `Bitmap.createScaledBitmap`:
 * bilinear input changes the decoded regions on most pages.
 */
class LayoutAnalyzer private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : Closeable {

    private val inputNames: Set<String> = session.inputNames

    /** Detected on the first successful run; exposed for diagnostics. */
    var kind: LayoutModelKind = LayoutModelKind.V3
        private set

    /** Statistics from the last V4 decode, for the diagnostics screen. */
    var lastStats: LayoutV4Stats? = null
        private set

    fun analyze(source: Bitmap, threshold: Float): List<LayoutRegion> {
        val w = source.width
        val h = source.height
        if (w <= 0 || h <= 0) return emptyList()

        val pixels = IntArray(w * h)
        source.getPixels(pixels, 0, w, 0, 0, w, h)
        val chw = FloatBuffer.wrap(LayoutPreprocess.chw(pixels, w, h, INPUT))

        val tensors = ArrayList<OnnxTensor>(3)
        try {
            val image = OnnxTensor.createTensor(env, chw, longArrayOf(1, 3, INPUT.toLong(), INPUT.toLong()))
            tensors += image
            val feeds = LinkedHashMap<String, OnnxTensor>()
            feeds[nameFor("image", 0)] = image

            if (inputNames.contains("im_shape") || inputNames.size > 1) {
                // im_shape is the *resized* shape. Passing the original page size
                // shifts every box, because the graph divides by scale_factor a
                // second time.
                val t = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(floatArrayOf(INPUT.toFloat(), INPUT.toFloat())),
                    longArrayOf(1, 2),
                )
                tensors += t
                feeds[nameFor("im_shape", 1)] = t
            }
            val sf = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(floatArrayOf(INPUT.toFloat() / h, INPUT.toFloat() / w)),
                longArrayOf(1, 2),
            )
            tensors += sf
            feeds[nameFor("scale_factor", 2)] = sf

            session.run(feeds).use { result ->
                val boxes = findBoxOutput(result)
                    ?: throw LayoutException(
                        "The layout model produced no box output. " +
                            "Expected PP-DocLayoutV3 ([N,7]) or V4 ([N,10]).",
                    )
                return if (boxes.cols == LayoutV4Decode.COLS) {
                    kind = LayoutModelKind.V4
                    analyzeV4(result, boxes, threshold, w, h)
                } else {
                    kind = LayoutModelKind.V3
                    lastStats = null
                    postProcessV3(boxes.data, boxes.cols, threshold, w, h)
                }
            }
        } catch (e: LayoutException) {
            throw e
        } catch (e: Exception) {
            throw LayoutException(e.message ?: "Layout inference failed")
        } finally {
            tensors.forEach { runCatching { it.close() } }
        }
    }

    private class BoxOutput(val data: FloatArray, val cols: Int)

    private fun nameFor(preferred: String, positional: Int): String {
        if (inputNames.contains(preferred)) return preferred
        return inputNames.elementAtOrElse(positional) { preferred }
    }

    /** Locate the detection output by shape rather than by index. */
    private fun findBoxOutput(result: OrtSession.Result): BoxOutput? {
        for (i in 0 until result.size()) {
            val tensor = result.get(i) as? OnnxTensor ?: continue
            // The V3 export also emits int32 class ids and [N,200,200] masks,
            // and V4 emits int64 query ids and the relation matrices. Asking one
            // of those for a float buffer throws, so check the type first.
            if (tensor.info.type != OnnxJavaType.FLOAT) continue
            val shape = tensor.info.shape
            if (shape.size != 2) continue
            val cols = shape.last().toInt()
            if (cols != 7 && cols != 8 && cols != LayoutV4Decode.COLS) continue
            val buf = tensor.floatBuffer ?: continue
            val arr = FloatArray(buf.remaining())
            buf.get(arr)
            return BoxOutput(arr, cols)
        }
        return null
    }

    /**
     * Look an output up by name, falling back to its position. `Result` has no
     * `containsKey`; it is an `Iterable<Map.Entry<String, OnnxValue>>`, so the
     * name lookup goes through the iterator rather than `get(String)`, which
     * returns an Optional and throws once the result is closed.
     */
    private fun output(result: OrtSession.Result, name: String, index: Int): OnnxTensor? {
        for (entry in result) if (entry.key == name) return entry.value as? OnnxTensor
        return runCatching { result.get(index) as? OnnxTensor }.getOrNull()
    }

    /** Read a named-or-positional output as a flat float array. */
    private fun floatOutput(result: OrtSession.Result, name: String, index: Int): FloatArray? {
        val tensor = output(result, name, index) ?: return null
        if (tensor.info.type != OnnxJavaType.FLOAT) return null
        val buf = tensor.floatBuffer ?: return null
        return FloatArray(buf.remaining()).also { buf.get(it) }
    }

    private fun analyzeV4(
        result: OrtSession.Result,
        boxes: BoxOutput,
        threshold: Float,
        w: Int,
        h: Int,
    ): List<LayoutRegion> {
        val n = boxes.data.size / boxes.cols
        // Output order in the export: 0 boxes, 1 rows-per-page, 2 query index,
        // 3 relative logits, 4 reading-order logits, 5 deformation.
        val qi = readQueryIndex(result, n)
        val rel = floatOutput(result, "fetch_name_3", 3) ?: FloatArray(0)
        val roor = floatOutput(result, "fetch_name_4", 4) ?: FloatArray(0)
        val (regions, stats) = LayoutV4Decode.decode(
            boxes.data, qi, rel, roor, w, h, threshold,
        )
        lastStats = stats
        return regions.map {
            LayoutRegion(
                it.label, it.labelIndex, it.score,
                RectF(it.box.left, it.box.top, it.box.right, it.box.bottom),
                it.order, it.quad,
            )
        }
    }

    /** The query index is int64; some exports emit int32. Accept either. */
    private fun readQueryIndex(result: OrtSession.Result, n: Int): IntArray {
        val value = output(result, "fetch_name_2", 2) ?: return IntArray(0)
        return when (value.info.type) {
            OnnxJavaType.INT64 -> {
                val buf = value.longBuffer ?: return IntArray(0)
                IntArray(buf.remaining()) { buf.get().toInt() }
            }
            OnnxJavaType.INT32 -> {
                val buf = value.intBuffer ?: return IntArray(0)
                IntArray(buf.remaining()) { buf.get() }
            }
            else -> IntArray(0)
        }.takeIf { it.size >= n } ?: IntArray(0)
    }

    private fun postProcessV3(
        data: FloatArray,
        cols: Int,
        threshold: Float,
        imageW: Int,
        imageH: Int,
    ): List<LayoutRegion> {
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

        // V3 emits its own reading order; that is the whole point of V3.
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

        /** The 25 PP-DocLayout classes, in model index order. Same for V3 and V4. */
        val LABELS = LayoutV4Decode.LABELS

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
