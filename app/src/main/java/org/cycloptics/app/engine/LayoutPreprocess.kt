package org.cycloptics.app.engine

import kotlin.math.abs


import kotlin.math.max
import kotlin.math.min

/**
 * PP-DocLayout preprocessing, in pure Kotlin so the host test can compare it
 * against Pillow byte for byte.
 *
 * The official `inference.yml` says `interp: 2`, which is cv2.INTER_CUBIC, and
 * `keep_ratio: false`. Two details turn out to matter on real pages:
 *
 *  1. **Bicubic, not bilinear.** Android's `Bitmap.createScaledBitmap` is
 *     bilinear. Feeding bilinear pixels to this graph changes the decoded
 *     regions on 3 of the 4 reference pages -- boxes shift by a pixel and the
 *     reading order permutes. So the resize is done here.
 *  2. **Scale before resizing.** Dividing by 255 first and resizing in float
 *     avoids the rounding a uint8 resize introduces. Pillow's "F" mode gives
 *     exactly that, and it is what the reference fixtures use.
 *
 * The filter is Pillow's, not a textbook bicubic: when downscaling, Pillow
 * widens the kernel support by the reduction factor (its antialiasing), which
 * plain Catmull-Rom sampling does not do. `filterscale = max(1, scale)` below is
 * that behaviour.
 */
object LayoutPreprocess {

    /** Catmull-Rom, a = -0.5, as in Pillow's Resample. */
    private fun bicubicKernel(x: Double): Double {
        val a = -0.5
        val t = abs(x)
        if (t < 1.0) return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
        if (t < 2.0) return ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a
        return 0.0
    }

    private class Weights(val start: Int, val count: Int, val w: DoubleArray)

    /**
     * Pillow's `precompute_coeffs`, transcribed. Two details are easy to get
     * wrong and both show up immediately in the fixtures:
     *
     *  - the window is `int(center - support + 0.5)` .. `int(center + support
     *    + 0.5)` clipped to the image, not a floor/ceil pair; and
     *  - the weights are normalised **after** clipping. Normalising first and
     *    then dropping the out-of-range taps leaves a sum below 1, which darkens
     *    every border pixel (a constant image stops being constant).
     */
    private fun buildWeights(inSize: Int, outSize: Int): Array<Weights> {
        val scale = inSize.toDouble() / outSize
        val filterScale = max(1.0, scale)
        val support = 2.0 * filterScale
        return Array(outSize) { out ->
            val center = (out + 0.5) * scale
            var xmin = (center - support + 0.5).toInt()
            if (xmin < 0) xmin = 0
            var xmax = (center + support + 0.5).toInt()
            if (xmax > inSize) xmax = inSize
            val count = max(0, xmax - xmin)
            val w = DoubleArray(count)
            var sum = 0.0
            for (k in 0 until count) {
                val v = bicubicKernel((xmin + k - center + 0.5) / filterScale)
                w[k] = v
                sum += v
            }
            if (sum != 0.0) for (k in 0 until count) w[k] /= sum
            Weights(xmin, count, w)
        }
    }

    /**
     * Resize one float plane with Pillow's bicubic filter. Separable:
     * horizontal pass then vertical, matching Pillow's order.
     */
    fun resizePlane(src: FloatArray, inW: Int, inH: Int, outW: Int, outH: Int): FloatArray {
        if (inW == outW && inH == outH) return src.copyOf()
        val hx = buildWeights(inW, outW)
        val mid = FloatArray(outW * inH)
        for (y in 0 until inH) {
            val row = y * inW
            val dst = y * outW
            for (x in 0 until outW) {
                val wt = hx[x]
                var acc = 0.0
                for (k in 0 until wt.count) acc += wt.w[k] * src[row + wt.start + k]
                mid[dst + x] = acc.toFloat()
            }
        }
        val vy = buildWeights(inH, outH)
        val out = FloatArray(outW * outH)
        for (y in 0 until outH) {
            val wt = vy[y]
            val dst = y * outW
            for (x in 0 until outW) {
                var acc = 0.0
                for (k in 0 until wt.count) acc += wt.w[k] * mid[(wt.start + k) * outW + x]
                out[dst + x] = acc.toFloat()
            }
        }
        return out
    }

    /**
     * ARGB pixels to three float planes in [0,1], RGB order, scaled before any
     * resampling. The alpha channel is ignored: the model wants RGB.
     */
    fun toPlanes(pixels: IntArray, w: Int, h: Int): Array<FloatArray> {
        val n = w * h
        val r = FloatArray(n)
        val g = FloatArray(n)
        val b = FloatArray(n)
        for (i in 0 until n) {
            val p = pixels[i]
            r[i] = ((p shr 16) and 0xff) / 255f
            g[i] = ((p shr 8) and 0xff) / 255f
            b[i] = (p and 0xff) / 255f
        }
        return arrayOf(r, g, b)
    }

    /**
     * The full model input: `[1,3,size,size]` RGB, scaled to [0,1] before a
     * bicubic stretch, with the overshoot the cubic kernel produces clipped
     * back into range.
     */
    fun chw(pixels: IntArray, w: Int, h: Int, size: Int): FloatArray {
        val planes = toPlanes(pixels, w, h)
        val out = FloatArray(3 * size * size)
        val plane = size * size
        for (c in 0 until 3) {
            val resized = resizePlane(planes[c], w, h, size, size)
            val base = c * plane
            for (i in 0 until plane) out[base + i] = min(1f, max(0f, resized[i]))
        }
        return out
    }
}
