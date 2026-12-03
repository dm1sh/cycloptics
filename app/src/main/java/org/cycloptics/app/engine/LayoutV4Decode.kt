package org.cycloptics.app.engine

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * PP-DocLayoutV4 output decoding, in pure Kotlin so it can be tested on the host
 * against the Python reference (`conversion/layout_reference.py`).
 *
 * V4 is not V3 with a bigger number. The export changed shape and meaning:
 *
 * ```
 * V3  [N,7]   class, score, x1, y1, x2, y2, order
 * V4  [N,10]  class, score, TLx,TLy, TRx,TRy, BRx,BRy, BLx,BLy   (a quad)
 *     [1,N]     int64 query index -- NOT a permutation, see below
 *     [1,N,N]   relative-order logits, antisymmetric
 *     [1,N,N]   reading-order logits, diagonal masked to about -1e4
 *     [1,5]     roll degrees, quadrant confidence, shear, keystone x, keystone y
 * ```
 *
 * The order is no longer a column. It has to be decoded from the two matrices,
 * and the query index is what maps a detection row to a matrix row. One query
 * detected under several labels appears more than once in the index vector, so
 * it is not a permutation and cannot be used as a sort key: duplicates must
 * share a rank, which is why [computeReadingOrder] works on the unique ids and
 * maps the result back.
 *
 * Transcribed from PaddleX (Apache-2.0):
 *   `models/layout_analysis/utils.py`       -- reading order
 *   `models/layout_analysis/processors.py`  -- nms_quad, full-page image policy
 */

/** Four corners in source-image pixels: top-left, top-right, bottom-right, bottom-left. */
data class LayoutQuad(val points: FloatArray) {
    init {
        require(points.size == 8) { "a quad needs 4 points, got ${points.size / 2}" }
    }

    fun x(i: Int) = points[i * 2]
    fun y(i: Int) = points[i * 2 + 1]

    /** Shoelace area. Corners are in cyclic order, so no sorting is needed. */
    fun area(): Float {
        var a = 0.0
        for (i in 0 until 4) {
            val j = (i + 1) % 4
            a += x(i).toDouble() * y(j) - x(j).toDouble() * y(i)
        }
        return (abs(a) / 2.0).toFloat()
    }

    fun minX() = min(min(x(0), x(1)), min(x(2), x(3)))
    fun maxX() = max(max(x(0), x(1)), max(x(2), x(3)))
    fun minY() = min(min(y(0), y(1)), min(y(2), y(3)))
    fun maxY() = max(max(y(0), y(1)), max(y(2), y(3)))

    fun bounds(): LayoutBox = LayoutBox(minX(), minY(), maxX(), maxY())

    override fun equals(other: Any?): Boolean =
        other is LayoutQuad && points.contentEquals(other.points)

    override fun hashCode(): Int = points.contentHashCode()
}

/** A kept V4 detection, before it becomes a [LayoutCandidate]. */
data class LayoutV4Region(
    val label: String,
    val labelIndex: Int,
    val score: Float,
    val box: LayoutBox,
    val quad: LayoutQuad,
    val order: Int,
    /** Row in the raw model output, for diagnostics and parity fixtures. */
    val row: Int,
)

/** What the decode did, so the UI and the logs can explain a surprising result. */
data class LayoutV4Stats(
    val aboveThreshold: Int = 0,
    val afterNms: Int = 0,
    val droppedFullPage: Int = 0,
    val regions: Int = 0,
)

object LayoutV4Decode {

    const val COLS = 10
    const val IOU_SAME_CLASS = 0.6f
    const val IOU_DIFF_CLASS = 0.98f

    /** Landscape pages tolerate a smaller "this is the whole page" box. */
    private const val FULL_PAGE_LANDSCAPE = 0.82f
    private const val FULL_PAGE_PORTRAIT = 0.93f

    val LABELS = listOf(
        "abstract", "algorithm", "aside_text", "chart", "content",
        "display_formula", "doc_title", "figure_title", "footer", "footer_image",
        "footnote", "formula_number", "header", "header_image", "image",
        "inline_formula", "number", "paragraph_title", "reference", "reference_content",
        "seal", "table", "text", "vertical_text", "vision_footnote",
    )
    private val IMAGE_CLASS = LABELS.indexOf("image")

    // ------------------------------------------------------------ reading order

    /**
     * Ranks for [qi], 0-based. [rel] and [roor] are the full N x N logits,
     * row-major; only the rows and columns named by [qi] are consulted.
     *
     * Duplicated query ids get the same rank, which is what PaddleX does: a
     * query kept under two labels is one element in the reading flow.
     */
    fun computeReadingOrder(qi: IntArray, rel: FloatArray, roor: FloatArray, n: Int): IntArray {
        if (qi.size <= 1) return IntArray(qi.size)
        val unique = qi.distinct().sorted()
        val m = unique.size
        val subRel = FloatArray(m * m)
        val subRoor = FloatArray(m * m)
        for (i in 0 until m) {
            for (j in 0 until m) {
                subRel[i * m + j] = rel[unique[i] * n + unique[j]]
                subRoor[i * m + j] = roor[unique[i] * n + unique[j]]
            }
        }
        val pos = orderSingle(subRoor, subRel, m)
        val rankOf = HashMap<Int, Int>(m * 2)
        for (i in 0 until m) rankOf[unique[i]] = pos[i]
        return IntArray(qi.size) { rankOf[qi[it]] ?: 0 }
    }

    /** The single-image order decode: threshold, break cycles, sort components. */
    private fun orderSingle(roor: FloatArray, rel: FloatArray, n: Int): IntArray {
        // Step 1: candidate edges are the strictly positive off-diagonal logits.
        val edges = LinkedHashMap<Long, Float>()
        for (i in 0 until n) {
            for (j in 0 until n) {
                if (i == j) continue
                val v = roor[i * n + j]
                if (v > 0f) edges[i.toLong() * n + j] = v
            }
        }

        // Step 2: drop the weakest edge of each cycle until it is a DAG.
        val dag = removeCycles(n, edges)

        // Step 3: weakly connected components of that DAG.
        val comps = connectedComponents(n, dag)

        // Step 4: Borda votes. The logits reach +-1e4 on masked entries, so the
        // naive 1/(1+exp(-x)) overflows; this form is stable for both signs.
        val scores = FloatArray(n * n)
        for (i in 0 until n) {
            for (j in 0 until n) {
                if (i == j) continue
                val v = rel[i * n + j]
                val e = exp(-abs(v.toDouble()))
                scores[i * n + j] = (if (v >= 0f) 1.0 / (1.0 + e) else e / (1.0 + e)).toFloat()
            }
        }
        val votes = DoubleArray(n)
        for (i in 0 until n) for (j in 0 until n) votes[j] += scores[i * n + j]

        // Step 5: order inside each component.
        val sequences = ArrayList<List<Int>>(comps.size)
        for (comp in comps) {
            if (comp.size == 1) {
                sequences.add(comp)
                continue
            }
            val sorted = comp.sorted()
            val local = IntArray(n) { -1 }
            for (k in sorted.indices) local[sorted[k]] = k
            val m = sorted.size
            val localEdges = ArrayList<Pair<Int, Int>>()
            for ((u, v) in dag) if (local[u] >= 0 && local[v] >= 0) {
                localEdges.add(local[u] to local[v])
            }
            val localRel = FloatArray(m * m)
            for (i in 0 until m) for (j in 0 until m) {
                localRel[i * m + j] = scores[sorted[i] * n + sorted[j]]
            }
            sequences.add(topologicalSort(m, localEdges, localRel).map { sorted[it] })
        }

        // Step 6: components in ascending mean vote. A stable sort keeps the
        // discovery order on ties, matching numpy's argsort behaviour here.
        val order = comps.indices.sortedBy { ci ->
            comps[ci].sumOf { votes[it] } / comps[ci].size
        }

        val pos = IntArray(n)
        var rank = 0
        for (ci in order) for (node in sequences[ci]) pos[node] = rank++
        return pos
    }

    private fun key(i: Int, j: Int, n: Int) = i.toLong() * n + j

    private fun removeCycles(n: Int, edges: LinkedHashMap<Long, Float>): List<Pair<Int, Int>> {
        val live = LinkedHashMap(edges)
        while (true) {
            val cycle = findCycle(n, live.keys, n) ?: break
            var best = -1L
            var conf = Float.MAX_VALUE
            for (k in cycle.indices) {
                val i = cycle[k]
                val j = cycle[(k + 1) % cycle.size]
                val e = key(i, j, n)
                val v = live[e]
                if (v != null && v < conf) {
                    best = e
                    conf = v
                }
            }
            if (best < 0) break
            live.remove(best)
        }
        return live.keys.map { (it / n).toInt() to (it % n).toInt() }
    }

    /** First cycle found by DFS, in path order. Iterative: N can be 300. */
    private fun findCycle(n: Int, edgeKeys: Collection<Long>, stride: Int): List<Int>? {
        val graph = Array(n) { ArrayList<Int>() }
        for (e in edgeKeys) graph[(e / stride).toInt()].add((e % stride).toInt())
        val visited = BooleanArray(n)
        val onStack = BooleanArray(n)
        for (root in 0 until n) {
            if (visited[root]) continue
            val path = ArrayList<Int>()
            val next = IntArray(n)
            // Explicit stack of (node, child cursor).
            val stack = ArrayList<Int>()
            stack.add(root)
            visited[root] = true
            onStack[root] = true
            path.add(root)
            while (stack.isNotEmpty()) {
                val v = stack.last()
                if (next[v] < graph[v].size) {
                    val nb = graph[v][next[v]++]
                    if (!visited[nb]) {
                        visited[nb] = true
                        onStack[nb] = true
                        path.add(nb)
                        stack.add(nb)
                    } else if (onStack[nb]) {
                        return path.subList(path.indexOf(nb), path.size).toList()
                    }
                } else {
                    stack.removeAt(stack.size - 1)
                    path.removeAt(path.size - 1)
                    onStack[v] = false
                }
            }
        }
        return null
    }

    /** Kahn, choosing the ready node with the highest Borda sum among the ready set. */
    private fun topologicalSort(n: Int, edges: List<Pair<Int, Int>>, rel: FloatArray): List<Int> {
        val graph = Array(n) { ArrayList<Int>() }
        val indeg = IntArray(n)
        for ((i, j) in edges) {
            graph[i].add(j)
            indeg[j]++
        }
        val ready = ArrayList<Int>()
        for (i in 0 until n) if (indeg[i] == 0) ready.add(i)
        val out = ArrayList<Int>(n)
        while (ready.isNotEmpty()) {
            var best = ready[0]
            if (ready.size > 1) {
                var bestScore = -1.0
                for (c in ready) {
                    var s = 0.0
                    for (o in ready) if (o != c) s += rel[c * n + o]
                    if (s > bestScore || (s == bestScore && c < best)) {
                        bestScore = s
                        best = c
                    }
                }
            }
            ready.remove(best)
            out.add(best)
            for (nb in graph[best]) if (--indeg[nb] == 0) ready.add(nb)
        }
        return out
    }

    private fun connectedComponents(n: Int, edges: List<Pair<Int, Int>>): List<List<Int>> {
        val parent = IntArray(n) { it }
        fun find(x: Int): Int {
            var v = x
            while (parent[v] != v) {
                parent[v] = parent[parent[v]]
                v = parent[v]
            }
            return v
        }
        for ((i, j) in edges) {
            val a = find(i)
            val b = find(j)
            if (a != b) parent[a] = b
        }
        val groups = LinkedHashMap<Int, ArrayList<Int>>()
        for (i in 0 until n) groups.getOrPut(find(i)) { ArrayList() }.add(i)
        return groups.values.toList()
    }

    // ------------------------------------------------------------ quad geometry

    /**
     * Intersection area of two convex quads, by Sutherland-Hodgman clipping.
     * Checked against shapely on 4000 random rotated pairs: worst difference
     * 9.4e-11. A geometry library would be a dependency for six lines of maths.
     */
    fun intersectionArea(subject: LayoutQuad, clipper: LayoutQuad): Float {
        // Disjoint bounding boxes cannot share area; this is also the common case.
        if (subject.maxX() <= clipper.minX() || clipper.maxX() <= subject.minX() ||
            subject.maxY() <= clipper.minY() || clipper.maxY() <= subject.minY()
        ) {
            return 0f
        }
        val cp = ArrayList<DoubleArray>(4)
        for (i in 0 until 4) cp.add(doubleArrayOf(clipper.x(i).toDouble(), clipper.y(i).toDouble()))
        // Orient the clip polygon so the half-plane test keeps the interior.
        var signed = 0.0
        for (i in 0 until 4) {
            val j = (i + 1) % 4
            signed += cp[i][0] * cp[j][1] - cp[j][0] * cp[i][1]
        }
        if (signed < 0) cp.reverse()

        var out = ArrayList<DoubleArray>(4)
        for (i in 0 until 4) out.add(doubleArrayOf(subject.x(i).toDouble(), subject.y(i).toDouble()))
        for (i in 0 until 4) {
            if (out.isEmpty()) break
            val a = cp[i]
            val b = cp[(i + 1) % 4]
            val input = out
            out = ArrayList()
            for (j in input.indices) {
                val cur = input[j]
                val prev = input[(j + input.size - 1) % input.size]
                val curIn = side(cur, a, b) >= 0
                val prevIn = side(prev, a, b) >= 0
                if (curIn) {
                    if (!prevIn) out.add(cross(prev, cur, a, b))
                    out.add(cur)
                } else if (prevIn) {
                    out.add(cross(prev, cur, a, b))
                }
            }
        }
        return polygonArea(out)
    }

    private fun side(p: DoubleArray, a: DoubleArray, b: DoubleArray) =
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    private fun cross(p1: DoubleArray, p2: DoubleArray, a: DoubleArray, b: DoubleArray): DoubleArray {
        val den = (p1[0] - p2[0]) * (a[1] - b[1]) - (p1[1] - p2[1]) * (a[0] - b[0])
        if (abs(den) < 1e-12) return p2
        val t = ((p1[0] - a[0]) * (a[1] - b[1]) - (p1[1] - a[1]) * (a[0] - b[0])) / den
        return doubleArrayOf(p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
    }

    private fun polygonArea(p: List<DoubleArray>): Float {
        if (p.size < 3) return 0f
        var a = 0.0
        for (i in p.indices) {
            val j = (i + 1) % p.size
            a += p[i][0] * p[j][1] - p[j][0] * p[i][1]
        }
        return (abs(a) / 2.0).toFloat()
    }

    fun iou(a: LayoutQuad, b: LayoutQuad, areaA: Float, areaB: Float): Float {
        val inter = intersectionArea(a, b)
        val union = areaA + areaB - inter
        return if (union <= 0f) 0f else inter / union
    }

    // ------------------------------------------------------------ post-process

    /**
     * Full V4 post-process. [rows] is the [N,10] detection output, [qi] the
     * query index vector, [rel]/[roor] the N x N logits, all in source-image
     * coordinates already (the graph applies scale_factor itself).
     *
     * Order of operations matters and follows PaddleX exactly: threshold, then
     * reading order, then NMS, then the full-page image policy, then sort. Doing
     * NMS before the order decode would rank queries that are about to be
     * suppressed and shift every later rank.
     */
    fun decode(
        rows: FloatArray,
        qi: IntArray,
        rel: FloatArray,
        roor: FloatArray,
        imageW: Int,
        imageH: Int,
        threshold: Float,
        labels: List<String> = LABELS,
    ): Pair<List<LayoutV4Region>, LayoutV4Stats> {
        val n = rows.size / COLS
        if (n == 0 || imageW <= 0 || imageH <= 0) {
            return emptyList<LayoutV4Region>() to LayoutV4Stats()
        }

        // Threshold on score and a valid class. Strictly greater, as upstream.
        val keep = ArrayList<Int>()
        for (i in 0 until n) {
            if (rows[i * COLS + 1] > threshold && rows[i * COLS] > -1f) keep.add(i)
        }
        if (keep.isEmpty()) return emptyList<LayoutV4Region>() to LayoutV4Stats()

        val quads = keep.map { i -> LayoutQuad(rows.copyOfRange(i * COLS + 2, i * COLS + 10)) }
        val cls = IntArray(keep.size) { rows[keep[it] * COLS].roundToInt() }
        val score = FloatArray(keep.size) { rows[keep[it] * COLS + 1] }

        // The relation matrices are indexed by query id, not by detection row.
        // For the shipped export both happen to be 300, but they are different
        // axes: several rows can share a query, and a reduced test case can have
        // fewer queries than rows. The stride comes from the matrix itself.
        val queries = Math.sqrt(rel.size.toDouble()).toInt()
        val keptQi = IntArray(keep.size) { qi[keep[it]] }
        val hasRelations = queries > 0 && queries * queries == rel.size &&
            roor.size == rel.size && qi.size >= n &&
            keptQi.all { it in 0 until queries }
        val order = if (hasRelations) {
            computeReadingOrder(keptQi, rel, roor, queries)
        } else {
            // A V4 export without the relation heads still has to lay out.
            IntArray(keep.size) { it }
        }

        // NMS on quad IoU, highest score first.
        val areas = FloatArray(keep.size) { quads[it].area() }
        // Ascending then reversed, to match numpy's argsort(...)[::-1]: on an
        // exact score tie the later row wins, which the parity fixtures check.
        val byScore = (0 until keep.size).sortedBy { score[it] }.reversed()
        val alive = BooleanArray(keep.size) { true }
        val selected = ArrayList<Int>()
        for (idx in byScore) {
            if (!alive[idx]) continue
            selected.add(idx)
            for (other in byScore) {
                if (other == idx || !alive[other]) continue
                val thr = if (cls[idx] == cls[other]) IOU_SAME_CLASS else IOU_DIFF_CLASS
                if (iou(quads[idx], quads[other], areas[idx], areas[other]) >= thr) {
                    alive[other] = false
                }
            }
        }
        val afterNms = selected.size

        // Drop "image" boxes that are effectively the whole page, unless that
        // would leave nothing at all.
        val imageClass = labels.indexOf("image").let { if (it >= 0) it else IMAGE_CLASS }
        val pageArea = imageW.toFloat() * imageH.toFloat()
        val areaLimit = (if (imageW > imageH) FULL_PAGE_LANDSCAPE else FULL_PAGE_PORTRAIT) * pageArea
        val fullPage = BooleanArray(keep.size)
        if (selected.size > 1) {
            for (t in selected) if (cls[t] == imageClass && areas[t] > areaLimit) fullPage[t] = true
        }
        val survivors = selected.filter { !fullPage[it] }
        val final = if (survivors.isEmpty()) selected else survivors
        val dropped = selected.size - final.size

        val regions = final.sortedBy { order[it] }.mapNotNull { t ->
            val q = quads[t]
            val x1 = q.minX().roundToInt().coerceIn(0, imageW).toFloat()
            val y1 = q.minY().roundToInt().coerceIn(0, imageH).toFloat()
            val x2 = q.maxX().roundToInt().coerceIn(0, imageW).toFloat()
            val y2 = q.maxY().roundToInt().coerceIn(0, imageH).toFloat()
            if (x2 <= x1 || y2 <= y1) return@mapNotNull null
            val ci = cls[t]
            LayoutV4Region(
                label = labels.getOrElse(ci) { ci.toString() },
                labelIndex = ci,
                score = score[t],
                box = LayoutBox(x1, y1, x2, y2),
                quad = q,
                order = order[t],
                row = keep[t],
            )
        }
        return regions to LayoutV4Stats(keep.size, afterNms, dropped, regions.size)
    }
}
