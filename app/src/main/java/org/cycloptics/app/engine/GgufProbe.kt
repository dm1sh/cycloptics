package org.cycloptics.app.engine

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Reads just enough of a GGUF header to tell the user what they picked.
 *
 * This exists because the single most common PaddleOCR-VL mistake is supplying
 * a decoder-only GGUF with no vision tower, or supplying the mmproj twice.
 * Catching that in the picker is much friendlier than a native load failure.
 */
object GgufProbe {

    data class Info(
        val architecture: String?,
        val fileType: Int?,
        val tensorCount: Long,
        val isProjector: Boolean,
        val name: String?,
    ) {
        val quantLabel: String get() = fileType?.let(::fileTypeName) ?: "unknown"
    }

    private const val T_UINT8 = 0
    private const val T_INT8 = 1
    private const val T_UINT16 = 2
    private const val T_INT16 = 3
    private const val T_UINT32 = 4
    private const val T_INT32 = 5
    private const val T_FLOAT32 = 6
    private const val T_BOOL = 7
    private const val T_STRING = 8
    private const val T_ARRAY = 9
    private const val T_UINT64 = 10
    private const val T_INT64 = 11
    private const val T_FLOAT64 = 12

    fun probe(input: InputStream): Info? {
        val counting = CountingInputStream(input)
        val raw = counting.buffered()
        return try {
            val magic = ByteArray(4)
            if (raw.read(magic) != 4 || String(magic, Charsets.US_ASCII) != "GGUF") return null
            leInt(raw) // version
            val tensors = leLong(raw)
            val kvCount = leLong(raw)

            var arch: String? = null
            var name: String? = null
            var fileType: Int? = null
            var projector = false

            var i = 0L
            while (i < kvCount && i < 4096) {
                val key = readString(raw) ?: break
                val type = leInt(raw)
                when {
                    key == "general.architecture" && type == T_STRING -> arch = readString(raw)
                    key == "general.name" && type == T_STRING -> name = readString(raw)
                    key == "general.file_type" -> fileType = readScalarInt(raw, type)
                    else -> {
                        if (key.startsWith("clip.") || key.startsWith("vision.")) projector = true
                        skipValue(raw, type)
                    }
                }
                i++
            }
            // A projector carries a vision section; a decoder never does.
            if (!projector && arch != null && arch.contains("clip", ignoreCase = true)) projector = true
            Info(arch, fileType, tensors, projector, name)
        } catch (_: Exception) {
            null
        }
    }

    private fun readScalarInt(s: InputStream, type: Int): Int? = when (type) {
        T_UINT8, T_INT8 -> s.read()
        T_UINT16, T_INT16 -> leInt16(s)
        T_UINT32, T_INT32 -> leInt(s)
        T_UINT64, T_INT64 -> leLong(s).toInt()
        else -> { skipValue(s, type); null }
    }

    private fun skipValue(s: InputStream, type: Int) {
        when (type) {
            T_UINT8, T_INT8, T_BOOL -> skip(s, 1)
            T_UINT16, T_INT16 -> skip(s, 2)
            T_UINT32, T_INT32, T_FLOAT32 -> skip(s, 4)
            T_UINT64, T_INT64, T_FLOAT64 -> skip(s, 8)
            T_STRING -> readString(s)
            T_ARRAY -> {
                val elemType = leInt(s)
                val n = leLong(s)
                if (elemType == T_STRING) {
                    repeat(n.coerceAtMost(1_000_000).toInt()) { readString(s) }
                } else {
                    val w = elementWidth(elemType)
                    if (w > 0) skip(s, w * n) else repeat(n.coerceAtMost(4096).toInt()) { skipValue(s, elemType) }
                }
            }
            else -> throw IllegalArgumentException("bad gguf type $type")
        }
    }

    private fun elementWidth(t: Int): Long = when (t) {
        T_UINT8, T_INT8, T_BOOL -> 1
        T_UINT16, T_INT16 -> 2
        T_UINT32, T_INT32, T_FLOAT32 -> 4
        T_UINT64, T_INT64, T_FLOAT64 -> 8
        else -> -1
    }

    private fun readString(s: InputStream): String? {
        val n = leLong(s)
        if (n < 0 || n > 16_000_000) return null
        val buf = ByteArray(n.toInt())
        var read = 0
        while (read < buf.size) {
            val r = s.read(buf, read, buf.size - read)
            if (r < 0) return null
            read += r
        }
        return String(buf, Charsets.UTF_8)
    }

    private fun leInt16(s: InputStream): Int {
        val b = ByteArray(2); readFully(s, b)
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).short.toInt()
    }

    private fun leInt(s: InputStream): Int {
        val b = ByteArray(4); readFully(s, b)
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).int
    }

    private fun leLong(s: InputStream): Long {
        val b = ByteArray(8); readFully(s, b)
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).long
    }

    private fun readFully(s: InputStream, b: ByteArray) {
        var off = 0
        while (off < b.size) {
            val r = s.read(b, off, b.size - off)
            if (r < 0) throw java.io.EOFException()
            off += r
        }
    }

    private fun skip(s: InputStream, n: Long) {
        var left = n
        val buf = ByteArray(8192)
        while (left > 0) {
            val want = minOf(left, buf.size.toLong()).toInt()
            val r = s.read(buf, 0, want)
            if (r < 0) throw java.io.EOFException()
            left -= r
        }
    }

    fun fileTypeName(t: Int): String = when (t) {
        0 -> "F32"; 1 -> "F16"; 2 -> "Q4_0"; 3 -> "Q4_1"
        7 -> "Q8_0"; 8 -> "Q5_0"; 9 -> "Q5_1"
        10 -> "Q2_K"; 11 -> "Q3_K_S"; 12 -> "Q3_K_M"; 13 -> "Q3_K_L"
        14 -> "Q4_K_S"; 15 -> "Q4_K_M"; 16 -> "Q5_K_S"; 17 -> "Q5_K_M"; 18 -> "Q6_K"
        19 -> "IQ2_XXS"; 20 -> "IQ2_XS"; 21 -> "IQ3_XXS"; 22 -> "IQ1_S"
        23 -> "IQ4_NL"; 24 -> "IQ3_S"; 25 -> "IQ2_S"; 26 -> "IQ4_XS"
        27 -> "IQ1_M"; 28 -> "BF16"; 30 -> "TQ1_0"; 31 -> "TQ2_0"
        else -> "type $t"
    }

    private class CountingInputStream(val inner: InputStream) : InputStream() {
        override fun read(): Int = inner.read()
        override fun read(b: ByteArray, off: Int, len: Int): Int = inner.read(b, off, len)
    }
}
