package org.cycloptics.app.engine

import java.io.File
import java.io.InputStream

/**
 * Reads the `.litertlm` container header — enough to tell which PaddleOCR-VL
 * bundle the user picked, without reading a gigabyte of weights.
 *
 * Layout (schema/core/litertlm_header_schema.fbs, schema/core/litertlm_read.cc):
 * ```
 * [0:8]   magic "LITERTLM"
 * [8:20]  major/minor/patch, 3x uint32 LE
 * [20:24] padding
 * [24:32] header_end_offset, uint64 LE
 * [32:..] FlatBuffer LiteRTLMMetaData
 * ```
 * The two published bundles differ in exactly one section, the text decoder:
 * `tf_lite_prefill_decode` is 725,540,096 B with fp16 weights and 375,345,152 B
 * with int8. The other seven sections are byte-identical. So the section table
 * identifies the variant even if the file has been renamed.
 *
 * Deliberately dependency-free and Android-free so it can be exercised on a JVM
 * against real headers (see tests/litertlm_header_reference.py).
 */
object LiteRtLmHeader {

    const val TYPE_TFLITE_MODEL = 3
    const val TYPE_SP_TOKENIZER = 4
    const val TYPE_LLM_METADATA = 5
    const val TYPE_TFLITE_WEIGHTS = 7

    private const val MAGIC = "LITERTLM"

    /** Real bundles use 1080 bytes; refuse to allocate for a corrupt claim. */
    private const val MAX_HEADER_BYTES = 8L * 1024 * 1024

    /**
     * Midway between the measured int8 (375 MB) and fp16 (726 MB) decoder
     * sections. int8 stores the 127 decoder linears at one byte per weight
     * instead of two, which is what halves that section.
     */
    private const val INT8_DECODER_MAX_BYTES = 550_000_000L

    enum class Variant { INT8_DECODER, FP16_DECODER, UNKNOWN }

    class NotLiteRtLm(message: String) : RuntimeException(message)

    data class Section(
        val dataType: Int,
        val begin: Long,
        val end: Long,
        val items: Map<String, String>,
    ) {
        val size: Long get() = end - begin
        val modelType: String? get() = items["model_type"]
    }

    data class Info(
        val version: String,
        val fileBytes: Long,
        val sections: List<Section>,
        val systemMetadata: Map<String, String>,
    ) {
        val decoderBytes: Long?
            get() = sections.firstOrNull {
                it.dataType == TYPE_TFLITE_MODEL && it.modelType == "tf_lite_prefill_decode"
            }?.size

        val hasVision: Boolean
            get() = sections.any { it.modelType == "tf_lite_vision_encoder" }

        val hasTokenizer: Boolean
            get() = sections.any { it.dataType == TYPE_SP_TOKENIZER }

        val variant: Variant
            get() {
                val d = decoderBytes ?: return Variant.UNKNOWN
                if (d <= 0) return Variant.UNKNOWN
                return if (d < INT8_DECODER_MAX_BYTES) Variant.INT8_DECODER else Variant.FP16_DECODER
            }

        /** One line for the log and the Models screen. */
        fun describe(): String = buildString {
            append("litertlm ").append(version)
            append(", ").append(sections.size).append(" sections")
            append(", decoder=").append(variant)
            decoderBytes?.let { append(" (").append(it / (1024 * 1024)).append(" MiB)") }
            append(", vision=").append(hasVision)
        }
    }

    /**
     * Reads only the header. [file] must be a real path — LiteRT-LM opens models
     * by path, and so does this.
     */
    fun read(file: File): Info = file.inputStream().use { read(it, file.length()) }

    /**
     * Same, for a Storage Access Framework stream. [fileBytes] comes from the
     * provider's SIZE column and is what section offsets are validated against;
     * pass 0 to skip that check when the size is unknown.
     *
     * Only the header is consumed, so identifying a 1.4 GB pick costs about a
     * kilobyte of I/O and no staging.
     */
    fun read(input: InputStream, fileBytes: Long): Info {
        val fixed = ByteArray(32)
        readFully(input, fixed)
        val magic = String(fixed, 0, 8, Charsets.US_ASCII)
        if (magic != MAGIC) {
            throw NotLiteRtLm(
                "Not a LiteRT-LM bundle: expected the LITERTLM magic, found \"$magic\". " +
                    "Pick a .litertlm file, not a .gguf.",
            )
        }
        val major = leInt(fixed, 8)
        val minor = leInt(fixed, 12)
        val patch = leInt(fixed, 16)
        if (major != 1) {
            throw NotLiteRtLm("Unsupported .litertlm major version $major (expected 1).")
        }
        val headerEnd = leLong(fixed, 24)
        if (headerEnd <= 32 || headerEnd > MAX_HEADER_BYTES) {
            throw NotLiteRtLm("The .litertlm header claims an impossible size ($headerEnd).")
        }
        if (fileBytes > 0 && headerEnd > fileBytes) {
            throw NotLiteRtLm("The .litertlm header is larger than the file ($headerEnd > $fileBytes).")
        }
        val body = ByteArray((headerEnd - 32).toInt())
        readFully(input, body)
        return parse(body, fileBytes, "$major.$minor.$patch")
    }

    private fun readFully(input: InputStream, into: ByteArray) {
        var off = 0
        while (off < into.size) {
            val n = input.read(into, off, into.size - off)
            if (n <= 0) {
                throw NotLiteRtLm("File is too short to be a .litertlm bundle.")
            }
            off += n
        }
    }

    /** [buf] is the FlatBuffer, i.e. the file from byte 32 to header_end. */
    private fun parse(buf: ByteArray, total: Long, version: String): Info {
        val fb = Flat(buf)
        val root = fb.table(0)

        val sys = LinkedHashMap<String, String>()
        fb.field(root, 4)?.let { sp ->
            fb.field(fb.table(sp), 4)?.let { ep ->
                val (pos, n) = fb.vector(ep)
                for (i in 0 until n) sys.putAll(fb.kv(fb.table(pos + 4 * i)))
            }
        }

        val sections = ArrayList<Section>()
        val sm = fb.field(root, 6)
            ?: throw NotLiteRtLm("The .litertlm header has no section table.")
        val op = fb.field(fb.table(sm), 4)
            ?: throw NotLiteRtLm("The .litertlm section table is empty.")
        val (pos, n) = fb.vector(op)
        if (n <= 0 || n > 256) throw NotLiteRtLm("Implausible section count: $n")
        for (i in 0 until n) {
            val t = fb.table(pos + 4 * i)
            val begin = fb.field(t, 6)?.let { fb.u64(it) } ?: 0L
            val end = fb.field(t, 8)?.let { fb.u64(it) } ?: 0L
            val type = fb.field(t, 10)?.let { fb.u8(it) } ?: 0
            val items = LinkedHashMap<String, String>()
            fb.field(t, 4)?.let { ip ->
                val (ipos, ino) = fb.vector(ip)
                for (j in 0 until ino) items.putAll(fb.kv(fb.table(ipos + 4 * j)))
            }
            if (begin < 0 || end < begin || (total > 0 && end > total)) {
                throw NotLiteRtLm("Section $i lies outside the file ($begin..$end of $total).")
            }
            sections += Section(type, begin, end, items)
        }

        return Info(version, total, sections, sys)
    }

    private fun leInt(b: ByteArray, o: Int): Int =
        (b[o].toInt() and 0xff) or ((b[o + 1].toInt() and 0xff) shl 8) or
            ((b[o + 2].toInt() and 0xff) shl 16) or ((b[o + 3].toInt() and 0xff) shl 24)

    private fun leLong(b: ByteArray, o: Int): Long {
        var v = 0L
        for (i in 7 downTo 0) v = (v shl 8) or (b[o + i].toLong() and 0xff)
        return v
    }

    /**
     * Just enough FlatBuffers to walk the header: tables, vtables, strings and
     * vectors of tables. Positions are relative to the FlatBuffer root, which is
     * byte 32 of the file.
     */
    private class Flat(val b: ByteArray) {
        fun u8(p: Int): Int = b[p].toInt() and 0xff
        private fun u16(p: Int): Int = (b[p].toInt() and 0xff) or ((b[p + 1].toInt() and 0xff) shl 8)
        private fun i32(p: Int): Int = leInt(b, p)
        fun u64(p: Int): Long = leLong(b, p)

        /** Follow the uoffset stored at [p] to a table/string/vector. */
        fun table(p: Int): Int {
            val t = p + i32(p)
            if (t < 0 || t >= b.size) throw NotLiteRtLm("Corrupt .litertlm header (offset).")
            return t
        }

        /** Absolute position of vtable slot [slot], or null when absent. */
        fun field(t: Int, slot: Int): Int? {
            val vt = t - i32(t)
            if (vt < 0 || vt + 2 > b.size) return null
            if (slot >= u16(vt)) return null
            val off = u16(vt + slot)
            return if (off == 0) null else t + off
        }

        fun string(p: Int): String {
            val s = table(p)
            val n = i32(s)
            if (n < 0 || s + 4 + n > b.size) throw NotLiteRtLm("Corrupt .litertlm header (string).")
            return String(b, s + 4, n, Charsets.UTF_8)
        }

        /** (first element position, count) for a vector referenced at [p]. */
        fun vector(p: Int): Pair<Int, Int> {
            val v = table(p)
            return Pair(v + 4, i32(v))
        }

        /** KeyValuePair -> one entry. Only string values are used by this schema. */
        fun kv(t: Int): Map<String, String> {
            val key = field(t, 4)?.let { string(it) } ?: return emptyMap()
            val unionType = field(t, 6)?.let { u8(it) } ?: 0
            val vp = field(t, 8) ?: return mapOf(key to "")
            // VData union member 9 is StringValue, a table whose field 0 is the string.
            val value = if (unionType == 9) {
                field(table(vp), 4)?.let { string(it) } ?: ""
            } else {
                ""
            }
            return mapOf(key to value)
        }
    }
}
