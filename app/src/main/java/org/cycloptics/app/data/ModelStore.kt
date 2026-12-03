package org.cycloptics.app.data

import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.provider.OpenableColumns
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.cycloptics.app.engine.DiagLog
import org.cycloptics.app.engine.GgufProbe
import org.cycloptics.app.engine.LiteRtLmHeader
import org.cycloptics.app.engine.LiteRtLmPolicy
import org.json.JSONObject
import java.io.IOException

enum class ModelSlot(val title: String, val fileNameHint: String) {
    LAYOUT("Layout model", "PP-DocLayoutV4 · pp-doclayoutv4.onnx"),
    VLM_TEXT("Recognizer decoder", "PaddleOCR-VL-1.8 · Q4_K_M.gguf"),
    VLM_MMPROJ("Recognizer vision tower", "PaddleOCR-VL-1.8 · mmproj-F16.gguf"),
    LITERTLM("Recognizer bundle (LiteRT-LM)", "PaddleOCR-VL-1.8 · .litertlm"),
}

data class ModelEntry(
    val uri: String,
    val displayName: String,
    val sizeBytes: Long,
    val detail: String,
)

data class ModelSet(
    val layout: ModelEntry? = null,
    val text: ModelEntry? = null,
    val mmproj: ModelEntry? = null,
    val litertlm: ModelEntry? = null,
) {
    /**
     * A single `.litertlm` bundle carries decoder, vision tower and tokenizer, so
     * it replaces the GGUF pair rather than adding to it. When both are present
     * the bundle wins; clearing it falls back to llama.cpp.
     */
    val usesLiteRtLm: Boolean get() = litertlm != null

    val isComplete: Boolean
        get() = layout != null && (usesLiteRtLm || (text != null && mmproj != null))

    /** The slots the active engine actually needs, for grant checks and staging. */
    val requiredSlots: List<ModelSlot>
        get() = if (usesLiteRtLm) {
            listOf(ModelSlot.LAYOUT, ModelSlot.LITERTLM)
        } else {
            listOf(ModelSlot.LAYOUT, ModelSlot.VLM_TEXT, ModelSlot.VLM_MMPROJ)
        }

    fun get(slot: ModelSlot): ModelEntry? = when (slot) {
        ModelSlot.LAYOUT -> layout
        ModelSlot.VLM_TEXT -> text
        ModelSlot.VLM_MMPROJ -> mmproj
        ModelSlot.LITERTLM -> litertlm
    }
}

/**
 * Models are never downloaded by the app. The user obtains the files and grants
 * access through the Storage Access Framework; we keep the persistable URI so
 * the grant survives a restart.
 */
class ModelStore(private val context: Context) {
    private val prefs: SharedPreferences =
        context.getSharedPreferences("cycloptics.models", Context.MODE_PRIVATE)

    private val _models = MutableStateFlow(load())
    val models: StateFlow<ModelSet> = _models.asStateFlow()

    private fun load(): ModelSet = ModelSet(
        layout = readEntry(ModelSlot.LAYOUT),
        text = readEntry(ModelSlot.VLM_TEXT),
        mmproj = readEntry(ModelSlot.VLM_MMPROJ),
        litertlm = readEntry(ModelSlot.LITERTLM),
    )

    private fun readEntry(slot: ModelSlot): ModelEntry? {
        val raw = prefs.getString(slot.name, null) ?: return null
        return runCatching {
            val o = JSONObject(raw)
            ModelEntry(
                o.getString("uri"),
                o.getString("name"),
                o.optLong("size", 0L),
                o.optString("detail", ""),
            )
        }.getOrNull()
    }

    private fun persist(slot: ModelSlot, entry: ModelEntry?) {
        val e = prefs.edit()
        if (entry == null) {
            e.remove(slot.name)
        } else {
            e.putString(slot.name, JSONObject().apply {
                put("uri", entry.uri)
                put("name", entry.displayName)
                put("size", entry.sizeBytes)
                put("detail", entry.detail)
            }.toString())
        }
        e.apply()
    }

    /**
     * Takes a persistable read grant and probes the file. Returns a human
     * readable warning when the pick looks wrong for the slot, or null if fine.
     */
    fun accept(slot: ModelSlot, uri: Uri): String? {
        runCatching {
            context.contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        }
        var name = uri.lastPathSegment ?: "document"
        var size = 0L
        runCatching {
            context.contentResolver.query(uri, null, null, null, null)?.use { c ->
                val ni = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                val si = c.getColumnIndex(OpenableColumns.SIZE)
                if (c.moveToFirst()) {
                    if (ni >= 0) c.getString(ni)?.let { name = it }
                    if (si >= 0 && !c.isNull(si)) size = c.getLong(si)
                }
            }
        }

        var detail = ""
        var warning: String? = null
        if (slot == ModelSlot.LAYOUT) {
            // V3 and V4 are both accepted; the analyzer detects the generation
            // from the output shapes on the first run, because the file name is
            // not a reliable signal once a user has renamed a download.
            detail = "ONNX · PP-DocLayout V3/V4"
            if (!name.endsWith(".onnx", true)) {
                warning = "This file does not end in .onnx. The layout model must be the ONNX export."
            }
        } else if (slot == ModelSlot.LITERTLM) {
            // Identify the bundle from its section table, not its name: the two
            // published files differ only in the decoder section, and users
            // rename downloads. Only the ~1 kB header is read.
            val info = try {
                context.contentResolver.openInputStream(uri)?.use {
                    LiteRtLmHeader.read(it, size)
                }
            } catch (e: LiteRtLmHeader.NotLiteRtLm) {
                warning = e.message
                null
            } catch (e: IOException) {
                warning = "Could not read " + name + ": " + e.message
                null
            }
            if (info == null) {
                if (warning == null) {
                    warning = "This is not a .litertlm bundle. Pick a LiteRT-LM model file."
                }
                detail = "unrecognised"
            } else {
                val backend = LiteRtLmPolicy.backendFor(info.variant)
                detail = buildString {
                    append(if (info.variant == LiteRtLmHeader.Variant.INT8_DECODER) "int8" else "fp16")
                    append(" decoder · ").append(backend.label)
                    append(" · litertlm ").append(info.version)
                }
                DiagLog.i("ModelStore", "litertlm pick: " + info.describe())
                warning = when {
                    !info.hasVision ->
                        "This bundle has no vision encoder, so it cannot read images. " +
                            "Use the PaddleOCR-VL-1.6 bundle."
                    !info.hasTokenizer ->
                        "This bundle has no tokenizer section."
                    info.variant == LiteRtLmHeader.Variant.UNKNOWN ->
                        "Could not tell whether this bundle is int8 or fp16; it will run on CPU."
                    else -> null
                }
            }
        } else {
            val info = context.contentResolver.openInputStream(uri)?.use { GgufProbe.probe(it) }
            if (info == null) {
                warning = "This is not a GGUF file (bad magic). Pick a .gguf model."
                detail = "unrecognised"
            } else {
                detail = buildString {
                    append(info.quantLabel)
                    info.architecture?.let { append(" · ").append(it) }
                    append(" · ").append(info.tensorCount).append(" tensors")
                }
                warning = when {
                    slot == ModelSlot.VLM_TEXT && info.isProjector ->
                        "This looks like a vision tower (mmproj). Put it in the vision tower slot."
                    slot == ModelSlot.VLM_MMPROJ && !info.isProjector ->
                        "This looks like the text decoder, not the vision tower. " +
                            "PaddleOCR-VL needs a separate mmproj file."
                    else -> null
                }
            }
        }

        val entry = ModelEntry(uri.toString(), name, size, detail)
        persist(slot, entry)
        _models.value = when (slot) {
            ModelSlot.LAYOUT -> _models.value.copy(layout = entry)
            ModelSlot.VLM_TEXT -> _models.value.copy(text = entry)
            ModelSlot.VLM_MMPROJ -> _models.value.copy(mmproj = entry)
            ModelSlot.LITERTLM -> _models.value.copy(litertlm = entry)
        }
        return warning
    }

    fun clear(slot: ModelSlot) {
        _models.value.get(slot)?.let { entry ->
            runCatching {
                context.contentResolver.releasePersistableUriPermission(
                    Uri.parse(entry.uri), Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            }
        }
        persist(slot, null)
        _models.value = when (slot) {
            ModelSlot.LAYOUT -> _models.value.copy(layout = null)
            ModelSlot.VLM_TEXT -> _models.value.copy(text = null)
            ModelSlot.VLM_MMPROJ -> _models.value.copy(mmproj = null)
            ModelSlot.LITERTLM -> _models.value.copy(litertlm = null)
        }
    }

    /** True when every grant the active engine needs is still readable. */
    fun verifyGrants(): Boolean = _models.value.requiredSlots.all { slot ->
        val e = _models.value.get(slot) ?: return false
        runCatching {
            context.contentResolver.openFileDescriptor(Uri.parse(e.uri), "r")?.use { it.fd }
        }.getOrNull() != null
    }
}
