package org.cycloptics.app.data

import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.provider.OpenableColumns
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.cycloptics.app.engine.GgufProbe
import org.json.JSONObject

enum class ModelSlot(val title: String, val fileNameHint: String) {
    LAYOUT("Layout model", "PP-DocLayoutV3 · inference.onnx"),
    VLM_TEXT("Recognizer decoder", "PaddleOCR-VL-1.6 · Q4_K_M.gguf"),
    VLM_MMPROJ("Recognizer vision tower", "PaddleOCR-VL-1.6 · mmproj-F16.gguf"),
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
) {
    val isComplete: Boolean get() = layout != null && text != null && mmproj != null
    fun get(slot: ModelSlot): ModelEntry? = when (slot) {
        ModelSlot.LAYOUT -> layout
        ModelSlot.VLM_TEXT -> text
        ModelSlot.VLM_MMPROJ -> mmproj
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
            detail = "ONNX · PP-DocLayoutV3"
            if (!name.endsWith(".onnx", true)) {
                warning = "This file does not end in .onnx. The layout model must be the ONNX export."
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
        }
    }

    /** True when every persisted grant is still readable. */
    fun verifyGrants(): Boolean = ModelSlot.entries.all { slot ->
        val e = _models.value.get(slot) ?: return false
        runCatching {
            context.contentResolver.openFileDescriptor(Uri.parse(e.uri), "r")?.use { it.fd }
        }.getOrNull() != null
    }
}
