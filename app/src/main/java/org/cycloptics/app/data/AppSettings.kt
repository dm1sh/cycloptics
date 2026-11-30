package org.cycloptics.app.data

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.cycloptics.app.engine.LiteRtLmPolicy

data class AppSettings(
    val threads: Int = defaultThreads(),
    val contextSize: Int = 8192,
    val batchSize: Int = 512,
    val maxNewTokens: Int = 1536,
    // The model's own maximum. Region crops are small, so this is rarely hit;
    // the whole-page fallback is bounded separately by FALLBACK_MAX_PIXELS.
    val imageMaxTokens: Int = 1280,
    val layoutThreshold: Float = 0.5f,
    // Encoder A/B switches. Both default to the fast path; turning one off is a
    // diagnostic for a device where the vision encode is pathologically slow.
    val visionFlashAttn: Boolean = true,
    val visionCheckpoints: Boolean = true,
    val useNnapi: Boolean = false,
    val dropPageFurniture: Boolean = true,
    val embedFigures: Boolean = true,
    val maxPageEdge: Int = 2200,
    val dynamicColor: Boolean = true,
    val keepModelLoaded: Boolean = true,
    // AUTO follows the bundle: int8 -> CPU, fp16 -> GPU. See LiteRtLmPolicy.
    val liteRtBackend: LiteRtLmPolicy.Preference = LiteRtLmPolicy.Preference.AUTO,
) {
    companion object {
        /**
         * Counting every core is a mistake on big.LITTLE: the little cores drag
         * the whole batch. Half the visible cores, clamped, is a good default.
         */
        fun defaultThreads(): Int {
            val n = Runtime.getRuntime().availableProcessors()
            return (n / 2).coerceIn(2, 6)
        }
    }
}

class SettingsRepository(context: Context) {
    private val prefs: SharedPreferences =
        context.getSharedPreferences("cycloptics.settings", Context.MODE_PRIVATE)

    private val _settings = MutableStateFlow(load())
    val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    private fun load(): AppSettings {
        val d = AppSettings()
        return AppSettings(
            threads = prefs.getInt("threads", d.threads),
            contextSize = prefs.getInt("contextSize", d.contextSize),
            batchSize = prefs.getInt("batchSize", d.batchSize),
            maxNewTokens = prefs.getInt("maxNewTokens", d.maxNewTokens),
            imageMaxTokens = prefs.getInt("imageMaxTokens", d.imageMaxTokens),
            layoutThreshold = prefs.getFloat("layoutThreshold", d.layoutThreshold),
            visionFlashAttn = prefs.getBoolean("visionFlashAttn", d.visionFlashAttn),
            visionCheckpoints = prefs.getBoolean("visionCheckpoints", d.visionCheckpoints),
            useNnapi = prefs.getBoolean("useNnapi", d.useNnapi),
            dropPageFurniture = prefs.getBoolean("dropPageFurniture", d.dropPageFurniture),
            embedFigures = prefs.getBoolean("embedFigures", d.embedFigures),
            maxPageEdge = prefs.getInt("maxPageEdge", d.maxPageEdge),
            dynamicColor = prefs.getBoolean("dynamicColor", d.dynamicColor),
            keepModelLoaded = prefs.getBoolean("keepModelLoaded", d.keepModelLoaded),
            liteRtBackend = runCatching {
                LiteRtLmPolicy.Preference.valueOf(prefs.getString("liteRtBackend", null) ?: "")
            }.getOrDefault(d.liteRtBackend),
        )
    }

    fun update(block: (AppSettings) -> AppSettings) {
        val next = block(_settings.value)
        _settings.value = next
        prefs.edit()
            .putInt("threads", next.threads)
            .putInt("contextSize", next.contextSize)
            .putInt("batchSize", next.batchSize)
            .putInt("maxNewTokens", next.maxNewTokens)
            .putInt("imageMaxTokens", next.imageMaxTokens)
            .putFloat("layoutThreshold", next.layoutThreshold)
            .putBoolean("visionFlashAttn", next.visionFlashAttn)
            .putBoolean("visionCheckpoints", next.visionCheckpoints)
            .putBoolean("useNnapi", next.useNnapi)
            .putBoolean("dropPageFurniture", next.dropPageFurniture)
            .putBoolean("embedFigures", next.embedFigures)
            .putInt("maxPageEdge", next.maxPageEdge)
            .putBoolean("dynamicColor", next.dynamicColor)
            .putBoolean("keepModelLoaded", next.keepModelLoaded)
            .putString("liteRtBackend", next.liteRtBackend.name)
            .apply()
    }
}
