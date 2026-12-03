@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package org.cycloptics.app.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import org.cycloptics.app.data.ModelEntry
import org.cycloptics.app.data.ModelSet
import org.cycloptics.app.data.ModelSlot
import java.util.Locale

/**
 * Exactly where each file lives, so nobody has to go hunting. These are the
 * files the pipeline is tested against; the sizes are from the repos.
 */
private data class ModelSource(
    val repo: String,
    val file: String,
    val approx: String,
    /** Set for files this repository publishes itself, on GitHub Releases. */
    val releaseTag: String? = null,
) {
    val pageUrl: String
        get() = if (releaseTag != null) {
            "https://github.com/dm1sh/cycloptics/releases/tag/$releaseTag"
        } else {
            "https://huggingface.co/$repo/blob/main/$file"
        }
    val directUrl: String
        get() = if (releaseTag != null) {
            "https://github.com/dm1sh/cycloptics/releases/download/$releaseTag/$file"
        } else {
            "https://huggingface.co/$repo/resolve/main/$file?download=true"
        }
}

// V4 is the layout stage of PaddleOCR-VL-1.8: same 25 classes, but a quad head
// and a decoded reading order instead of V3's order column. The analyzer accepts
// either file and detects the generation from the output shapes.
private val SOURCE_LAYOUT_V4 = ModelSource(
    "PaddlePaddle/PP-DocLayoutV4_onnx", "inference.onnx", "137 MB",
)
private val SOURCE_LAYOUT_V3 = ModelSource(
    "PaddlePaddle/PP-DocLayoutV3_onnx", "inference.onnx", "130 MB",
)
private val SOURCE_TEXT = ModelSource(
    "prithivMLmods/PaddleOCR-VL-1.8-GGUF", "PaddleOCR-VL-1.8.Q4_K_M.gguf", "300 MB",
)
private val SOURCE_MMPROJ = ModelSource(
    "PaddlePaddle/PaddleOCR-VL-1.8-GGUF", "PaddleOCR-VL-1.8-GGUF-mmproj.gguf", "882 MB",
)

// Converted by .github/workflows/convert-model.yml in this repository and
// published on its own release, so the tag is "model-" rather than "v" and does
// not trigger an APK build.
private val SOURCE_LM_18_FP16 = ModelSource(
    "dm1sh/cycloptics", "PaddleOCR-VL-1.8.litertlm", "1.39 GB",
    releaseTag = "model-paddleocr-vl-1.8",
)
private val SOURCE_LM_18_INT8 = ModelSource(
    "dm1sh/cycloptics", "PaddleOCR-VL-1.8_decoder_int8.litertlm", "1.04 GB",
    releaseTag = "model-paddleocr-vl-1.8",
)

// The upstream 1.6 bundles still work and are a useful fallback while a 1.8
// conversion has not been run yet.
private val SOURCE_LM_16_FP16 = ModelSource(
    "litert-community/PaddleOCR-VL-1.6", "PaddleOCR-VL-1.6.litertlm", "1.39 GB",
)
private val SOURCE_LM_16_INT8 = ModelSource(
    "litert-community/PaddleOCR-VL-1.6", "PaddleOCR-VL-1.6_decoder_int8.litertlm", "1.04 GB",
)

private data class NamedSource(val label: String, val source: ModelSource)

@Composable
fun ModelsScreen(
    models: ModelSet,
    onPick: (ModelSlot) -> Unit,
    onClear: (ModelSlot) -> Unit,
    onBack: () -> Unit,
) {
    val clipboard = LocalClipboardManager.current
    val context = LocalContext.current
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Models") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                },
            )
        },
    ) { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                "Cycloptics has no network access, so it cannot fetch these for you. " +
                    "Open each page below in your browser, download the file, then grant " +
                    "access here. The grant is remembered across restarts.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            // ---------------- Layout model ----------------
            Text("Layout model", style = MaterialTheme.typography.titleMedium)
            Text(
                "Always required. Finds the rectangles on the page and their reading order.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            ModelSlotCard(
                slot = ModelSlot.LAYOUT,
                entry = models.layout,
                hint = "Layout detection · ONNX",
                sources = listOf(
                    NamedSource("V4 · recommended", SOURCE_LAYOUT_V4),
                    NamedSource("V3 · also supported", SOURCE_LAYOUT_V3),
                ),
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onOpen = { url -> openUrl(context, url) },
                onPick = { onPick(ModelSlot.LAYOUT) },
                onClear = { onClear(ModelSlot.LAYOUT) },
            )

            HorizontalDivider(Modifier.padding(vertical = 8.dp))

            // ---------------- Recognizer model ----------------
            Text("Recognizer model", style = MaterialTheme.typography.titleMedium)
            Text(
                "Reads the text inside each rectangle. Two interchangeable engines — set up " +
                    "one of them, not both. If both are present, the LiteRT-LM bundle is used.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            EngineHeading(
                title = "LiteRT-LM",
                active = models.usesLiteRtLm,
                subtitle = "One .litertlm bundle holds the decoder, vision tower and tokenizer. " +
                    "Recommended: it is the engine that completes a page reliably. The 1.8 " +
                    "bundles are converted by this project's own workflow and published on " +
                    "its releases; the 1.6 pair is the upstream build.",
            )
            ModelSlotCard(
                slot = ModelSlot.LITERTLM,
                entry = models.litertlm,
                hint = "Either bundle · CPU or GPU is decided by the file itself",
                sources = listOf(
                    NamedSource("1.8 fp16 · GPU · recommended", SOURCE_LM_18_FP16),
                    NamedSource("1.8 int8 · CPU · experimental", SOURCE_LM_18_INT8),
                    NamedSource("1.6 fp16 · GPU · upstream", SOURCE_LM_16_FP16),
                    NamedSource("1.6 int8 · CPU · upstream", SOURCE_LM_16_INT8),
                ),
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onOpen = { url -> openUrl(context, url) },
                onPick = { onPick(ModelSlot.LITERTLM) },
                onClear = { onClear(ModelSlot.LITERTLM) },
            )
            OrDivider()

            EngineHeading(
                title = "llama.cpp",
                active = !models.usesLiteRtLm && (models.text != null || models.mmproj != null),
                subtitle = "The GGUF pair: a decoder plus a separate vision tower. Both files " +
                    "are required.",
            )
            ModelSlotCard(
                slot = ModelSlot.VLM_TEXT,
                entry = models.text,
                hint = "Recognizer decoder · Q4_K_M (recommended)",
                sources = listOf(NamedSource("Q4_K_M", SOURCE_TEXT)),
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onOpen = { url -> openUrl(context, url) },
                onPick = { onPick(ModelSlot.VLM_TEXT) },
                onClear = { onClear(ModelSlot.VLM_TEXT) },
            )
            ModelSlotCard(
                slot = ModelSlot.VLM_MMPROJ,
                entry = models.mmproj,
                hint = "Recognizer vision tower · F16",
                sources = listOf(NamedSource("F16", SOURCE_MMPROJ)),
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onOpen = { url -> openUrl(context, url) },
                onPick = { onPick(ModelSlot.VLM_MMPROJ) },
                onClear = { onClear(ModelSlot.VLM_MMPROJ) },
            )
            Text("Choosing a llama.cpp decoder", style = MaterialTheme.typography.titleSmall)
            ProfileRow("Balanced", "Q4_K_M + mmproj F16", "≈ 1.31 GB total · 6 GB RAM")
            ProfileRow("Better", "Q5_K_M + mmproj F16", "≈ 1.35 GB total · 6 GB RAM")
            ProfileRow("Best", "Q6_K or Q8_0 + mmproj F16", "≈ 1.40–1.51 GB total · 8 GB RAM")
            Text(
                "Totals include the 137 MB layout model. The vision tower is only published " +
                    "at F16, so it cannot be shrunk — and it should not be: it reads raw pixels, " +
                    "and it is what small text, formulas and CJK depend on. The decoder tolerates " +
                    "4-bit far better than the vision tower does, so save space there.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            HorizontalDivider(Modifier.padding(vertical = 8.dp))
            Text(
                "Both engines read models from a file path, which a SAF grant does not " +
                    "provide. On first use Cycloptics therefore makes a working copy of each " +
                    "file in its own cache, prepared once and reused after that. Your originals " +
                    "are never modified, and you can reclaim the space in " +
                    "Settings › Clear prepared copies.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun EngineHeading(title: String, active: Boolean, subtitle: String) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                title,
                style = MaterialTheme.typography.titleMedium,
                modifier = Modifier.weight(1f),
            )
            if (active) {
                Surface(
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    shape = MaterialTheme.shapes.small,
                ) {
                    Text(
                        "In use",
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                    )
                }
            }
        }
        Text(
            subtitle,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun OrDivider() {
    Row(
        Modifier.fillMaxWidth().padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        HorizontalDivider(Modifier.weight(1f))
        Text(
            "  or  ",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        HorizontalDivider(Modifier.weight(1f))
    }
}

@Composable
private fun ProfileRow(name: String, combo: String, cost: String) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(14.dp)) {
            Text(name, style = MaterialTheme.typography.titleSmall)
            Text(combo, style = MaterialTheme.typography.bodySmall)
            Text(
                cost,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun ModelSlotCard(
    slot: ModelSlot,
    entry: ModelEntry?,
    hint: String,
    sources: List<NamedSource>,
    onCopy: (String) -> Unit,
    onOpen: (String) -> Unit,
    onPick: () -> Unit,
    onClear: () -> Unit,
) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(slot.title, style = MaterialTheme.typography.titleMedium)
            Text(
                hint,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            sources.forEach { named ->
                Column {
                    Text(
                        named.label,
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    Text(
                        named.source.repo,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Text(
                        named.source.file,
                        fontFamily = FontFamily.Monospace,
                        style = MaterialTheme.typography.labelMedium,
                    )
                    Text(
                        "about ${named.source.approx}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    TextButton(onClick = { onOpen(named.source.pageUrl) }) { Text("Download page") }
                    TextButton(onClick = { onCopy(named.source.directUrl) }) {
                        Icon(
                            Icons.Filled.ContentCopy,
                            contentDescription = null,
                            modifier = Modifier.height(16.dp),
                        )
                        Text("  Copy link")
                    }
                }
            }
            if (entry != null) {
                Text(entry.displayName, style = MaterialTheme.typography.bodyMedium)
                Text(
                    buildString {
                        if (entry.sizeBytes > 0) append(formatSize(entry.sizeBytes))
                        if (entry.detail.isNotBlank()) {
                            if (isNotEmpty()) append(" · ")
                            append(entry.detail)
                        }
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = onPick, modifier = Modifier.weight(1f)) {
                    Icon(Icons.Filled.FolderOpen, contentDescription = null)
                    Spacer(Modifier.height(0.dp))
                    Text(if (entry == null) "  Choose file" else "  Replace")
                }
                if (entry != null) {
                    OutlinedButton(onClick = onClear) {
                        Icon(Icons.Filled.Delete, contentDescription = "Remove")
                    }
                }
            }
        }
    }
}

private fun formatSize(bytes: Long): String = when {
    bytes >= 1L shl 30 -> String.format(Locale.US, "%.2f GB", bytes.toDouble() / (1L shl 30))
    bytes >= 1L shl 20 -> String.format(Locale.US, "%.1f MB", bytes.toDouble() / (1L shl 20))
    bytes >= 1L shl 10 -> String.format(Locale.US, "%.0f kB", bytes.toDouble() / (1L shl 10))
    else -> "$bytes B"
}

/**
 * Hands the URL to the user's browser. This needs no INTERNET permission of our
 * own: the browser is a separate app that already has it.
 */
private fun openUrl(context: android.content.Context, url: String) {
    val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url))
        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    try {
        context.startActivity(intent)
    } catch (_: ActivityNotFoundException) {
        // No browser installed; the Copy link button still works.
    }
}
