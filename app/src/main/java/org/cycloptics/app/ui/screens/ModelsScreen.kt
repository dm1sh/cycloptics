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
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import org.cycloptics.app.data.ModelEntry
import org.cycloptics.app.data.ModelSet
import org.cycloptics.app.data.ModelSlot
import java.util.Locale

private const val REPO_OFFICIAL = "PaddlePaddle/PaddleOCR-VL-1.6-GGUF"
private const val REPO_QUANTS = "moonbox-dev/PaddleOCR-VL-1.6-GGUF"
private const val REPO_LAYOUT = "PaddlePaddle/PP-DocLayoutV3_onnx"

@Composable
fun ModelsScreen(
    models: ModelSet,
    onPick: (ModelSlot) -> Unit,
    onClear: (ModelSlot) -> Unit,
    onBack: () -> Unit,
) {
    val clipboard = LocalClipboardManager.current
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
                "Cycloptics does not download anything. Fetch these three files yourself " +
                    "(browser, download manager, or copy them over USB), then grant access below. " +
                    "The grant is remembered across restarts.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            ModelSlotCard(
                slot = ModelSlot.LAYOUT,
                entry = models.layout,
                hint = "Stage 1 · ONNX · about 130 MB",
                source = REPO_LAYOUT,
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onPick = { onPick(ModelSlot.LAYOUT) },
                onClear = { onClear(ModelSlot.LAYOUT) },
            )
            ModelSlotCard(
                slot = ModelSlot.VLM_TEXT,
                entry = models.text,
                hint = "Stage 2 decoder · Q4_K_M ≈ 300 MB (recommended)",
                source = REPO_QUANTS,
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onPick = { onPick(ModelSlot.VLM_TEXT) },
                onClear = { onClear(ModelSlot.VLM_TEXT) },
            )
            ModelSlotCard(
                slot = ModelSlot.VLM_MMPROJ,
                entry = models.mmproj,
                hint = "Stage 2 vision tower · F16 ≈ 880 MB, or Q8_0 for the compact profile",
                source = REPO_OFFICIAL,
                onCopy = { clipboard.setText(AnnotatedString(it)) },
                onPick = { onPick(ModelSlot.VLM_MMPROJ) },
                onClear = { onClear(ModelSlot.VLM_MMPROJ) },
            )

            HorizontalDivider(Modifier.padding(vertical = 8.dp))
            Text("Profiles", style = MaterialTheme.typography.titleMedium)
            ProfileRow("Balanced", "Q4_K_M + mmproj F16", "≈ 1.18 GB · 6 GB RAM")
            ProfileRow("Compact", "Q4_K_M + mmproj Q8_0", "≈ 0.77 GB · 4 GB RAM")
            ProfileRow("Quality", "Q6_K + mmproj F16", "≈ 1.27 GB · 8 GB RAM")
            Text(
                "Keep the vision tower at F16 when you can: it reads raw pixels, and it is " +
                    "the part that small text, formulas and CJK depend on. The decoder tolerates " +
                    "4-bit far better than the encoder does.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(24.dp))
        }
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
    source: String,
    onCopy: (String) -> Unit,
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
            Row(verticalAlignment = Alignment.CenterVertically) {
                AssistChip(
                    onClick = { onCopy(source) },
                    label = {
                        Text(source, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.labelSmall)
                    },
                    trailingIcon = {
                        Icon(Icons.Filled.ContentCopy, contentDescription = "Copy repository id", modifier = Modifier.height(16.dp))
                    },
                )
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
