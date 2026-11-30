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
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.material3.FilterChip
import org.cycloptics.app.data.AppSettings
import org.cycloptics.app.engine.LiteRtLmPolicy
import kotlin.math.roundToInt

@Composable
fun SettingsScreen(
    settings: AppSettings,
    engineLoaded: Boolean,
    onChange: ((AppSettings) -> AppSettings) -> Unit,
    onUnload: () -> Unit,
    cachedBytes: Long,
    onClearCached: () -> Unit,
    onSaveLog: () -> Unit,
    onSelfTest: () -> Unit,
    onBack: () -> Unit,
) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Settings") },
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
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            SectionTitle("Inference")
            SliderRow(
                label = "CPU threads",
                value = settings.threads.toFloat(),
                range = 1f..8f,
                steps = 6,
                display = settings.threads.toString(),
                help = "Half your cores is usually fastest: little cores hold the batch back.",
            ) { v -> onChange { it.copy(threads = v.roundToInt()) } }

            SliderRow(
                label = "Context window",
                value = settings.contextSize.toFloat(),
                range = 2048f..16384f,
                steps = 6,
                display = "${settings.contextSize} tokens",
                help = "Larger costs RAM. 8192 is plenty for a single region.",
            ) { v -> onChange { it.copy(contextSize = (v.roundToInt() / 512) * 512) } }

            SliderRow(
                label = "Max new tokens per region",
                value = settings.maxNewTokens.toFloat(),
                range = 256f..4096f,
                steps = 6,
                display = settings.maxNewTokens.toString(),
                help = "A dense table can need more; a paragraph rarely needs 300.",
            ) { v -> onChange { it.copy(maxNewTokens = (v.roundToInt() / 128) * 128) } }

            SliderRow(
                label = "Vision token budget",
                value = settings.imageMaxTokens.toFloat(),
                range = 256f..4096f,
                steps = 6,
                display = settings.imageMaxTokens.toString(),
                help = "Caps the encoder cost per crop. Lower is faster and slightly less accurate.",
            ) { v -> onChange { it.copy(imageMaxTokens = (v.roundToInt() / 128) * 128) } }

            SwitchRow(
                label = "Try NNAPI for layout",
                help = "May accelerate PP-DocLayoutV3 on some devices; falls back to CPU.",
                checked = settings.useNnapi,
            ) { v -> onChange { it.copy(useNnapi = v) } }

            SwitchRow(
                label = "Keep models in memory",
                help = "Faster for the next document, but holds roughly a gigabyte of RAM.",
                checked = settings.keepModelLoaded,
            ) { v -> onChange { it.copy(keepModelLoaded = v) } }

            Text(
                "Diagnostics",
                style = MaterialTheme.typography.titleSmall,
            )
            Text(
                "Cycloptics keeps its own log file, because Android discards log output " +
                    "when it arrives in a burst — which is exactly what happens during " +
                    "recognition. If a page comes back empty, save this and share it.",
                style = MaterialTheme.typography.bodySmall,
            )
            OutlinedButton(onClick = onSaveLog, modifier = Modifier.fillMaxWidth()) {
                Text("Save diagnostic log")
            }
            Text(
                "The throughput self-test multiplies the same matrix shape the vision " +
                    "encoder uses, with no model loaded, and reports GFLOP/s for fp16 and " +
                    "fp32 at one and several threads. It takes about twenty seconds and " +
                    "tells us whether the device or the pipeline is the problem.",
                style = MaterialTheme.typography.bodySmall,
            )
            OutlinedButton(onClick = onSelfTest, modifier = Modifier.fillMaxWidth()) {
                Text("Run throughput self-test")
            }

            HorizontalDivider(Modifier.padding(vertical = 8.dp))
            Text(
                "LiteRT-LM recognizer",
                style = MaterialTheme.typography.titleSmall,
            )
            Text(
                "Only used when a .litertlm bundle is selected in Models. Auto reads the " +
                    "bundle's header: the int8 build runs on CPU, the fp16 build on GPU. " +
                    "Force CPU if the GPU delegate fails to load on this device.",
                style = MaterialTheme.typography.bodySmall,
            )
            ChoiceRow(
                label = "Backend",
                options = LiteRtLmPolicy.Preference.entries.map { it.name.lowercase().replaceFirstChar(Char::uppercase) },
                selectedIndex = settings.liteRtBackend.ordinal,
            ) { i -> onChange { it.copy(liteRtBackend = LiteRtLmPolicy.Preference.entries[i]) } }

            HorizontalDivider(Modifier.padding(vertical = 8.dp))
            Text(
                "Vision encoder diagnostics",
                style = MaterialTheme.typography.titleSmall,
            )
            Text(
                "If recognition stalls on a crop, turn one of these off and run the same " +
                    "image again. Both change how the encoder runs, not what it reads. " +
                    "The log names the slow step either way.",
                style = MaterialTheme.typography.bodySmall,
            )

            SwitchRow(
                label = "Flash attention",
                help = "Keeps the encoder from building a huge score matrix. Leave on unless testing.",
                checked = settings.visionFlashAttn,
            ) { v -> onChange { it.copy(visionFlashAttn = v) } }

            SwitchRow(
                label = "Interruptible encoder",
                help = "Lets Cancel and the time limit stop a crop mid-encode. Off runs the graph in one pass.",
                checked = settings.visionCheckpoints,
            ) { v -> onChange { it.copy(visionCheckpoints = v) } }

            if (engineLoaded) {
                TextButton(onClick = onUnload) { Text("Unload models now") }
            }

            HorizontalDivider(Modifier.padding(vertical = 10.dp))
            SectionTitle("Document")

            SliderRow(
                label = "Layout score threshold",
                value = settings.layoutThreshold,
                range = 0.2f..0.9f,
                steps = 6,
                display = String.format(java.util.Locale.US, "%.2f", settings.layoutThreshold),
                help = "Lower keeps more regions (including false ones); higher drops faint blocks.",
            ) { v -> onChange { it.copy(layoutThreshold = (v * 100).roundToInt() / 100f) } }

            SliderRow(
                label = "Page raster size",
                value = settings.maxPageEdge.toFloat(),
                range = 1200f..3600f,
                steps = 5,
                display = "${settings.maxPageEdge} px",
                help = "Longest edge used when rasterising PDF/DjVu pages.",
            ) { v -> onChange { it.copy(maxPageEdge = (v.roundToInt() / 100) * 100) } }

            SwitchRow(
                label = "Drop headers, footers and page numbers",
                help = "Removes running furniture from the output.",
                checked = settings.dropPageFurniture,
            ) { v -> onChange { it.copy(dropPageFurniture = v) } }

            SwitchRow(
                label = "Embed figures as base64 on save",
                help = "Produces a single self-contained .md file. Turn off to keep short image references.",
                checked = settings.embedFigures,
            ) { v -> onChange { it.copy(embedFigures = v) } }

            HorizontalDivider(Modifier.padding(vertical = 10.dp))
            SectionTitle("Appearance")
            SwitchRow(
                label = "Dynamic colour",
                help = "Follow your wallpaper palette on Android 12 and newer.",
                checked = settings.dynamicColor,
            ) { v -> onChange { it.copy(dynamicColor = v) } }

            HorizontalDivider(Modifier.padding(vertical = 10.dp))
            SectionTitle("Storage")
            Text(
                "Cycloptics keeps a working copy of each model in its cache because the " +
                    "engines need a real file path. Clearing it frees space; the copies are " +
                    "prepared again the next time you run OCR. Your original files are untouched.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                if (cachedBytes > 0) "Prepared copies: ${cachedBytes / (1024 * 1024)} MB"
                else "No prepared copies.",
                style = MaterialTheme.typography.labelMedium,
            )
            OutlinedButton(onClick = onClearCached, enabled = cachedBytes > 0) {
                Text("Clear prepared copies")
            }

            Spacer(Modifier.height(28.dp))
        }
    }
}

@Composable
private fun SectionTitle(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(top = 10.dp, bottom = 2.dp),
    )
}

@Composable
private fun SliderRow(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    steps: Int,
    display: String,
    help: String,
    onChange: (Float) -> Unit,
) {
    Column(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(label, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
            Text(
                display,
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.primary,
            )
        }
        Slider(
            value = value.coerceIn(range.start, range.endInclusive),
            onValueChange = onChange,
            valueRange = range,
            steps = steps,
        )
        Text(
            help,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun SwitchRow(
    label: String,
    help: String,
    checked: Boolean,
    onChange: (Boolean) -> Unit,
) {
    Row(
        Modifier.fillMaxWidth().padding(vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(label, style = MaterialTheme.typography.bodyLarge)
            Text(
                help,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

/** A small mutually-exclusive choice, used where a switch would be ambiguous. */
@Composable
private fun ChoiceRow(
    label: String,
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
) {
    Column(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
        Text(label, style = MaterialTheme.typography.bodyLarge)
        Row(
            Modifier.fillMaxWidth().padding(top = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            options.forEachIndexed { i, option ->
                FilterChip(
                    selected = i == selectedIndex,
                    onClick = { onSelect(i) },
                    label = { Text(option) },
                )
            }
        }
    }
}
