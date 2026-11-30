@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package org.cycloptics.app.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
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
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import org.cycloptics.app.BuildConfig

@Composable
fun AboutScreen(onBack: () -> Unit) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("About") },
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
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("Cycloptics ${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.headlineSmall)
            Text(
                "On-device document OCR built on the PaddleOCR-VL 1.6 pipeline: " +
                    "PP-DocLayoutV3 finds the regions and their reading order, then a 0.9B " +
                    "vision-language model reads each one into Markdown, tables and LaTeX.",
                style = MaterialTheme.typography.bodyMedium,
            )

            HorizontalDivider()
            Text("Runtime", style = MaterialTheme.typography.titleMedium)
            Bullet("Layout: PP-DocLayoutV3, ONNX, ONNX Runtime ${"1.32.0"} (CPU)")
            Bullet("Recognition: PaddleOCR-VL-1.6-0.9B, GGUF, llama.cpp ${BuildConfig.LLAMA_CPP_PIN}")
            Bullet("DjVu: DjVuLibre ${BuildConfig.DJVULIBRE_PIN}, built from source")
            Bullet("Markdown: Markwon + JLaTeXMath")

            HorizontalDivider()
            Text("Privacy", style = MaterialTheme.typography.titleMedium)
            Text(
                "The app declares no INTERNET permission, no camera permission and no storage " +
                    "permission. Images come from the system photo picker, photographs from your " +
                    "camera app, and models from files you grant through the Storage Access " +
                    "Framework. Nothing is uploaded, and there is no analytics or telemetry. " +
                    "The only writes are the working copies of the models the engines need, " +
                    "kept in the app's own cache and clearable in Settings.",
                style = MaterialTheme.typography.bodyMedium,
            )

            HorizontalDivider()
            Text("Licence", style = MaterialTheme.typography.titleMedium)
            Text(
                "Cycloptics is free software under GPL-3.0-or-later. llama.cpp and ONNX Runtime " +
                    "are MIT, DjVuLibre is GPL-2.0-or-later, Markwon is Apache-2.0. The model " +
                    "weights you supply are Apache-2.0 and are not distributed with this app.",
                style = MaterialTheme.typography.bodyMedium,
            )
            Text(
                "source: github.com/dm1sh/cycloptics",
                style = MaterialTheme.typography.labelMedium,
                fontFamily = FontFamily.Monospace,
            )
            Spacer(Modifier.height(28.dp))
        }
    }
}

@Composable
private fun Bullet(text: String) {
    Text("•  $text", style = MaterialTheme.typography.bodySmall)
}
