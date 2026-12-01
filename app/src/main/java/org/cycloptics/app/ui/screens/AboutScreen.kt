@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package org.cycloptics.app.ui.screens

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import org.cycloptics.app.BuildConfig

/**
 * About.
 *
 * Every version here comes from BuildConfig, which is generated from the version
 * catalog, so this screen cannot drift away from what was actually linked in.
 * Licence names are links to the licence text; opening one hands off to the
 * browser, which needs no permission of ours.
 */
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
            Bullet("Layout: PP-DocLayoutV3 (ONNX) on ONNX Runtime ${BuildConfig.ONNX_VERSION}, CPU, NNAPI optional")
            Bullet(
                "Recognition, preferred: PaddleOCR-VL-1.6 (.litertlm) on LiteRT-LM " +
                    "${BuildConfig.LITERTLM_VERSION} — fp16 bundle on GPU, int8 on CPU",
            )
            Bullet(
                "Recognition, alternative: PaddleOCR-VL-1.6 (GGUF) on llama.cpp " +
                    "${BuildConfig.LLAMA_CPP_PIN}, built from source",
            )
            Bullet("PDF: Android's own PdfRenderer")
            Bullet("DjVu: DjVuLibre ${BuildConfig.DJVULIBRE_PIN}, built from source")
            Bullet(
                "Markdown: Markwon ${BuildConfig.MARKWON_VERSION} with JLaTeXMath — tables, " +
                    "task lists, strike-through, block and inline LaTeX",
            )
            Bullet(
                "Kotlin ${BuildConfig.KOTLIN_VERSION}, Compose BOM ${BuildConfig.COMPOSE_BOM}, " +
                    "Android 8.0+ (API 26), arm64-v8a only",
            )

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
            Text("Licences", style = MaterialTheme.typography.titleMedium)
            Text(
                "Tap a licence to read it. Cycloptics is GPL-3.0-or-later because DjVuLibre is " +
                    "GPL-2.0-or-later; the rest are permissive or carry a linking exception.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            LicenceRow("Cycloptics", "GPL-3.0-or-later", "$REPO/blob/main/LICENSE")
            LicenceRow("llama.cpp", "MIT", "https://github.com/ggml-org/llama.cpp/blob/master/LICENSE")
            LicenceRow(
                "ONNX Runtime", "MIT",
                "https://opensource.org/licenses/MIT",
            )
            LicenceRow("LiteRT-LM", "Apache-2.0", "https://github.com/google-ai-edge/LiteRT-LM/blob/main/LICENSE")
            LicenceRow("DjVuLibre", "GPL-2.0-or-later", "https://djvu.sourceforge.net/")
            LicenceRow("Markwon", "Apache-2.0", "https://github.com/noties/Markwon/blob/master/LICENSE")
            LicenceRow(
                "JLaTeXMath-Android", "GPL-2.0-or-later with linking exception",
                "https://github.com/noties/jlatexmath-android/blob/master/LICENSE",
            )
            LicenceRow("Gson (via LiteRT-LM)", "Apache-2.0", "https://github.com/google/gson/blob/main/LICENSE")
            LicenceRow(
                "Kotlin, coroutines, AndroidX / Compose", "Apache-2.0",
                "https://github.com/JetBrains/kotlin/blob/master/license/LICENSE.txt",
            )
            LicenceRow(
                "PaddleOCR-VL and PP-DocLayoutV3 weights", "Apache-2.0",
                "https://huggingface.co/PaddlePaddle/PaddleOCR-VL",
            )
            Text(
                "The model weights are supplied by you and are not distributed with this app.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            HorizontalDivider()
            Link("Source: github.com/dm1sh/cycloptics", REPO)
            Spacer(Modifier.height(28.dp))
        }
    }
}

private const val REPO = "https://github.com/dm1sh/cycloptics"

@Composable
private fun Bullet(text: String) {
    Text("•  $text", style = MaterialTheme.typography.bodySmall)
}

@Composable
private fun LicenceRow(component: String, licence: String, url: String) {
    val uri = LocalUriHandler.current
    Column(
        Modifier
            .fillMaxWidth()
            .clickable { uri.openUri(url) }
            .padding(vertical = 3.dp),
    ) {
        Text(component, style = MaterialTheme.typography.bodyMedium)
        Text(
            licence,
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.primary,
            textDecoration = TextDecoration.Underline,
        )
    }
}

@Composable
private fun Link(label: String, url: String) {
    val uri = LocalUriHandler.current
    Text(
        label,
        style = MaterialTheme.typography.labelMedium,
        fontFamily = FontFamily.Monospace,
        color = MaterialTheme.colorScheme.primary,
        textDecoration = TextDecoration.Underline,
        modifier = Modifier.clickable { uri.openUri(url) }.padding(vertical = 4.dp),
    )
}
