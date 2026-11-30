@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package org.cycloptics.app.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.cycloptics.app.UiState
import org.cycloptics.app.ui.MarkdownView

@Composable
fun ResultScreen(
    state: UiState,
    onBack: () -> Unit,
    onSave: () -> Unit,
    onCancel: () -> Unit,
    onEditMode: (Boolean) -> Unit,
    onTextChanged: (String) -> Unit,
) {
    // Long documents take minutes; do not let the screen sleep mid-run.
    val view = LocalView.current
    DisposableEffect(state.running) {
        view.keepScreenOn = state.running
        onDispose { view.keepScreenOn = false }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text(state.sourceName.ifBlank { "Result" }, maxLines = 1)
                        if (state.stats.isNotBlank()) {
                            Text(
                                state.stats,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                },
                actions = {
                    IconButton(onClick = { onEditMode(!state.editMode) }) {
                        Icon(
                            if (state.editMode) Icons.Filled.Visibility else Icons.Filled.Edit,
                            contentDescription = if (state.editMode) "Show rendered" else "Edit markdown",
                        )
                    }
                    IconButton(onClick = onSave, enabled = state.markdown.isNotBlank()) {
                        Icon(Icons.Filled.Save, contentDescription = "Save as Markdown")
                    }
                },
            )
        },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            if (state.running) {
                ProgressPanel(state, onCancel)
            }

            PrimaryTabRow(selectedTabIndex = if (state.editMode) 1 else 0) {
                Tab(
                    selected = !state.editMode,
                    onClick = { onEditMode(false) },
                    text = { Text("Rendered") },
                )
                Tab(
                    selected = state.editMode,
                    onClick = { onEditMode(true) },
                    text = { Text(if (state.dirty) "Markdown *" else "Markdown") },
                )
            }

            if (state.editMode) {
                OutlinedTextField(
                    value = state.markdown,
                    onValueChange = onTextChanged,
                    modifier = Modifier.fillMaxSize().padding(12.dp),
                    textStyle = TextStyle(
                        fontFamily = FontFamily.Monospace,
                        fontSize = 13.sp,
                        lineHeight = 19.sp,
                        color = MaterialTheme.colorScheme.onSurface,
                    ),
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.None),
                    placeholder = { Text("Recognised markdown appears here. You can edit it freely.") },
                )
            } else {
                Column(
                    Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                ) {
                    if (state.markdown.isBlank() && !state.running) {
                        Text(
                            "Nothing recognised yet.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    } else {
                        MarkdownView(state.markdown, state.images, Modifier.fillMaxWidth())
                    }
                    Spacer(Modifier.height(48.dp))
                }
            }
        }
    }
}

@Composable
private fun ProgressPanel(state: UiState, onCancel: () -> Unit) {
    Card(
        Modifier.fillMaxWidth().padding(12.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
    ) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.fillMaxWidth()) {
                Text(
                    state.status.ifBlank { "Working…" },
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.weight(1f),
                )
                TextButton(onClick = onCancel) {
                    Icon(Icons.Filled.Close, contentDescription = null)
                    Text(" Cancel")
                }
            }
            if (state.pageCount > 0) {
                Text(
                    "Page ${minOf(state.pageDone + 1, state.pageCount)} of ${state.pageCount}",
                    style = MaterialTheme.typography.labelMedium,
                )
                LinearProgressIndicator(
                    progress = { state.pageDone.toFloat() / state.pageCount },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            if (state.regionCount > 0) {
                Text(
                    "Region ${minOf(state.regionDone + 1, state.regionCount)} of ${state.regionCount}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                LinearProgressIndicator(
                    progress = { state.regionDone.toFloat() / state.regionCount },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}
