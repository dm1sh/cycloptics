@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package org.cycloptics.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Save
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.cycloptics.app.ResultTab
import org.cycloptics.app.SelectionMode
import org.cycloptics.app.UiState
import org.cycloptics.app.ui.MarkdownView

@Composable
fun ResultScreen(
    state: UiState,
    threshold: Float,
    onBack: () -> Unit,
    onSave: () -> Unit,
    onCancel: () -> Unit,
    onTab: (ResultTab) -> Unit,
    onTextChanged: (String) -> Unit,
    onToggleRegion: (Int) -> Unit,
    onBulkSelect: (Int, SelectionMode) -> Unit,
    onMoveRegion: (Int, Int, Int) -> Unit,
    onMovePage: (Int, Int) -> Unit,
    onRemovePage: (Int) -> Unit,
    onRemoveRegion: (Int, Int) -> Unit,
    onSetRegionType: (Int, Int, String) -> Unit,
    onSelectLayoutPage: (Int) -> Unit,
    onConfirmExit: () -> Unit,
    onDismissExit: () -> Unit,
    onConfirmEdit: () -> Unit,
    onDismissEdit: () -> Unit,
    onClearManual: () -> Unit,
) {
    // Long documents take minutes; do not let the screen sleep mid-run.
    val view = LocalView.current
    DisposableEffect(state.running) {
        view.keepScreenOn = state.running
        onDispose { view.keepScreenOn = false }
    }

    // Hoisted above the tab branches so switching tabs does not lose the place.
    // A scroll state created inside a branch dies when that branch leaves
    // composition, which is what made every tab switch jump back to the top.
    val layoutScroll = rememberScrollState()
    val renderedScroll = rememberScrollState()
    val markdownScroll = rememberScrollState()
    var editor by rememberSaveable(stateSaver = TextFieldValue.Saver) {
        mutableStateOf(TextFieldValue(state.markdown))
    }
    // Recognition keeps appending. Follow the text but keep the caret where the
    // user put it, clamped so a shrink cannot leave it out of range.
    LaunchedEffect(state.markdown) {
        if (editor.text != state.markdown) {
            val n = state.markdown.length
            editor = TextFieldValue(
                text = state.markdown,
                selection = TextRange(
                    editor.selection.start.coerceIn(0, n),
                    editor.selection.end.coerceIn(0, n),
                ),
            )
        }
    }

    // Hand-edited Markdown is an override, not something a toggle may silently
    // replace. Ask, and declining leaves the layout untouched — which undoes the
    // tap or drag that triggered this.
    state.pendingEdit?.let { edit ->
        AlertDialog(
            onDismissRequest = onDismissEdit,
            title = { Text("Replace your edits?") },
            text = {
                Text(
                    "You edited the Markdown by hand. Continuing to " + edit.describe() +
                        " regenerates the document from the selected regions and discards those edits.\n\n" +
                        "Cancel to keep your edits and undo this change.",
                )
            },
            confirmButton = { TextButton(onClick = onConfirmEdit) { Text("Replace") } },
            dismissButton = { TextButton(onClick = onDismissEdit) { Text("Keep my edits") } },
        )
    }

    if (state.confirmExit) {
        AlertDialog(
            onDismissRequest = onDismissExit,
            title = { Text("Leave this document?") },
            text = {
                Text(
                    buildString {
                        if (state.running) {
                            append("Recognition is still running and will be cancelled. ")
                        }
                        if (state.dirty) {
                            append("Your unsaved edits will be lost. ")
                        } else if (state.markdown.isNotBlank()) {
                            append("The recognised text will be discarded. ")
                        }
                        append("Save it first if you want to keep it.")
                    },
                )
            },
            confirmButton = { TextButton(onClick = onConfirmExit) { Text("Leave") } },
            dismissButton = { TextButton(onClick = onDismissExit) { Text("Stay") } },
        )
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
                    // The pencil/eye toggle is gone: the tabs below already choose
                    // between rendered and editable, and having both meant two
                    // controls for one state that could disagree.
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

            PrimaryTabRow(selectedTabIndex = state.tab.ordinal) {
                Tab(
                    selected = state.tab == ResultTab.LAYOUT,
                    onClick = { onTab(ResultTab.LAYOUT) },
                    text = { Text("Layout") },
                )
                Tab(
                    selected = state.tab == ResultTab.RENDERED,
                    onClick = { onTab(ResultTab.RENDERED) },
                    text = { Text("Rendered") },
                )
                Tab(
                    selected = state.tab == ResultTab.MARKDOWN,
                    onClick = { onTab(ResultTab.MARKDOWN) },
                    text = { Text(if (state.manualMarkdown != null) "Markdown *" else "Markdown") },
                )
            }

            when (state.tab) {
                ResultTab.LAYOUT -> LayoutTab(
                    state = state,
                    threshold = threshold,
                    scrollState = layoutScroll,
                    onToggle = onToggleRegion,
                    onBulk = onBulkSelect,
                    onMoveRegion = onMoveRegion,
                    onMovePage = onMovePage,
                    onRemovePage = onRemovePage,
                    onRemoveRegion = onRemoveRegion,
                    onSetType = onSetRegionType,
                    onSelectPage = onSelectLayoutPage,
                )

                ResultTab.MARKDOWN -> Column(Modifier.fillMaxSize()) {
                    if (state.manualMarkdown != null) {
                      Card(
                          Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp),
                          colors = CardDefaults.cardColors(
                              containerColor = MaterialTheme.colorScheme.secondaryContainer,
                          ),
                      ) {
                          Row(
                              Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 4.dp),
                              verticalAlignment = Alignment.CenterVertically,
                          ) {
                              Text(
                                  "Your edits are kept. Layout changes ask before replacing them.",
                                  style = MaterialTheme.typography.labelSmall,
                                  modifier = Modifier.weight(1f),
                              )
                              TextButton(onClick = onClearManual) { Text("Use generated") }
                          }
                      }
                    }
                    Surface(
                      modifier = Modifier.fillMaxSize().padding(12.dp),
                      shape = MaterialTheme.shapes.small,
                      color = MaterialTheme.colorScheme.surface,
                      border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                  ) {
                      Column(
                          Modifier
                              .fillMaxSize()
                              .verticalScroll(markdownScroll)
                              .padding(10.dp),
                      ) {
                          BasicTextField(
                              value = editor,
                              onValueChange = { v ->
                                  editor = v
                                  if (v.text != state.markdown) onTextChanged(v.text)
                              },
                              modifier = Modifier.fillMaxWidth(),
                              textStyle = TextStyle(
                                  fontFamily = FontFamily.Monospace,
                                  fontSize = 13.sp,
                                  lineHeight = 19.sp,
                                  color = MaterialTheme.colorScheme.onSurface,
                              ),
                              cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                              keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.None),
                              maxLines = Int.MAX_VALUE,
                              decorationBox = { inner ->
                                  if (editor.text.isEmpty()) {
                                      Text(
                                          "Recognised markdown appears here. You can edit it freely.",
                                          style = MaterialTheme.typography.bodyMedium,
                                          color = MaterialTheme.colorScheme.onSurfaceVariant,
                                      )
                                  }
                                  inner()
                              },
                          )
                      }
                    }
                }

                ResultTab.RENDERED -> Column(
                    Modifier
                        .fillMaxSize()
                        .verticalScroll(renderedScroll)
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
