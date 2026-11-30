package org.cycloptics.app.ui.screens

import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.cycloptics.app.SelectionMode
import org.cycloptics.app.UiState
import org.cycloptics.app.engine.LayoutCandidate
import org.cycloptics.app.engine.LayoutRules
import java.util.Locale

/**
 * The layout tab: every rectangle the detector found, with its probability, and
 * a switch that decides whether it is read and included in the Markdown.
 *
 * Rectangles below the display threshold are drawn too, dashed. They are the
 * reason this tab exists — a real run scored a document title at 0.37 and dropped
 * it without saying so, and there was no way to get it back.
 */
@Composable
fun LayoutTab(
    state: UiState,
    threshold: Float,
    scrollState: ScrollState,
    onToggle: (Int) -> Unit,
    onSelectPage: (Int) -> Unit,
    onBulk: (Int, SelectionMode) -> Unit,
    modifier: Modifier = Modifier,
) {
    val page = state.layoutPages.getOrNull(state.layoutPageIndex)
    Column(
        modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (page == null) {
            Text(
                if (state.running) "Analysing layout…"
                else "Detected regions appear here once a page has been analysed.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            return@Column
        }

        if (state.layoutPages.size > 1) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                itemsIndexed(state.layoutPages) { i, p ->
                    FilterChip(
                        selected = i == state.layoutPageIndex,
                        onClick = { onSelectPage(i) },
                        label = { Text("Page ${p.pageIndex + 1}") },
                    )
                }
            }
        }

        val selected = page.candidates.count { state.enabledRegions[it.id] ?: it.enabled }
        Text(
            "$selected of ${page.candidates.size} regions selected · " +
                String.format(Locale.US, "threshold %.2f", threshold),
            style = MaterialTheme.typography.titleSmall,
        )
        Text(
            "Tick a region to read it and include it in the Markdown. Untick to skip it, " +
                "or to drop text already read. Dashed boxes scored below the threshold.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { onBulk(page.pageIndex, SelectionMode.ALL) }) { Text("All") }
            OutlinedButton(onClick = { onBulk(page.pageIndex, SelectionMode.NONE) }) { Text("None") }
            OutlinedButton(
                onClick = { onBulk(page.pageIndex, SelectionMode.ABOVE_THRESHOLD) },
            ) { Text("≥ threshold") }
        }

        LayoutOverlay(state, page.pageIndex, threshold)

        page.candidates.forEach { c ->
            CandidateRow(
                candidate = c,
                enabled = state.enabledRegions[c.id] ?: c.enabled,
                read = c.id in state.readRegions,
                threshold = threshold,
                onToggle = { onToggle(c.id) },
            )
        }
        Spacer(Modifier.height(40.dp))
    }
}

@Composable
private fun LayoutOverlay(state: UiState, pageIndex: Int, threshold: Float) {
    val page = state.layoutPages.getOrNull(pageIndex) ?: return
    // Keyed on the byte array, which is stable for the life of the run, so the
    // preview is decoded once per page rather than on every recomposition.
    val preview = remember(page.previewJpeg) {
        runCatching {
            BitmapFactory.decodeByteArray(page.previewJpeg, 0, page.previewJpeg.size)?.asImageBitmap()
        }.getOrNull()
    }
    val ratio = if (page.height > 0) page.width.toFloat() / page.height else 1f
    val activeColor = MaterialTheme.colorScheme.primary
    val faintColor = MaterialTheme.colorScheme.outline
    val belowColor = MaterialTheme.colorScheme.tertiary
    val textSize = with(LocalDensity.current) { 11.sp.toPx() }
    val paint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true
            setShadowLayer(3f, 0f, 1f, android.graphics.Color.BLACK)
        }
    }

    Card(Modifier.fillMaxWidth()) {
        Box(Modifier.fillMaxWidth().aspectRatio(ratio.coerceIn(0.2f, 5f))) {
            if (preview != null) {
                Image(
                    bitmap = preview,
                    contentDescription = "Page with detected regions",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Fit,
                )
            }
            Canvas(Modifier.fillMaxSize()) {
                val sx = size.width / page.width.coerceAtLeast(1)
                val sy = size.height / page.height.coerceAtLeast(1)
                paint.textSize = textSize
                page.candidates.forEach { c ->
                    val on = state.enabledRegions[c.id] ?: c.enabled
                    val below = c.score < threshold
                    val color = when {
                        !on -> faintColor
                        below -> belowColor
                        else -> activeColor
                    }
                    val left = c.box.left * sx
                    val top = c.box.top * sy
                    drawRect(
                        color = color,
                        topLeft = Offset(left, top),
                        size = Size(c.box.width * sx, c.box.height * sy),
                        style = Stroke(
                            width = if (on) textSize * 0.22f else textSize * 0.16f,
                            pathEffect = if (on) null
                            else PathEffect.dashPathEffect(floatArrayOf(textSize * 0.6f, textSize * 0.4f), 0f),
                        ),
                    )
                    paint.color = color.toArgb()
                    val label = "${c.label} ${String.format(Locale.US, "%.2f", c.score)}"
                    // Keep the caption inside the canvas: a box at the very top
                    // would otherwise have its label clipped away.
                    val baseline = (top - textSize * 0.3f).coerceAtLeast(textSize)
                    drawIntoCanvas { it.nativeCanvas.drawText(label, left + textSize * 0.2f, baseline, paint) }
                }
            }
        }
    }
}

@Composable
private fun CandidateRow(
    candidate: LayoutCandidate,
    enabled: Boolean,
    read: Boolean,
    threshold: Float,
    onToggle: () -> Unit,
) {
    val below = candidate.score < threshold
    Card(
        Modifier.fillMaxWidth().clickable(onClick = onToggle),
        colors = CardDefaults.cardColors(
            containerColor = if (enabled) MaterialTheme.colorScheme.surfaceVariant
            else MaterialTheme.colorScheme.surface,
        ),
    ) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Checkbox(checked = enabled, onCheckedChange = { onToggle() })
            Spacer(Modifier.width(4.dp))
            Column(Modifier.weight(1f)) {
                Text(
                    candidate.label.replace('_', ' '),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Text(
                    buildString {
                        append(String.format(Locale.US, "%.2f", candidate.score))
                        append(" · ")
                        append("${candidate.box.width.toInt()}×${candidate.box.height.toInt()} px")
                        append(" · ")
                        append(
                            when {
                                !enabled -> "skipped"
                                read -> "read"
                                else -> "queued"
                            },
                        )
                        if (below) append(" · below threshold")
                        if (candidate.label == LayoutRules.WHOLE_PAGE) append(" · nothing detected")
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = if (below) MaterialTheme.colorScheme.tertiary
                    else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}
