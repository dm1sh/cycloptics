package org.cycloptics.app.ui.screens

import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGesturesAfterLongPress
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.rememberTransformableState
import androidx.compose.foundation.gestures.transformable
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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.DragHandle
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.cycloptics.app.SelectionMode
import org.cycloptics.app.UiState
import org.cycloptics.app.engine.LayoutHitTest
import org.cycloptics.app.engine.LayoutPage
import org.cycloptics.app.engine.LayoutRules
import java.util.Locale

/**
 * The layout tab: every page, every rectangle the detector found with its
 * probability, and direct control over what is read and in what order.
 *
 * Rectangles below the display threshold are drawn too, dashed. They are the
 * reason this tab exists — a real run scored a document title at 0.37 and dropped
 * it without saying so.
 */
@Composable
fun LayoutTab(
    state: UiState,
    threshold: Float,
    scrollState: ScrollState,
    onToggle: (Int) -> Unit,
    onBulk: (Int, SelectionMode) -> Unit,
    onMoveRegion: (Int, Int, Int) -> Unit,
    onMovePage: (Int, Int) -> Unit,
    onRemovePage: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val density = LocalDensity.current
    val pageStepPx = with(density) { 56.dp.toPx() }
    val rowHeight = 60.dp
    val rowStepPx = with(density) { rowHeight.toPx() }

    Column(
        modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(horizontal = 12.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (state.layoutPages.isEmpty() && state.layoutPending.isEmpty()) {
            Text(
                if (state.running) "Analysing layout…"
                else "Detected regions appear here once a page has been analysed.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            return@Column
        }

        Text(
            "Tap a rectangle to include or skip it. Pinch to zoom, drag to pan. " +
                "Hold the handle to reorder; the cross drops a page.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        state.layoutPages.forEachIndexed { index, page ->
            PageCard(
                state = state,
                page = page,
                index = index,
                pageCount = state.layoutPages.size,
                threshold = threshold,
                rowHeight = rowHeight,
                rowStepPx = rowStepPx,
                pageStepPx = pageStepPx,
                onToggle = onToggle,
                onBulk = onBulk,
                onMoveRegion = onMoveRegion,
                onMovePage = onMovePage,
                onRemovePage = onRemovePage,
            )
        }

        // Placeholders, so a multi-page document shows its full extent from the
        // start rather than growing one card at a time.
        state.layoutPending.forEach { p ->
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Page ${p + 1}", style = MaterialTheme.typography.titleSmall)
                    Text(
                        "Waiting for layout analysis…",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                }
            }
        }
        Spacer(Modifier.height(40.dp))
    }
}

@Composable
private fun PageCard(
    state: UiState,
    page: LayoutPage,
    index: Int,
    pageCount: Int,
    threshold: Float,
    rowHeight: androidx.compose.ui.unit.Dp,
    rowStepPx: Float,
    pageStepPx: Float,
    onToggle: (Int) -> Unit,
    onBulk: (Int, SelectionMode) -> Unit,
    onMoveRegion: (Int, Int, Int) -> Unit,
    onMovePage: (Int, Int) -> Unit,
    onRemovePage: (Int) -> Unit,
) {
    val selected = page.candidates.count { state.enabledRegions[it.id] ?: it.enabled }
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                DragHandle(
                    stableKey = "page-${page.pageIndex}",
                    thresholdPx = pageStepPx,
                    label = "Reorder page ${page.pageIndex + 1}",
                    onStep = { dir -> onMovePage(index, index + dir) },
                )
                Column(Modifier.weight(1f)) {
                    Text(
                        "Page ${page.pageIndex + 1}" + if (pageCount > 1) "  ·  position ${index + 1}" else "",
                        style = MaterialTheme.typography.titleSmall,
                    )
                    Text(
                        "$selected of ${page.candidates.size} selected · " +
                            String.format(Locale.US, "threshold %.2f", threshold),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                IconButton(onClick = { onRemovePage(page.pageIndex) }) {
                    Icon(Icons.Filled.Close, contentDescription = "Remove page ${page.pageIndex + 1}")
                }
            }

            ZoomableLayout(state, page, threshold, onToggle)

            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedButton(onClick = { onBulk(page.pageIndex, SelectionMode.ALL) }) { Text("All") }
                OutlinedButton(onClick = { onBulk(page.pageIndex, SelectionMode.NONE) }) { Text("None") }
                OutlinedButton(
                    onClick = { onBulk(page.pageIndex, SelectionMode.ABOVE_THRESHOLD) },
                ) { Text("≥ thr") }
            }

            page.candidates.forEachIndexed { i, c ->
                CandidateRow(
                    state = state,
                    candidate = c,
                    threshold = threshold,
                    rowHeight = rowHeight,
                    stepPx = rowStepPx,
                    onToggle = { onToggle(c.id) },
                    onStep = { dir -> onMoveRegion(page.pageIndex, i, i + dir) },
                )
            }
        }
    }
}

/**
 * The preview, zoomable and tappable.
 *
 * Gestures live on the outer, untransformed Box so tap coordinates are in view
 * space; [LayoutHitTest.imagePoint] inverts the zoom and the letterbox from there.
 * Putting the tap detector inside the graphicsLayer would hand it coordinates
 * that are already transformed, and every hit would be wrong when zoomed.
 */
@Composable
private fun ZoomableLayout(
    state: UiState,
    page: LayoutPage,
    threshold: Float,
    onToggle: (Int) -> Unit,
) {
    val preview = remember(page.previewJpeg) {
        runCatching {
            BitmapFactory.decodeByteArray(page.previewJpeg, 0, page.previewJpeg.size)?.asImageBitmap()
        }.getOrNull()
    }
    val ratio = if (page.height > 0) page.width.toFloat() / page.height else 1f

    var scale by remember(page.pageIndex) { mutableFloatStateOf(1f) }
    var offset by remember(page.pageIndex) { mutableStateOf(Offset.Zero) }
    var viewSize by remember(page.pageIndex) { mutableStateOf(IntSize.Zero) }

    fun clampOffset(o: Offset, s: Float): Offset {
        val mx = (s - 1f) * viewSize.width / 2f
        val my = (s - 1f) * viewSize.height / 2f
        return Offset(o.x.coerceIn(-mx, mx), o.y.coerceIn(-my, my))
    }

    val transform = rememberTransformableState { zoomChange, panChange, _ ->
        val next = (scale * zoomChange).coerceIn(1f, 8f)
        scale = next
        offset = if (next <= 1.001f) Offset.Zero else clampOffset(offset + panChange, next)
    }

    val activeColor = MaterialTheme.colorScheme.primary
    val faintColor = MaterialTheme.colorScheme.outline
    val belowColor = MaterialTheme.colorScheme.tertiary
    val textSize = with(LocalDensity.current) { 11.sp.toPx() }
    val paint = remember {
        android.graphics.Paint().apply {
            isAntiAlias = true
            // A shadow, not a plate: the caption sits over the page image and has
            // to stay readable on both white paper and a dark photograph.
            setShadowLayer(4f, 0f, 1.5f, android.graphics.Color.BLACK)
        }
    }

    fun fit(): Float {
        if (viewSize.width <= 0 || page.width <= 0) return 0f
        return minOf(
            viewSize.width.toFloat() / page.width,
            viewSize.height.toFloat() / page.height.coerceAtLeast(1),
        )
    }

    // The caption is drawn inside the top of the box, so the strip it occupies is
    // excluded from hit testing: a label is not a button.
    val onTap: (Offset) -> Unit = { tap ->
        val f = fit()
        if (f > 0f) {
            val pt = LayoutHitTest.imagePoint(
                tapX = tap.x, tapY = tap.y,
                viewW = viewSize.width.toFloat(), viewH = viewSize.height.toFloat(),
                scale = scale, translationX = offset.x, translationY = offset.y,
                pageW = page.width, pageH = page.height,
            )
            if (pt != null) {
                val band = (textSize / scale) * 1.45f / f
                LayoutHitTest.hit(page.candidates, pt[0], pt[1], band)?.let(onToggle)
            }
        }
    }
    val onDoubleTap: (Offset) -> Unit = { tap ->
        if (scale > 1.05f) {
            scale = 1f
            offset = Offset.Zero
        } else {
            val next = 3f
            val c = Offset(viewSize.width / 2f, viewSize.height / 2f)
            scale = next
            offset = clampOffset((tap - c) * (1f - next), next)
        }
    }
    // Updated without restarting the detector: keying pointerInput on scale would
    // cancel an in-flight tap on every zoom step.
    val currentTap by rememberUpdatedState(onTap)
    val currentDouble by rememberUpdatedState(onDoubleTap)

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Box(
            Modifier
                .fillMaxWidth()
                .aspectRatio(ratio.coerceIn(0.2f, 5f))
                .clipToBounds()
                .onSizeChanged { viewSize = it }
                .pointerInput(page.pageIndex) {
                    detectTapGestures(
                        onTap = { currentTap(it) },
                        onDoubleTap = { currentDouble(it) },
                    )
                }
                .transformable(state = transform),
        ) {
            Box(
                Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        scaleX = scale
                        scaleY = scale
                        translationX = offset.x
                        translationY = offset.y
                    },
            ) {
                if (preview != null) {
                    Image(
                        bitmap = preview,
                        contentDescription = "Page ${page.pageIndex + 1} with detected regions",
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Fit,
                    )
                }
                Canvas(Modifier.fillMaxSize()) {
                    val sx = size.width / page.width.coerceAtLeast(1)
                    val sy = size.height / page.height.coerceAtLeast(1)
                    // Divided by scale so strokes and captions keep a constant
                    // size on screen instead of growing into the rectangles.
                    val ts = textSize / scale
                    paint.textSize = ts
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
                        val w = c.box.width * sx
                        val h = c.box.height * sy
                        drawRect(
                            color = color,
                            topLeft = Offset(left, top),
                            size = Size(w, h),
                            style = Stroke(
                                width = if (on) ts * 0.22f else ts * 0.16f,
                                pathEffect = if (on) null
                                else PathEffect.dashPathEffect(floatArrayOf(ts * 0.6f, ts * 0.4f), 0f),
                            ),
                        )
                        paint.color = color.toArgb()
                        val label = "${c.label} ${String.format(Locale.US, "%.2f", c.score)}"
                        // Lowered into the box, and clamped so a box at the very
                        // top of the page still shows its caption.
                        val baseline = (top + ts * 1.05f).coerceAtMost(top + h).coerceAtLeast(ts)
                        drawIntoCanvas {
                            it.nativeCanvas.drawText(label, left + ts * 0.25f, baseline, paint)
                        }
                    }
                }
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                String.format(Locale.US, "%.1f×", scale) +
                    if (scale > 1.05f) " · double-tap to reset" else " · pinch to zoom, tap a box",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
            )
            if (scale > 1.05f) {
                TextButton(onClick = { scale = 1f; offset = Offset.Zero }) { Text("Reset") }
            }
        }
    }
}

/**
 * A press-and-drag reorder handle.
 *
 * Long-press first, so a normal swipe still scrolls the list — the reason a plain
 * drag detector cannot be used here. Keyed on a stable id rather than the index:
 * reordering changes the index, and rekeying on it would cancel the drag after
 * the first step.
 */
@Composable
private fun DragHandle(
    stableKey: Any,
    thresholdPx: Float,
    label: String,
    onStep: (Int) -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    val currentStep by rememberUpdatedState(onStep)
    var accum by remember { mutableFloatStateOf(0f) }
    Icon(
        Icons.Filled.DragHandle,
        contentDescription = label,
        tint = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier
            .size(28.dp)
            .pointerInput(stableKey, thresholdPx) {
                detectDragGesturesAfterLongPress(
                    onDragStart = {
                        accum = 0f
                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                    },
                    onDragEnd = { accum = 0f },
                    onDragCancel = { accum = 0f },
                    onDrag = { change, amount ->
                        change.consume()
                        accum += amount.y
                        while (accum >= thresholdPx) {
                            currentStep(1)
                            accum -= thresholdPx
                        }
                        while (accum <= -thresholdPx) {
                            currentStep(-1)
                            accum += thresholdPx
                        }
                    },
                )
            },
    )
}

@Composable
private fun CandidateRow(
    state: UiState,
    candidate: org.cycloptics.app.engine.LayoutCandidate,
    threshold: Float,
    rowHeight: androidx.compose.ui.unit.Dp,
    stepPx: Float,
    onToggle: () -> Unit,
    onStep: (Int) -> Unit,
) {
    val enabled = state.enabledRegions[candidate.id] ?: candidate.enabled
    val read = candidate.id in state.readRegions
    val failed = candidate.id in state.failedRegions
    val below = candidate.score < threshold
    Card(
        Modifier.fillMaxWidth().height(rowHeight).clickable(onClick = onToggle),
        colors = CardDefaults.cardColors(
            containerColor = if (enabled) MaterialTheme.colorScheme.surfaceVariant
            else MaterialTheme.colorScheme.surface,
        ),
    ) {
        Row(
            Modifier.fillMaxSize().padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            DragHandle(
                stableKey = "region-${candidate.id}",
                thresholdPx = stepPx,
                label = "Reorder ${candidate.label}",
                onStep = onStep,
            )
            Checkbox(checked = enabled, onCheckedChange = { onToggle() })
            Spacer(Modifier.width(2.dp))
            Column(Modifier.weight(1f)) {
                Text(
                    candidate.label.replace('_', ' '),
                    style = MaterialTheme.typography.bodyMedium,
                    maxLines = 1,
                )
                Text(
                    buildString {
                        append(String.format(Locale.US, "%.2f", candidate.score))
                        append(" · ")
                        append("${candidate.box.width.toInt()}×${candidate.box.height.toInt()}")
                        append(" · ")
                        append(
                            when {
                                !enabled -> "skipped"
                                failed -> "failed"
                                read -> "read"
                                candidate.id in state.queuedRegions -> "queued"
                                else -> "queued"
                            },
                        )
                        if (below) append(" · below thr")
                        if (candidate.label == LayoutRules.WHOLE_PAGE) append(" · nothing detected")
                    },
                    style = MaterialTheme.typography.labelSmall,
                    maxLines = 1,
                    color = if (below) MaterialTheme.colorScheme.tertiary
                    else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}
