@file:OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)

package org.cycloptics.app.ui.screens

import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectDragGesturesAfterLongPress
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.rememberTransformableState
import androidx.compose.foundation.gestures.transformable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.DragHandle
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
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
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import kotlinx.coroutines.launch
import org.cycloptics.app.SelectionMode
import org.cycloptics.app.UiState
import org.cycloptics.app.engine.LayoutCandidate
import org.cycloptics.app.engine.LayoutHitTest
import org.cycloptics.app.engine.LayoutPage
import org.cycloptics.app.engine.LayoutRules
import org.cycloptics.app.engine.RegionTypes
import java.util.Locale
import kotlin.math.roundToInt

/** Which item is being dragged, and how far it currently sits from its slot. */
private class DragState {
    var activeKey by mutableStateOf<String?>(null)
    var delta by mutableFloatStateOf(0f)
    /** Accumulated travel, kept here so a reorder cannot reset it mid-gesture. */
    var accum by mutableFloatStateOf(0f)

    fun begin(key: String) { activeKey = key; delta = 0f; accum = 0f }
    fun end() { activeKey = null; delta = 0f; accum = 0f }
}

/** Zoom of the preview, hoisted so a row tap can drive it as well as a pinch. */
private class ZoomState {
    var scale by mutableFloatStateOf(1f)
    var offset by mutableStateOf(Offset.Zero)
    var view by mutableStateOf(IntSize.Zero)

    fun clamp(o: Offset, s: Float): Offset {
        val mx = (s - 1f) * view.width / 2f
        val my = (s - 1f) * view.height / 2f
        return Offset(o.x.coerceIn(-mx, mx), o.y.coerceIn(-my, my))
    }

    fun reset() { scale = 1f; offset = Offset.Zero }
}

/**
 * The layout tab: page tabs, the preview, and the region list.
 *
 * The preview is the control — tap a rectangle to include or skip it, long-press
 * it to change its type. The list mirrors it and adds reordering, removal and a
 * preview of what each region actually read.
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
    onRemoveRegion: (Int, Int) -> Unit,
    onSetType: (Int, Int, String) -> Unit,
    onSelectPage: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()
    val rowHeight = 76.dp
    val rowStepPx = with(density) { rowHeight.toPx() }
    val tabStepPx = with(density) { 88.dp.toPx() }

    val rowDrag = remember { DragState() }
    val tabDrag = remember { DragState() }
    var typeDialogFor by remember { mutableStateOf<Int?>(null) }

    val pages = state.layoutPages
    val selIdx = pages.indexOfFirst { it.pageIndex == state.selectedPage }.let { if (it >= 0) it else 0 }
    val page = pages.getOrNull(selIdx)
    val zoom = remember(page?.pageIndex) { ZoomState() }

    // Both measurements are taken INSIDE the scrolled content. A modifier placed
    // after verticalScroll is part of the content and moves with it, so the old
    // "imageY - containerY + scrollState.value" counted the scroll twice and
    // overshot down the list. Two positions from inside the content differ by a
    // scroll-independent amount, which is exactly the offset animateScrollTo wants.
    var contentY by remember { mutableFloatStateOf(0f) }
    var imageY by remember { mutableFloatStateOf(0f) }

    Column(modifier.fillMaxSize().verticalScroll(scrollState)) {
      Column(
        Modifier
            .onGloballyPositioned { contentY = it.positionInRoot().y }
            .padding(horizontal = 12.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
      ) content@{
        if (pages.isEmpty() && state.layoutPending.isEmpty()) {
            Text(
                if (state.running) "Analysing layout…"
                else "Detected regions appear here once a page has been analysed.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            return@content
        }

        PageTabs(
            state = state,
            selIdx = selIdx,
            drag = tabDrag,
            stepPx = tabStepPx,
            onSelectPage = onSelectPage,
            onMovePage = onMovePage,
            onRemovePage = onRemovePage,
        )

        if (page == null) {
            Text(
                "Waiting for layout analysis…",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            LinearProgressIndicator(Modifier.fillMaxWidth())
            return@content
        }

        val selected = page.candidates.count { state.enabledRegions[it.id] ?: it.enabled }
        Text(
            "$selected of ${page.candidates.size} selected · " +
                String.format(Locale.US, "threshold %.2f", threshold),
            style = MaterialTheme.typography.titleSmall,
        )
        Text(
            "Tap a box to include or skip it, long-press to change its type. " +
                "Tap a row below to zoom to it.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Box(Modifier.onGloballyPositioned { imageY = it.positionInRoot().y }) {
            ZoomableLayout(
                state = state,
                page = page,
                threshold = threshold,
                zoom = zoom,
                onToggle = onToggle,
                onLongPressRegion = { id -> typeDialogFor = id },
            )
        }

        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedButton(onClick = { onBulk(page.pageIndex, SelectionMode.ALL) }) { Text("All") }
            OutlinedButton(onClick = { onBulk(page.pageIndex, SelectionMode.NONE) }) { Text("None") }
            OutlinedButton(
                onClick = { onBulk(page.pageIndex, SelectionMode.ABOVE_THRESHOLD) },
            ) { Text("≥ thr") }
        }

        // key(id) is what makes a drag survive a reorder. Without it the rows are
        // composed by position, so after one step the composable in this slot is a
        // different candidate: pointerInput's key changes, the running gesture
        // detector is cancelled and the touch falls through to the parent scroll.
        // Keying by identity moves the composition — and its pointerInput
        // coroutine — with the item, so the drag continues until the finger lifts.
        page.candidates.forEachIndexed { i, c ->
          key(c.id) {
            CandidateRow(
                state = state,
                candidate = c,
                threshold = threshold,
                rowHeight = rowHeight,
                stepPx = rowStepPx,
                drag = rowDrag,
                onToggle = { onToggle(c.id) },
                // i is the row's slot in the CURRENT order; key(c.id) below keeps
                // this lambda attached to the same candidate as it moves.
                onStep = { dir -> onMoveRegion(page.pageIndex, i, i + dir) },
                onRemove = { onRemoveRegion(page.pageIndex, c.id) },
                onLongPress = { typeDialogFor = c.id },
                onFocus = {
                    // Zoom first, then scroll: the framing needs the measured view,
                    // which exists because the preview is always composed.
                    LayoutHitTest.frameBox(
                        c.box, page.width, page.height,
                        zoom.view.width.toFloat(), zoom.view.height.toFloat(),
                    )?.let { f ->
                        zoom.scale = f[0]
                        zoom.offset = zoom.clamp(Offset(f[1], f[2]), f[0])
                    }
                    // Both positions are inside the scrolled content, so their
                    // difference is the preview's offset from the top of the
                    // content — exactly what brings its top to the viewport top.
                    val target = (imageY - contentY).roundToInt()
                    scope.launch { scrollState.animateScrollTo(target.coerceAtLeast(0)) }
                },
            )
          }
        }
        Spacer(Modifier.height(40.dp))
      }
    }

    // Retyping is a layout edit like any other, so it goes through the same
    // override confirmation in the ViewModel.
    typeDialogFor?.let { id ->
        val c = pages.flatMap { it.candidates }.firstOrNull { it.id == id }
        val owner = pages.firstOrNull { p -> p.candidates.any { it.id == id } }
        if (c != null && owner != null) {
            TypeDialog(
                candidate = c,
                onDismiss = { typeDialogFor = null },
                onPick = { label ->
                    typeDialogFor = null
                    onSetType(owner.pageIndex, id, label)
                },
            )
        } else {
            typeDialogFor = null
        }
    }
}

/**
 * Page tabs. The label is the drag handle: hold it and drag sideways to reorder
 * pages. Tapping the tab selects; the cross removes the page.
 */
@Composable
private fun PageTabs(
    state: UiState,
    selIdx: Int,
    drag: DragState,
    stepPx: Float,
    onSelectPage: (Int) -> Unit,
    onMovePage: (Int, Int) -> Unit,
    onRemovePage: (Int) -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        state.layoutPages.forEachIndexed { index, p ->
          key(p.pageIndex) {
            val handleKey = "tab-${p.pageIndex}"
            val dragging = drag.activeKey == handleKey
            val currentStep by rememberUpdatedState({ dir: Int -> onMovePage(index, index + dir) })
            Surface(
                shape = MaterialTheme.shapes.small,
                color = if (index == selIdx) MaterialTheme.colorScheme.secondaryContainer
                else MaterialTheme.colorScheme.surfaceVariant,
                modifier = Modifier
                    .zIndex(if (dragging) 1f else 0f)
                    .graphicsLayer {
                        translationX = if (dragging) drag.delta else 0f
                        shadowElevation = if (dragging) 8f else 0f
                    },
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        "Page ${p.pageIndex + 1}",
                        style = MaterialTheme.typography.labelLarge,
                        modifier = Modifier
                            .clickable(onClick = { onSelectPage(p.pageIndex) })
                            .padding(start = 12.dp, top = 10.dp, bottom = 10.dp, end = 4.dp)
                            .pointerInput(p.pageIndex, stepPx) {
                                detectDragGesturesAfterLongPress(
                                    onDragStart = {
                                        drag.begin(handleKey)
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                    },
                                    onDragEnd = { drag.end() },
                                    onDragCancel = { drag.end() },
                                    onDrag = { change, amount ->
                                        change.consume()
                                        drag.accum += amount.x
                                        while (drag.accum >= stepPx) {
                                            currentStep(1)
                                            drag.accum -= stepPx
                                        }
                                        while (drag.accum <= -stepPx) {
                                            currentStep(-1)
                                            drag.accum += stepPx
                                        }
                                        drag.delta = drag.accum
                                    },
                                )
                            },
                    )
                    IconButton(
                        onClick = { onRemovePage(p.pageIndex) },
                        modifier = Modifier.size(30.dp),
                    ) {
                        Icon(
                            Icons.Filled.Close,
                            contentDescription = "Remove page ${p.pageIndex + 1}",
                            modifier = Modifier.size(16.dp),
                        )
                    }
                }
            }
          }
        }
        // Pending pages are visible from the start, so the document's full extent
        // is known before analysis reaches them.
        state.layoutPending.forEach { p ->
            Surface(
                shape = MaterialTheme.shapes.small,
                color = MaterialTheme.colorScheme.surface,
            ) {
                Text(
                    "Page ${p + 1} …",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                )
            }
        }
    }
}

@Composable
private fun TypeDialog(
    candidate: LayoutCandidate,
    onDismiss: () -> Unit,
    onPick: (String) -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Region type") },
        text = {
            Column(Modifier.heightIn(max = 420.dp).verticalScroll(rememberScrollState())) {
                Text(
                    "The type selects the reading task and how the result is rendered. " +
                        "Changing it reads this region again.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(8.dp))
                RegionTypes.CHOICES.forEach { label ->
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .clickable(onClick = { onPick(label) })
                            .padding(vertical = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(selected = label == candidate.label, onClick = { onPick(label) })
                        Column(Modifier.weight(1f)) {
                            Text(label.replace('_', ' '), style = MaterialTheme.typography.bodyMedium)
                            Text(
                                RegionTypes.describe(label),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

/**
 * The preview, zoomable and tappable.
 *
 * Gestures live on the outer, untransformed Box so tap coordinates are in view
 * space; [LayoutHitTest.imagePoint] inverts the zoom and the letterbox from there.
 * Inside the graphicsLayer the coordinates would already be transformed and every
 * hit would be wrong when zoomed.
 */
@Composable
private fun ZoomableLayout(
    state: UiState,
    page: LayoutPage,
    threshold: Float,
    zoom: ZoomState,
    onToggle: (Int) -> Unit,
    onLongPressRegion: (Int) -> Unit,
) {
    val preview = remember(page.previewJpeg) {
        runCatching {
            BitmapFactory.decodeByteArray(page.previewJpeg, 0, page.previewJpeg.size)?.asImageBitmap()
        }.getOrNull()
    }
    val ratio = if (page.height > 0) page.width.toFloat() / page.height else 1f

    val transform = rememberTransformableState { zoomChange, panChange, _ ->
        val next = (zoom.scale * zoomChange).coerceIn(1f, 8f)
        zoom.scale = next
        zoom.offset = if (next <= 1.001f) Offset.Zero else zoom.clamp(zoom.offset + panChange, next)
    }

    val activeColor = MaterialTheme.colorScheme.primary
    val faintColor = MaterialTheme.colorScheme.outline
    val belowColor = MaterialTheme.colorScheme.tertiary
    val textSize = with(LocalDensity.current) { 11.sp.toPx() }
    val paint = remember { android.graphics.Paint().apply { isAntiAlias = true } }

    fun hitAt(tap: Offset): Int? {
        if (zoom.view.width <= 0 || page.width <= 0) return null
        val pt = LayoutHitTest.imagePoint(
            tapX = tap.x, tapY = tap.y,
            viewW = zoom.view.width.toFloat(), viewH = zoom.view.height.toFloat(),
            scale = zoom.scale, translationX = zoom.offset.x, translationY = zoom.offset.y,
            pageW = page.width, pageH = page.height,
        ) ?: return null
        return LayoutHitTest.hit(page.candidates, pt[0], pt[1])
    }

    val currentTap by rememberUpdatedState({ t: Offset -> hitAt(t)?.let(onToggle) })
    val currentLong by rememberUpdatedState({ t: Offset -> hitAt(t)?.let(onLongPressRegion) })
    val currentDouble by rememberUpdatedState({ t: Offset ->
        if (zoom.scale > 1.05f) {
            zoom.reset()
        } else {
            val next = 3f
            val c = Offset(zoom.view.width / 2f, zoom.view.height / 2f)
            zoom.scale = next
            zoom.offset = zoom.clamp((t - c) * (1f - next), next)
        }
    })

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Box(
            Modifier
                .fillMaxWidth()
                .aspectRatio(ratio.coerceIn(0.2f, 5f))
                .clipToBounds()
                .onSizeChanged { zoom.view = it }
                .pointerInput(page.pageIndex) {
                    detectTapGestures(
                        onTap = { currentTap(it) },
                        onLongPress = { currentLong(it) },
                        onDoubleTap = { currentDouble(it) },
                    )
                }
                .transformable(state = transform),
        ) {
            Box(
                Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        scaleX = zoom.scale
                        scaleY = zoom.scale
                        translationX = zoom.offset.x
                        translationY = zoom.offset.y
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
                    val ts = textSize / zoom.scale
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
                        // A skipped region is de-emphasised, so its caption gets a
                        // tight shadow; the full one made unselected labels smudge.
                        paint.setShadowLayer(
                            if (on) 4f else 1.2f, 0f, if (on) 1.5f else 0.5f,
                            android.graphics.Color.BLACK,
                        )
                        val label = "${c.label} ${String.format(Locale.US, "%.2f", c.score)}"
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
                String.format(Locale.US, "%.1f×", zoom.scale) +
                    if (zoom.scale > 1.05f) " · double-tap to reset" else " · pinch to zoom, tap a box",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f),
            )
            if (zoom.scale > 1.05f) {
                TextButton(onClick = { zoom.reset() }) { Text("Reset") }
            }
        }
    }
}

@Composable
private fun CandidateRow(
    state: UiState,
    candidate: LayoutCandidate,
    threshold: Float,
    rowHeight: Dp,
    stepPx: Float,
    drag: DragState,
    onToggle: () -> Unit,
    onStep: (Int) -> Unit,
    onRemove: () -> Unit,
    onLongPress: () -> Unit,
    onFocus: () -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    val enabled = state.enabledRegions[candidate.id] ?: candidate.enabled
    val read = candidate.id in state.readRegions
    val failed = candidate.id in state.failedRegions
    val below = candidate.score < threshold
    val snippet = state.regionSnippets[candidate.id]
    val handleKey = "region-${candidate.id}"
    val dragging = drag.activeKey == handleKey
    val currentStep by rememberUpdatedState(onStep)

    Card(
        Modifier
            .fillMaxWidth()
            .height(rowHeight)
            .zIndex(if (dragging) 1f else 0f)
            .graphicsLayer {
                // The row follows the finger; committing a step moves its slot and
                // the residual keeps it under the touch point.
                translationY = if (dragging) drag.delta else 0f
                shadowElevation = if (dragging) 10f else 0f
                scaleX = if (dragging) 1.02f else 1f
                scaleY = if (dragging) 1.02f else 1f
            },
        colors = CardDefaults.cardColors(
            containerColor = if (enabled) MaterialTheme.colorScheme.surfaceVariant
            else MaterialTheme.colorScheme.surface,
        ),
    ) {
        Row(
            Modifier.fillMaxSize().padding(horizontal = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(
                Icons.Filled.DragHandle,
                contentDescription = "Reorder ${candidate.label}",
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier
                    .size(30.dp)
                    .pointerInput(candidate.id, stepPx) {
                        detectDragGesturesAfterLongPress(
                            onDragStart = {
                                drag.begin(handleKey)
                                haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                            },
                            onDragEnd = { drag.end() },
                            onDragCancel = { drag.end() },
                            onDrag = { change, amount ->
                                change.consume()
                                drag.accum += amount.y
                                while (drag.accum >= stepPx) {
                                    currentStep(1)
                                    drag.accum -= stepPx
                                }
                                while (drag.accum <= -stepPx) {
                                    currentStep(-1)
                                    drag.accum += stepPx
                                }
                                drag.delta = drag.accum
                            },
                        )
                    },
            )
            Checkbox(checked = enabled, onCheckedChange = { onToggle() })
            Column(
                Modifier
                    .weight(1f)
                    .combinedClickable(onClick = onFocus, onLongClick = onLongPress),
            ) {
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
                                else -> "queued"
                            },
                        )
                        if (below) append(" · below thr")
                        if (candidate.label == LayoutRules.WHOLE_PAGE) append(" · whole page")
                    },
                    style = MaterialTheme.typography.labelSmall,
                    maxLines = 1,
                    color = if (below) MaterialTheme.colorScheme.tertiary
                    else MaterialTheme.colorScheme.onSurfaceVariant,
                )
                if (!snippet.isNullOrBlank()) {
                    Text(
                        snippet,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                    )
                }
            }
            IconButton(onClick = onRemove, modifier = Modifier.size(30.dp)) {
                Icon(
                    Icons.Filled.Close,
                    contentDescription = "Remove ${candidate.label}",
                    modifier = Modifier.size(16.dp),
                )
            }
        }
    }
}
