package org.cycloptics.app

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.cycloptics.app.data.AppSettings
import org.cycloptics.app.data.ModelSet
import org.cycloptics.app.data.ModelStore
import org.cycloptics.app.data.SettingsRepository
import org.cycloptics.app.engine.DiagLog
import org.cycloptics.app.engine.LayoutCandidate
import org.cycloptics.app.engine.LayoutPage
import org.cycloptics.app.engine.MarkdownAssembly
import org.cycloptics.app.engine.OcrEngine
import org.cycloptics.app.engine.Reorder
import org.cycloptics.app.engine.VlmBridge
import org.cycloptics.app.engine.WorkQueue
import org.cycloptics.app.input.PageSource
import org.cycloptics.app.input.PageSources
import org.cycloptics.app.markdown.DocumentImages
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class Screen { HOME, MODELS, RESULT, SETTINGS, ABOUT }

/** Tabs on the result page. Layout comes first: it is the queue, not a report. */
enum class ResultTab { LAYOUT, RENDERED, MARKDOWN }

enum class SelectionMode { ALL, NONE, ABOVE_THRESHOLD }

/**
 * An edit to the layout that would regenerate the Markdown.
 *
 * Held rather than applied when the user has hand-edited the Markdown: they get
 * asked first, and declining simply never applies it, which is what undoes the
 * gesture that triggered it.
 */
sealed interface LayoutEdit {
    data class Toggle(val id: Int) : LayoutEdit
    data class Bulk(val pageIndex: Int, val mode: SelectionMode) : LayoutEdit
    data class MoveRegion(val pageIndex: Int, val from: Int, val to: Int) : LayoutEdit
    data class MovePage(val from: Int, val to: Int) : LayoutEdit
    data class RemovePage(val pageIndex: Int) : LayoutEdit
    data class RemoveRegion(val pageIndex: Int, val id: Int) : LayoutEdit
    data class SetType(val pageIndex: Int, val id: Int, val label: String) : LayoutEdit

    fun describe(): String = when (this) {
        is Toggle -> "change which regions are included"
        is Bulk -> "change the selection on a page"
        is MoveRegion -> "reorder regions"
        is MovePage -> "reorder pages"
        is RemovePage -> "remove a page"
        is RemoveRegion -> "remove a region"
        is SetType -> "change a region's type and read it again"
    }
}

data class UiState(
    val screen: Screen = Screen.HOME,
    val running: Boolean = false,
    val status: String = "",
    val pageDone: Int = 0,
    val pageCount: Int = 0,
    val regionDone: Int = 0,
    val regionCount: Int = 0,
    /** What the editor shows and Save writes: the manual override, else the assembly. */
    val markdown: String = "",
    /** Non-null once the user edits the Markdown by hand. Wins over the assembly. */
    val manualMarkdown: String? = null,
    val images: DocumentImages = DocumentImages(),
    val tab: ResultTab = ResultTab.LAYOUT,
    val dirty: Boolean = false,
    val error: String? = null,
    val notice: String? = null,
    val stats: String = "",
    val sourceName: String = "",
    val engineLoaded: Boolean = false,
    /** Pages in document order. The user can reorder and remove these. */
    val layoutPages: List<LayoutPage> = emptyList(),
    /** Source pages still waiting for layout analysis. */
    val layoutPending: List<Int> = emptyList(),
    /** Region id -> included in the document. */
    val enabledRegions: Map<Int, Boolean> = emptyMap(),
    /** Regions already read, so the tab can show read vs queued. */
    val readRegions: Set<Int> = emptySet(),
    /** First words of each read region, shown on its row. */
    val regionSnippets: Map<Int, String> = emptyMap(),
    /** Source page index the layout tab is showing; -1 means the first. */
    val selectedPage: Int = -1,
    /** Regions asked for but not yet read. Survives the end of a run. */
    val queuedRegions: Set<Int> = emptySet(),
    val failedRegions: Set<Int> = emptySet(),
    val confirmExit: Boolean = false,
    /** Set when an edit needs permission to overwrite manual Markdown edits. */
    val pendingEdit: LayoutEdit? = null,
)

class MainViewModel(app: Application) : AndroidViewModel(app) {

    val settingsRepository = SettingsRepository(app)
    val modelStore = ModelStore(app)
    val cachedModelBytes = MutableStateFlow(0L)

    private val _ui = MutableStateFlow(UiState())
    val ui: StateFlow<UiState> = _ui.asStateFlow()

    val settings: StateFlow<AppSettings> = settingsRepository.settings
    val models: StateFlow<ModelSet> = modelStore.models

    private var engine: OcrEngine? = null

    /**
     * The work pump. Lives for the whole session, not for one run: it waits on
     * [wake] when there is nothing to do, so ticking a rectangle after everything
     * finished still gets it read.
     */
    private var pump: Job? = null
    private val wake = Channel<Unit>(Channel.CONFLATED)

    /** Kept open so a late tick can re-render the page it needs. */
    private var source: PageSource? = null
    private var sourceMaxEdge = 0

    /**
     * Rendered pages, at most two. Re-rendering is cheap next to reading, and
     * holding every page of a long document as a Bitmap is not affordable.
     */
    private val pageCache = LinkedHashMap<Int, Bitmap>()

    private val figureCounters = HashMap<Int, Int>()
    private var runEpoch = 0
    private var startedAt = 0L
    private var readCount = 0
    private var failedCount = 0
    private var fallbackCount = 0
    private var firstFailure: String? = null
    private var pendingCameraUri: Uri? = null

    /**
     * Per-region Markdown, keyed by a id assigned from the source page and the
     * detection index. Never from list position: reordering must not swap the
     * text of two regions.
     */
    private val regionBlocks = java.util.concurrent.ConcurrentHashMap<Int, String>()


    fun navigate(screen: Screen) { _ui.update { it.copy(screen = screen, error = null) } }

    fun consumeNotice() { _ui.update { it.copy(notice = null) } }
    fun consumeError() { _ui.update { it.copy(error = null) } }

    fun updateSettings(block: (AppSettings) -> AppSettings) {
        val before = settings.value
        settingsRepository.update(block)
        val after = settings.value
        val needsReload = before.threads != after.threads ||
            before.contextSize != after.contextSize ||
            before.batchSize != after.batchSize ||
            before.imageMaxTokens != after.imageMaxTokens ||
            before.visionFlashAttn != after.visionFlashAttn ||
            before.visionCheckpoints != after.visionCheckpoints ||
            before.useNnapi != after.useNnapi
        if (needsReload) releaseEngine()
    }

    /**
     * Detaches the engine and frees it off the caller's thread. nativeFree takes
     * the session mutex, which a running encode holds, so closing inline would
     * freeze the UI exactly when someone is trying to escape a slow run.
     */
    fun releaseEngine() {
        val e = engine ?: return
        engine = null
        _ui.update { it.copy(engineLoaded = false) }
        e.cancel()
        viewModelScope.launch(Dispatchers.IO) { runCatching { e.close() } }
    }

    fun clearPreparedModels() {
        val e = engine
        engine = null
        _ui.update { it.copy(engineLoaded = false) }
        e?.cancel()
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { e?.close() }
            val freed = org.cycloptics.app.data.ModelFiles.clear(getApplication())
            cachedModelBytes.value = 0L
            _ui.update {
                it.copy(
                    notice = if (freed > 0) "Freed ${freed / (1024 * 1024)} MB of prepared model copies."
                    else "Nothing to clear.",
                )
            }
        }
    }

    fun refreshCachedModelBytes() {
        cachedModelBytes.value = org.cycloptics.app.data.ModelFiles.cachedBytes(getApplication())
    }

    fun pickCameraUri(uri: Uri) { pendingCameraUri = uri }

    fun onCameraResult(success: Boolean) {
        val uri = pendingCameraUri
        pendingCameraUri = null
        if (success && uri != null) startImages(listOf(uri), "Camera capture")
    }

    fun startImages(uris: List<Uri>, name: String? = null) {
        if (uris.isEmpty()) return
        val label = name ?: if (uris.size == 1) displayName(uris[0]) else "${uris.size} images"
        startSession { PageSources.images(getApplication(), uris, label) }
    }

    fun startDocument(uri: Uri) {
        val label = displayName(uri)
        startSession { PageSources.document(getApplication(), uri, label) }
    }

    /**
     * Entry point for ACTION_SEND / ACTION_VIEW. Dispatches on content, not on
     * the MIME type the sender supplied: DjVu is often labelled
     * application/octet-stream, and trusting that would reject a readable file.
     */
    fun startShared(uris: List<Uri>) {
        if (uris.isEmpty()) return
        if (uris.size > 1) {
            startImages(uris, "${uris.size} shared images")
            return
        }
        val uri = uris[0]
        val name = displayName(uri)
        DiagLog.i(
            "MainViewModel",
            "shared: $name type=" +
                runCatching { getApplication<Application>().contentResolver.getType(uri) }.getOrNull(),
        )
        if (looksLikeImage(uri) && !looksLikeDocument(uri)) {
            startImages(listOf(uri), name)
            return
        }
        startDocument(uri)
    }

    private fun header(uri: Uri, n: Int = 8): ByteArray {
        val buf = ByteArray(n)
        val read = runCatching {
            getApplication<Application>().contentResolver.openInputStream(uri)?.use { it.read(buf) } ?: 0
        }.getOrDefault(0)
        return if (read > 0) buf.copyOf(read) else ByteArray(0)
    }

    private fun looksLikeDocument(uri: Uri): Boolean {
        val h = header(uri, 5)
        if (h.size < 4) return false
        val magic = String(h, 0, 4, Charsets.US_ASCII)
        return magic == "%PDF" || magic == "AT&T"
    }

    private fun looksLikeImage(uri: Uri): Boolean {
        val resolver = getApplication<Application>().contentResolver
        val type = runCatching { resolver.getType(uri) }.getOrNull()
        if (type != null && type.startsWith("image/")) return true
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        val ok = runCatching {
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        }.isSuccess
        return ok && bounds.outWidth > 0 && bounds.outHeight > 0
    }

    private fun displayName(uri: Uri): String {
        var name = uri.lastPathSegment ?: "document"
        runCatching {
            getApplication<Application>().contentResolver
                .query(uri, null, null, null, null)?.use { c ->
                    val i = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (c.moveToFirst() && i >= 0) c.getString(i)?.let { name = it }
                }
        }
        return name
    }

    // ---------------------------------------------------------------- session

    private fun startSession(makeSource: () -> PageSource) {
        if (_ui.value.running) {
            _ui.update {
                it.copy(notice = "Already recognising a document. Cancel it first, or wait for it to finish.")
            }
            return
        }
        val modelSet = models.value
        if (!modelSet.isComplete) {
            _ui.update {
                it.copy(
                    screen = Screen.MODELS,
                    notice = if (modelSet.usesLiteRtLm) {
                        "Select the layout model and the LiteRT-LM bundle before running OCR."
                    } else {
                        "Select the layout model and a recognizer before running OCR."
                    },
                )
            }
            return
        }

        endSession()
        regionBlocks.clear()
        figureCounters.clear()
        readCount = 0
        failedCount = 0
        fallbackCount = 0
        firstFailure = null
        val images = DocumentImages()
        _ui.update {
            it.copy(
                screen = Screen.RESULT,
                running = true,
                status = "Preparing…",
                pageDone = 0, pageCount = 0, regionDone = 0, regionCount = 0,
                markdown = "", manualMarkdown = null, images = images,
                tab = ResultTab.LAYOUT, dirty = false, error = null, stats = "",
                layoutPages = emptyList(), layoutPending = emptyList(),
                enabledRegions = emptyMap(), readRegions = emptySet(),
                queuedRegions = emptySet(), failedRegions = emptySet(),
                confirmExit = false, pendingEdit = null,
            )
        }

        val epoch = ++runEpoch
        startedAt = System.currentTimeMillis()
        pump = viewModelScope.launch(Dispatchers.Default) {
            try {
                val src = makeSource()
                source = src
                val total = src.pageCount
                if (total <= 0) throw IllegalStateException("The document has no pages.")
                sourceMaxEdge = settings.value.maxPageEdge
                _ui.update {
                    it.copy(
                        pageCount = total,
                        sourceName = src.displayName,
                        layoutPending = (0 until total).toList(),
                    )
                }

                val e = engine ?: OcrEngine(getApplication(), modelSet, settings.value).also { engine = it }
                e.ensureLoaded { s -> _ui.update { it.copy(status = s) } }
                _ui.update { it.copy(engineLoaded = true) }
                wake.trySend(Unit)

                // The pump owns everything from here. It stays alive when the
                // queue empties so a later tick can still be served.
                while (isActive) {
                    val work = nextWork()
                    if (work == null) {
                        finishIfIdle(epoch)
                        wake.receive()
                        continue
                    }
                    _ui.update { it.copy(running = true, error = null) }
                    when (work) {
                        is Work.Analyze -> doAnalyze(e, work.pageIndex, epoch)
                        is Work.Read -> doRead(e, work.page, work.candidate, epoch)
                    }
                }
            } catch (_: CancellationException) {
                // Session torn down; nothing to report.
            } catch (t: Throwable) {
                if (epoch == runEpoch) {
                    DiagLog.e("MainViewModel", "session failed", t)
                    _ui.update {
                        it.copy(running = false, status = "Failed", error = t.message ?: t.javaClass.simpleName)
                    }
                }
            }
        }
    }

    private sealed interface Work {
        data class Analyze(val pageIndex: Int) : Work
        data class Read(val page: LayoutPage, val candidate: LayoutCandidate) : Work
    }

    /**
     * Layout for every page first, then reading.
     *
     * Layout is ~2 s a page against ~9 s a region, and doing it up front means
     * every page is visible, reorderable and removable before any expensive
     * reading is spent on it.
     */
    private fun nextWork(): Work? {
        val s = _ui.value
        s.layoutPending.firstOrNull()?.let { return Work.Analyze(it) }
        val next = WorkQueue.nextRegion(s.layoutPages, s.queuedRegions, s.readRegions)
        return if (next != null) Work.Read(next.first, next.second) else null
    }

    private fun bitmapFor(pageIndex: Int): Bitmap {
        pageCache[pageIndex]?.let { if (!it.isRecycled) return it }
        val src = source ?: throw IllegalStateException("The document is no longer open.")
        val b = src.render(pageIndex, sourceMaxEdge)
        pageCache[pageIndex] = b
        // The pump is single-threaded and the newest entry is the one in use, so
        // evicting the oldest cannot recycle a bitmap that is being read.
        while (pageCache.size > 2) {
            val oldest = pageCache.keys.first()
            pageCache.remove(oldest)?.recycle()
        }
        return b
    }

    private suspend fun doAnalyze(e: OcrEngine, pageIndex: Int, epoch: Int) {
        val total = _ui.value.pageCount
        _ui.update { it.copy(status = "Analysing layout of page ${pageIndex + 1} of $total…") }
        val bitmap = bitmapFor(pageIndex)
        val lp = e.analyzeLayout(bitmap, pageIndex)
        if (epoch != runEpoch) return
        _ui.update { s ->
            val queued = s.queuedRegions + lp.candidates.filter { it.enabled }.map { it.id }
            s.copy(
                layoutPages = s.layoutPages + lp,
                layoutPending = s.layoutPending - pageIndex,
                enabledRegions = s.enabledRegions + lp.candidates.associate { it.id to it.enabled },
                queuedRegions = queued,
                pageDone = s.pageDone + 1,
            )
        }
        refreshStats()
    }

    private suspend fun doRead(e: OcrEngine, page: LayoutPage, c: LayoutCandidate, epoch: Int) {
        val s = _ui.value
        _ui.update {
            it.copy(
                status = "Reading ${c.label.replace('_', ' ')} on page ${page.pageIndex + 1}…",
                regionCount = s.queuedRegions.size + s.readRegions.size,
            )
        }
        val bitmap = bitmapFor(page.pageIndex)
        val fig = figureCounters[page.pageIndex] ?: 0
        val result = try {
            e.recognizeOne(bitmap, page.pageIndex, c, _ui.value.images, fig)
        } catch (ce: CancellationException) {
            // Two different things arrive here. If the coroutine itself was
            // cancelled the session is being torn down and this must propagate.
            // If it is still active, the engine aborted native work on Cancel:
            // drop the region and let the pump idle, keeping the session usable.
            if (!currentCoroutineContext().isActive) throw ce
            _ui.update { it.copy(queuedRegions = it.queuedRegions - c.id) }
            return
        }
        if (epoch != runEpoch) return
        if (c.label in org.cycloptics.app.engine.LayoutRules.IMAGE_LABELS) {
            figureCounters[page.pageIndex] = fig + 1
        }
        if (result.usedFallback) fallbackCount++
        if (result.failed) {
            failedCount++
            if (firstFailure == null) firstFailure = result.failure
        }
        readCount++
        regionBlocks[c.id] = result.block
        val snippet = MarkdownAssembly.snippet(result.block)
        _ui.update {
            it.copy(
                regionSnippets = it.regionSnippets + (c.id to snippet),
                readRegions = it.readRegions + c.id,
                queuedRegions = it.queuedRegions - c.id,
                failedRegions = if (result.failed) it.failedRegions + c.id else it.failedRegions,
                regionDone = it.readRegions.size + 1,
            )
        }
        rebuildMarkdown()
        refreshStats()
    }

    private fun finishIfIdle(epoch: Int) {
        if (epoch != runEpoch) return
        if (!_ui.value.running) return
        rebuildMarkdown()
        // Re-read after the rebuild: the snapshot from before it is stale.
        val s = _ui.value
        val produced = s.markdown.trim()
        val allOff = s.enabledRegions.isNotEmpty() && s.enabledRegions.values.none { it }
        val emptyReason = if (produced.isEmpty() && s.layoutPending.isEmpty()) {
            buildString {
                append("Nothing was recognised. ")
                when {
                    allOff -> append("Every region is switched off. Tap a rectangle to read it.")
                    failedCount > 0 -> {
                        append("$failedCount regions failed")
                        firstFailure?.let { append(": ").append(it) }
                        append(". ")
                    }
                    readCount == 0 -> append("No regions have been read yet. ")
                    else -> append("Every region came back empty. ")
                }
                if (!allOff) append("Save the diagnostic log from Settings and share it for analysis.")
            }
        } else null
        if (emptyReason != null) DiagLog.w("MainViewModel", emptyReason)
        _ui.update {
            it.copy(
                running = false,
                status = if (emptyReason != null) "Nothing recognised" else "Done",
                error = emptyReason,
            )
        }
        refreshStats()
        if (!settings.value.keepModelLoaded) releaseEngine()
    }

    private fun refreshStats() {
        val s = _ui.value
        val secs = (System.currentTimeMillis() - startedAt) / 1000.0
        val pages = s.layoutPages.size
        _ui.update {
            it.copy(
                stats = buildString {
                    append("$pages page${if (pages == 1) "" else "s"} · $readCount read")
                    if (it.queuedRegions.isNotEmpty()) append(" · ${it.queuedRegions.size} queued")
                    if (failedCount > 0) append(" · $failedCount failed")
                    append(String.format(Locale.US, " · %.1f s", secs))
                    if (fallbackCount > 0) append(" · $fallbackCount whole-page fallback")
                },
            )
        }
    }

    private fun endSession() {
        pump?.cancel()
        pump = null
        runEpoch++
        engine?.cancel()
        pageCache.values.forEach { runCatching { it.recycle() } }
        pageCache.clear()
        runCatching { source?.close() }
        source = null
    }

    // ------------------------------------------------------------- markdown

    /**
     * Rebuilds from the per-region blocks, the live selection and the current
     * order. A manual override wins: the user's edits are not silently thrown
     * away, and [requestEdit] is what asks permission to replace them.
     */
    private fun rebuildMarkdown() {
        val s = _ui.value
        val assembled = MarkdownAssembly.document(
            pages = s.layoutPages,
            blocks = regionBlocks.toMap(),
            enabled = s.enabledRegions,
            multiPage = s.pageCount > 1,
        )
        _ui.update { it.copy(markdown = it.manualMarkdown ?: assembled) }
    }

    /**
     * Applies a layout edit, asking first if it would replace hand-edited
     * Markdown. Declining leaves the state untouched, which undoes the gesture.
     */
    private fun requestEdit(edit: LayoutEdit) {
        if (_ui.value.manualMarkdown != null) {
            _ui.update { it.copy(pendingEdit = edit) }
            return
        }
        applyEdit(edit)
    }

    fun confirmPendingEdit() {
        val edit = _ui.value.pendingEdit ?: return
        _ui.update { it.copy(pendingEdit = null, manualMarkdown = null) }
        applyEdit(edit)
    }

    fun dismissPendingEdit() { _ui.update { it.copy(pendingEdit = null) } }

    /** Discards the manual override and goes back to the generated document. */
    fun clearManualMarkdown() {
        _ui.update { it.copy(manualMarkdown = null, dirty = false) }
        rebuildMarkdown()
    }

    private fun applyEdit(edit: LayoutEdit) {
        when (edit) {
            is LayoutEdit.Toggle -> {
                val s = _ui.value
                val current = s.enabledRegions[edit.id] ?: return
                val on = !current
                _ui.update {
                    it.copy(
                        enabledRegions = it.enabledRegions + (edit.id to on),
                        // Ticking something never read queues it, even when the
                        // run finished long ago. Unticking drops the request.
                        queuedRegions = when {
                            on && (edit.id !in it.readRegions || edit.id in it.failedRegions) ->
                                it.queuedRegions + edit.id
                            !on -> it.queuedRegions - edit.id
                            else -> it.queuedRegions
                        },
                        // Re-reading a failure means it is no longer "already read".
                        readRegions =
                            if (on && edit.id in it.failedRegions) it.readRegions - edit.id
                            else it.readRegions,
                        failedRegions = if (on) it.failedRegions - edit.id else it.failedRegions,
                    )
                }
                if (on) wake.trySend(Unit)
            }

            is LayoutEdit.Bulk -> {
                val s = _ui.value
                val page = s.layoutPages.firstOrNull { it.pageIndex == edit.pageIndex } ?: return
                val threshold = settings.value.layoutThreshold
                val next = s.enabledRegions.toMutableMap()
                page.candidates.forEach { c ->
                    next[c.id] = when (edit.mode) {
                        SelectionMode.ALL -> true
                        SelectionMode.NONE -> false
                        SelectionMode.ABOVE_THRESHOLD -> c.score >= threshold
                    }
                }
                _ui.update { st ->
                    val queued = st.queuedRegions.toMutableSet()
                    page.candidates.forEach { c ->
                        val on = next[c.id] ?: false
                        if (on && c.id !in st.readRegions) queued += c.id
                        if (!on) queued -= c.id
                    }
                    val retry = st.failedRegions.intersect(page.candidates.map { it.id }.toSet())
                    st.copy(
                        enabledRegions = next,
                        queuedRegions = queued + retry,
                        readRegions = st.readRegions - retry,
                        failedRegions = st.failedRegions - retry,
                    )
                }
                wake.trySend(Unit)
            }

            is LayoutEdit.MoveRegion -> {
                _ui.update { st ->
                    val i = st.layoutPages.indexOfFirst { it.pageIndex == edit.pageIndex }
                    if (i < 0) return@update st
                    val p = st.layoutPages[i]
                    val moved = Reorder.move(p.candidates, edit.from, edit.to)
                    st.copy(layoutPages = st.layoutPages.toMutableList().also { it[i] = p.withCandidates(moved) })
                }
            }

            is LayoutEdit.MovePage -> {
                _ui.update { it.copy(layoutPages = Reorder.move(it.layoutPages, edit.from, edit.to)) }
            }

            is LayoutEdit.RemoveRegion -> {
                regionBlocks.remove(edit.id)
                _ui.update { st ->
                    val i = st.layoutPages.indexOfFirst { it.pageIndex == edit.pageIndex }
                    if (i < 0) return@update st
                    val p = st.layoutPages[i]
                    val kept = p.candidates.filterNot { it.id == edit.id }
                    st.copy(
                        layoutPages = st.layoutPages.toMutableList()
                            .also { it[i] = p.withCandidates(kept) },
                        enabledRegions = st.enabledRegions - edit.id,
                        queuedRegions = st.queuedRegions - edit.id,
                        readRegions = st.readRegions - edit.id,
                        failedRegions = st.failedRegions - edit.id,
                        regionSnippets = st.regionSnippets - edit.id,
                    )
                }
            }

            is LayoutEdit.SetType -> {
                // The label picks the task, the budget and the renderer, so the
                // old block is wrong for the new type: drop it and read again.
                regionBlocks.remove(edit.id)
                _ui.update { st ->
                    val i = st.layoutPages.indexOfFirst { it.pageIndex == edit.pageIndex }
                    if (i < 0) return@update st
                    val p = st.layoutPages[i]
                    val retyped = p.candidates.map {
                        if (it.id == edit.id) it.copy(label = edit.label) else it
                    }
                    val on = st.enabledRegions[edit.id] ?: false
                    st.copy(
                        layoutPages = st.layoutPages.toMutableList()
                            .also { it[i] = p.withCandidates(retyped) },
                        readRegions = st.readRegions - edit.id,
                        failedRegions = st.failedRegions - edit.id,
                        regionSnippets = st.regionSnippets - edit.id,
                        queuedRegions = if (on) st.queuedRegions + edit.id else st.queuedRegions,
                    )
                }
                wake.trySend(Unit)
            }

            is LayoutEdit.RemovePage -> {
                _ui.update { st ->
                    val page = st.layoutPages.firstOrNull { it.pageIndex == edit.pageIndex }
                    val ids = page?.candidates?.map { it.id }?.toSet() ?: emptySet()
                    st.copy(
                        layoutPages = st.layoutPages.filterNot { it.pageIndex == edit.pageIndex },
                        layoutPending = st.layoutPending - edit.pageIndex,
                        enabledRegions = st.enabledRegions - ids,
                        queuedRegions = st.queuedRegions - ids,
                        readRegions = st.readRegions - ids,
                        failedRegions = st.failedRegions - ids,
                        regionSnippets = st.regionSnippets - ids,
                    )
                }
                wake.trySend(Unit)
            }
        }
        rebuildMarkdown()
        refreshStats()
        // A queue that gained work while idle needs the pump to look again.
        val hasWork = _ui.value.queuedRegions.isNotEmpty() || _ui.value.layoutPending.isNotEmpty()
        if (hasWork && pump?.isActive == true) {
            _ui.update { if (!it.running) it.copy(running = true, status = "Queued…") else it }
            wake.trySend(Unit)
        }
    }

    // ------------------------------------------------------------ ui actions

    fun toggleRegion(id: Int) = requestEdit(LayoutEdit.Toggle(id))
    fun setRegionsOnPage(pageIndex: Int, mode: SelectionMode) = requestEdit(LayoutEdit.Bulk(pageIndex, mode))
    fun moveRegion(pageIndex: Int, from: Int, to: Int) = requestEdit(LayoutEdit.MoveRegion(pageIndex, from, to))
    fun movePage(from: Int, to: Int) = requestEdit(LayoutEdit.MovePage(from, to))
    fun removePage(pageIndex: Int) = requestEdit(LayoutEdit.RemovePage(pageIndex))
    fun removeRegion(pageIndex: Int, id: Int) = requestEdit(LayoutEdit.RemoveRegion(pageIndex, id))
    fun setRegionType(pageIndex: Int, id: Int, label: String) =
        requestEdit(LayoutEdit.SetType(pageIndex, id, label))

    /** Which page the layout tab shows. Survives reordering because it is an identity. */
    fun setLayoutPage(pageIndex: Int) { _ui.update { it.copy(selectedPage = pageIndex) } }

    fun setTab(tab: ResultTab) { _ui.update { it.copy(tab = tab) } }

    /**
     * Stops the work in flight but keeps the session, so a rectangle ticked
     * afterwards is still read. The engine resets its cancel flag on the next
     * recognize call.
     */
    fun cancelRun() {
        if (!_ui.value.running) return
        engine?.cancel()
        _ui.update {
            it.copy(
                running = false,
                status = "Cancelled",
                queuedRegions = emptySet(),
                layoutPending = emptyList(),
                notice = "Cancelled. Anything already recognised is kept.",
            )
        }
        wake.trySend(Unit)
    }

    fun requestExit() { _ui.update { it.copy(confirmExit = true) } }
    fun dismissExit() { _ui.update { it.copy(confirmExit = false) } }

    fun confirmExit() {
        endSession()
        _ui.update { it.copy(confirmExit = false, running = false) }
        navigate(Screen.HOME)
    }

    fun updateMarkdown(text: String) {
        _ui.update { it.copy(markdown = text, manualMarkdown = text, dirty = true) }
    }

    fun suggestedFileName(): String {
        val stamp = SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date())
        val base = _ui.value.sourceName.substringBeforeLast('.').ifBlank { "document" }
            .replace(Regex("[^A-Za-z0-9._-]"), "_").take(48)
        return "$base-$stamp.md"
    }

    fun exportMarkdown(): String {
        val state = _ui.value
        return if (settings.value.embedFigures) state.images.embed(state.markdown) else state.markdown
    }

    /**
     * Measures raw ggml multiply throughput, with no model and no image: this is
     * how "the pipeline is slow" is told apart from "ggml is slow on this device".
     */
    fun runSelfTest() {
        if (_ui.value.running) return
        viewModelScope.launch(Dispatchers.Default) {
            _ui.update { it.copy(status = "Measuring CPU throughput…") }
            try {
                val report = VlmBridge.nativeSelfTest(settings.value.threads)
                DiagLog.i("SelfTest", "\n" + report)
                _ui.update {
                    it.copy(
                        status = "Self-test done",
                        notice = "Throughput measured. Save the diagnostic log from Settings to share it.",
                    )
                }
            } catch (t: Throwable) {
                DiagLog.e("SelfTest", "self-test failed", t)
                _ui.update { it.copy(status = "Self-test failed", error = t.message ?: t.javaClass.simpleName) }
            }
        }
    }

    fun saveLogTo(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val bytes = DiagLog.exportTo(getApplication(), uri)
                _ui.update { it.copy(notice = "Saved ${bytes / 1024} kB of diagnostic log.") }
            } catch (t: Throwable) {
                _ui.update { it.copy(error = "Could not save the log: ${t.message}") }
            }
        }
    }

    fun saveTo(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val text = exportMarkdown()
                withContext(Dispatchers.IO) {
                    getApplication<Application>().contentResolver.openOutputStream(uri, "wt")?.use {
                        it.write(text.toByteArray(Charsets.UTF_8))
                    } ?: throw IllegalStateException("Could not open the destination file")
                }
                _ui.update {
                    it.copy(
                        dirty = false,
                        notice = "Saved ${text.length} characters" +
                            if (!_ui.value.images.isEmpty()) " with embedded figures" else "",
                    )
                }
            } catch (t: Throwable) {
                _ui.update { it.copy(error = "Save failed: ${t.message}") }
            }
        }
    }

    override fun onCleared() {
        endSession()
        wake.close()
        engine?.close()
        engine = null
        super.onCleared()
    }
}
