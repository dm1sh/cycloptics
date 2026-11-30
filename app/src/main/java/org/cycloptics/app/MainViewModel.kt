package org.cycloptics.app

import android.app.Application
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.cycloptics.app.data.AppSettings
import org.cycloptics.app.data.ModelSet
import org.cycloptics.app.data.ModelStore
import org.cycloptics.app.data.SettingsRepository
import org.cycloptics.app.engine.DiagLog
import org.cycloptics.app.engine.LayoutPage
import org.cycloptics.app.engine.MarkdownAssembly
import org.cycloptics.app.engine.OcrEngine
import org.cycloptics.app.engine.RegionSelection
import org.cycloptics.app.engine.VlmBridge
import org.cycloptics.app.input.PageSource
import org.cycloptics.app.input.PageSources
import org.cycloptics.app.markdown.DocumentImages
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

enum class Screen { HOME, MODELS, RESULT, SETTINGS, ABOUT }

/** Tabs on the result page. Layout comes first: it is the queue, not a report. */
enum class ResultTab { LAYOUT, RENDERED, MARKDOWN }

data class UiState(
    val screen: Screen = Screen.HOME,
    val running: Boolean = false,
    val status: String = "",
    val pageDone: Int = 0,
    val pageCount: Int = 0,
    val regionDone: Int = 0,
    val regionCount: Int = 0,
    val markdown: String = "",
    val images: DocumentImages = DocumentImages(),
    val tab: ResultTab = ResultTab.LAYOUT,
    val dirty: Boolean = false,
    val error: String? = null,
    val notice: String? = null,
    val stats: String = "",
    val sourceName: String = "",
    val engineLoaded: Boolean = false,
    /** One entry per page, in order, each holding every detected rectangle. */
    val layoutPages: List<LayoutPage> = emptyList(),
    /** Which page the layout tab is showing. */
    val layoutPageIndex: Int = 0,
    /** Region id -> queued for reading and included in the Markdown. */
    val enabledRegions: Map<Int, Boolean> = emptyMap(),
    /** Regions that have already been read, so the tab can show read vs queued. */
    val readRegions: Set<Int> = emptySet(),
    /** Leaving the result page asks first; see requestExit. */
    val confirmExit: Boolean = false,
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
    private var job: Job? = null
    // Bumped on every launch and on cancel, so a cancelled coroutine that is
    // still unwinding cannot overwrite the state of a newer run.
    private var runEpoch = 0
    private var pendingCameraUri: Uri? = null

    /**
     * Per-region Markdown, keyed by region id. Keeping the blocks rather than a
     * finished string is what lets a toggle remove text that was already read and
     * put it back without reading the image again.
     */
    private val regionBlocks = ConcurrentHashMap<Int, String>()

    /** Total pages in the current run, for the page markers. */
    private var runPageCount = 0

    /**
     * Read by the engine at the moment it reaches a region. Backed by the UI
     * state so there is a single source of truth; StateFlow reads are safe from
     * the worker thread.
     */
    private val selection = RegionSelection { id -> _ui.value.enabledRegions[id] ?: false }

    fun navigate(screen: Screen) { _ui.value = _ui.value.copy(screen = screen, error = null) }

    fun consumeNotice() { _ui.value = _ui.value.copy(notice = null) }
    fun consumeError() { _ui.value = _ui.value.copy(error = null) }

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
        _ui.value = _ui.value.copy(engineLoaded = false)
        e.cancel()
        viewModelScope.launch(Dispatchers.IO) { runCatching { e.close() } }
    }

    /**
     * Drops the working copies of the models. The engine has to go first: it
     * holds mmap'd handles into those files, so the delete waits for the close.
     */
    fun clearPreparedModels() {
        val e = engine
        engine = null
        _ui.value = _ui.value.copy(engineLoaded = false)
        e?.cancel()
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { e?.close() }
            val freed = org.cycloptics.app.data.ModelFiles.clear(getApplication())
            cachedModelBytes.value = 0L
            _ui.value = _ui.value.copy(
                notice = if (freed > 0) "Freed ${freed / (1024 * 1024)} MB of prepared model copies."
                         else "Nothing to clear.",
            )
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
        launchJob { PageSources.images(getApplication(), uris, label) }
    }

    fun startDocument(uri: Uri) {
        val label = displayName(uri)
        launchJob { PageSources.document(getApplication(), uri, label) }
    }

    /**
     * Entry point for ACTION_SEND / ACTION_VIEW.
     *
     * Dispatches on content, not on the MIME type the sending app supplied:
     * DjVu in particular is often labelled application/octet-stream or nothing at
     * all, and trusting that label would reject a file we can perfectly well read.
     */
    fun startShared(uris: List<Uri>) {
        if (uris.isEmpty()) return
        if (uris.size > 1) {
            startImages(uris, "${uris.size} shared images")
            return
        }
        val uri = uris[0]
        val name = displayName(uri)
        DiagLog.i("MainViewModel", "shared: $name type=${runCatching { getApplication<Application>().contentResolver.getType(uri) }.getOrNull()}")
        if (looksLikeDocument(uri)) {
            startDocument(uri)
            return
        }
        if (looksLikeImage(uri)) {
            startImages(listOf(uri), name)
            return
        }
        // Unknown: hand it to the document path, which sniffs again and reports a
        // clear "PDF and DjVu" error rather than a decoder stack trace.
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

    private fun launchJob(makeSource: () -> PageSource) {
        if (_ui.value.running) {
            // A share arriving mid-run would otherwise be dropped in silence.
            _ui.value = _ui.value.copy(
                notice = "Already recognising a document. Cancel it first, or wait for it to finish.",
            )
            return
        }
        val modelSet = models.value
        if (!modelSet.isComplete) {
            _ui.value = _ui.value.copy(
                screen = Screen.MODELS,
                notice = if (modelSet.usesLiteRtLm) {
                    "Select the layout model and the LiteRT-LM bundle before running OCR."
                } else {
                    "Select the layout model and a recognizer before running OCR."
                },
            )
            return
        }

        regionBlocks.clear()
        runPageCount = 0
        val images = DocumentImages()
        _ui.value = _ui.value.copy(
            screen = Screen.RESULT,
            running = true,
            status = "Preparing…",
            pageDone = 0, pageCount = 0, regionDone = 0, regionCount = 0,
            markdown = "", images = images,
            tab = ResultTab.LAYOUT, dirty = false, error = null, stats = "",
            layoutPages = emptyList(), layoutPageIndex = 0, enabledRegions = emptyMap(),
            readRegions = emptySet(), confirmExit = false,
        )

        val epoch = ++runEpoch
        job = viewModelScope.launch(Dispatchers.Default) {
            var source: PageSource? = null
            val started = System.currentTimeMillis()
            try {
                source = makeSource()
                val total = source.pageCount
                if (total <= 0) throw IllegalStateException("The document has no pages.")
                runPageCount = total
                _ui.value = _ui.value.copy(pageCount = total, sourceName = source.displayName)

                val cfg = settings.value
                val e = engine ?: OcrEngine(getApplication(), modelSet, cfg).also { engine = it }
                e.ensureLoaded { s -> _ui.value = _ui.value.copy(status = s) }
                _ui.value = _ui.value.copy(engineLoaded = true)

                var regionTotal = 0
                var fallbacks = 0
                var failedTotal = 0
                var firstFailure: String? = null
                for (p in 0 until total) {
                    _ui.value = _ui.value.copy(
                        pageDone = p,
                        status = "Rendering page ${p + 1} of $total…",
                        layoutPageIndex = p,
                    )
                    val bitmap = source.render(p, cfg.maxPageEdge)

                    // Layout first, published before any reading, so the queue is
                    // visible and editable from the outset.
                    _ui.value = _ui.value.copy(status = "Analysing layout…")
                    val lp = e.analyzeLayout(bitmap, p)
                    _ui.value = _ui.value.copy(
                        layoutPages = _ui.value.layoutPages + lp,
                        enabledRegions = _ui.value.enabledRegions +
                            lp.candidates.associate { it.id to it.enabled },
                    )

                    val outcome = e.recognizeRegions(
                        page = bitmap,
                        layoutPage = lp,
                        selection = selection,
                        images = images,
                        onStatus = { s -> _ui.value = _ui.value.copy(status = s) },
                        onRegionProgress = { done, count ->
                            _ui.value = _ui.value.copy(regionDone = done, regionCount = count)
                        },
                        onRegionResult = { id, block ->
                            // Publish as we go: a cancel or a crash mid-page must
                            // not discard the regions that already succeeded.
                            regionBlocks[id] = block
                            _ui.value = _ui.value.copy(readRegions = _ui.value.readRegions + id)
                            rebuildMarkdown()
                        },
                    )
                    bitmap.recycle()
                    regionTotal += outcome.regionCount
                    failedTotal += outcome.failedRegions
                    if (firstFailure == null) firstFailure = outcome.firstFailure
                    if (outcome.usedFallback) fallbacks++
                    _ui.value = _ui.value.copy(pageDone = p + 1)
                    rebuildMarkdown()
                }

                val secs = (System.currentTimeMillis() - started) / 1000.0
                if (epoch != runEpoch) return@launch
                rebuildMarkdown()
                val produced = _ui.value.markdown.trim()
                // An empty document with no explanation is the worst outcome: the
                // user cannot tell a failure from a blank page. Say what happened
                // and where the evidence is.
                val allOff = _ui.value.enabledRegions.isNotEmpty() &&
                    _ui.value.enabledRegions.values.none { it }
                val emptyReason = if (produced.isEmpty()) {
                    buildString {
                        append("Nothing was recognised. ")
                        when {
                            allOff -> append(
                                "Every region is switched off in the Layout tab. " +
                                    "Switch some on to read them.",
                            )
                            failedTotal > 0 -> {
                                append("$failedTotal of $regionTotal regions failed")
                                firstFailure?.let { append(": ").append(it) }
                                append(". ")
                            }
                            regionTotal == 0 -> append("No text regions were found on the page. ")
                            else -> append("Every region came back empty. ")
                        }
                        if (!allOff) {
                            append("Save the diagnostic log from Settings and share it for analysis.")
                        }
                    }
                } else null
                if (emptyReason != null) DiagLog.w("MainViewModel", emptyReason)
                _ui.value = _ui.value.copy(
                    running = false,
                    status = if (emptyReason != null) "Nothing recognised" else "Done",
                    error = emptyReason,
                    stats = buildString {
                        append("$total page${if (total == 1) "" else "s"} · $regionTotal regions · ")
                        append(String.format(Locale.US, "%.1f s", secs))
                        if (secs > 0) append(String.format(Locale.US, " · %.2f s/page", secs / total))
                        if (fallbacks > 0) append(" · $fallbacks whole-page fallback")
                    },
                )
                if (!cfg.keepModelLoaded) releaseEngine()
            } catch (_: CancellationException) {
                if (epoch == runEpoch) {
                    val kept = _ui.value.markdown.isNotBlank()
                    _ui.value = _ui.value.copy(
                        running = false,
                        status = "Cancelled",
                        notice = if (kept) {
                            "Cancelled. Everything already recognised is kept."
                        } else {
                            "Run cancelled before any text was read."
                        },
                    )
                }
            } catch (t: Throwable) {
                if (epoch == runEpoch) {
                    _ui.value = _ui.value.copy(
                        running = false,
                        status = "Failed",
                        error = t.message ?: t.javaClass.simpleName,
                    )
                }
            } finally {
                runCatching { source?.close() }
            }
        }
    }

    /**
     * Rebuilds the document from the per-region blocks and the live selection.
     *
     * A hand-edited Markdown is deliberately replaced by this: the Layout tab is
     * the source of truth for what the document contains, so a toggle has to win.
     * The user is told rather than left to discover it.
     */
    private fun rebuildMarkdown(notifyIfDirty: Boolean = false) {
        val s = _ui.value
        val text = MarkdownAssembly.document(
            pages = s.layoutPages,
            blocks = regionBlocks.toMap(),
            enabled = s.enabledRegions,
            multiPage = runPageCount > 1,
        )
        _ui.value = _ui.value.copy(
            markdown = text,
            dirty = false,
            notice = if (notifyIfDirty && s.dirty) {
                "Markdown rebuilt from the selected regions; manual edits were replaced."
            } else {
                s.notice
            },
        )
    }

    /** Queue or unqueue one rectangle, and include or drop its text. */
    fun toggleRegion(id: Int) {
        val current = _ui.value.enabledRegions[id] ?: return
        _ui.value = _ui.value.copy(enabledRegions = _ui.value.enabledRegions + (id to !current))
        rebuildMarkdown(notifyIfDirty = true)
    }

    /** Bulk selection on the page the layout tab is showing. */
    fun setRegionsOnPage(pageIndex: Int, mode: SelectionMode) {
        val page = _ui.value.layoutPages.getOrNull(pageIndex) ?: return
        val threshold = settings.value.layoutThreshold
        val next = _ui.value.enabledRegions.toMutableMap()
        page.candidates.forEach { c ->
            next[c.id] = when (mode) {
                SelectionMode.ALL -> true
                SelectionMode.NONE -> false
                SelectionMode.ABOVE_THRESHOLD -> c.score >= threshold
            }
        }
        _ui.value = _ui.value.copy(enabledRegions = next)
        rebuildMarkdown(notifyIfDirty = true)
    }

    fun setLayoutPage(index: Int) {
        if (index in _ui.value.layoutPages.indices) {
            _ui.value = _ui.value.copy(layoutPageIndex = index)
        }
    }

    fun cancelRun() {
        if (!_ui.value.running) return
        // Signal the engine and update the UI straight away. The native call may
        // still be inside the vision encoder, which has no abort hook, so waiting
        // for it to return would make the button look dead.
        runEpoch++
        engine?.cancel()
        job?.cancel()
        job = null
        _ui.value = _ui.value.copy(
            running = false,
            status = "Cancelled",
            notice = "Cancelled. Anything already recognised is kept.",
        )
    }

    fun setTab(tab: ResultTab) { _ui.value = _ui.value.copy(tab = tab) }

    /**
     * Leaving the result page throws away the recognised document, so it asks
     * first. Both the toolbar arrow and the system back gesture come through here.
     */
    fun requestExit() { _ui.value = _ui.value.copy(confirmExit = true) }

    fun dismissExit() { _ui.value = _ui.value.copy(confirmExit = false) }

    fun confirmExit() {
        if (_ui.value.running) cancelRun()
        _ui.value = _ui.value.copy(confirmExit = false)
        navigate(Screen.HOME)
    }

    fun updateMarkdown(text: String) {
        _ui.value = _ui.value.copy(markdown = text, dirty = true)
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
     * Measures raw ggml multiply throughput, with no model and no image. This is
     * how we tell "the pipeline is slow" apart from "ggml is slow on this device",
     * which the encoder timings alone cannot distinguish.
     */
    fun runSelfTest() {
        if (_ui.value.running) return
        viewModelScope.launch(Dispatchers.Default) {
            _ui.value = _ui.value.copy(status = "Measuring CPU throughput…")
            try {
                val report = VlmBridge.nativeSelfTest(settings.value.threads)
                DiagLog.i("SelfTest", "\n" + report)
                _ui.value = _ui.value.copy(
                    status = "Self-test done",
                    notice = "Throughput measured. Save the diagnostic log from Settings to share it.",
                )
            } catch (t: Throwable) {
                DiagLog.e("SelfTest", "self-test failed", t)
                _ui.value = _ui.value.copy(status = "Self-test failed", error = t.message ?: t.javaClass.simpleName)
            }
        }
    }

    /** Writes the diagnostic log where the user chose. See DiagLog for why. */
    fun saveLogTo(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val bytes = DiagLog.exportTo(getApplication(), uri)
                _ui.value = _ui.value.copy(
                    notice = "Saved ${bytes / 1024} kB of diagnostic log.",
                )
            } catch (t: Throwable) {
                _ui.value = _ui.value.copy(error = "Could not save the log: ${t.message}")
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
                _ui.value = _ui.value.copy(
                    dirty = false,
                    notice = "Saved ${text.length} characters" +
                        if (!_ui.value.images.isEmpty()) " with embedded figures" else "",
                )
            } catch (t: Throwable) {
                _ui.value = _ui.value.copy(error = "Save failed: ${t.message}")
            }
        }
    }

    override fun onCleared() {
        engine?.close()
        engine = null
        super.onCleared()
    }
}

enum class SelectionMode { ALL, NONE, ABOVE_THRESHOLD }
