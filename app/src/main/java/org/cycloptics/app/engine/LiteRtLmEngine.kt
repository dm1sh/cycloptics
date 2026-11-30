package org.cycloptics.app.engine

import android.graphics.Bitmap
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.CancellationException
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * PaddleOCR-VL through LiteRT-LM, as an alternative to the llama.cpp path.
 *
 * One `.litertlm` bundle holds decoder, vision encoder, adapter and tokenizer, so
 * this replaces both GGUF files. Which backend it runs on is decided from the
 * bundle's own header — see [LiteRtLmPolicy] and [LiteRtLmHeader].
 *
 * Three rules drive the structure here, all of them learned from crashes other
 * people reported:
 *
 *  1. **One thread owns the engine.** LiteRT-LM is not thread-safe; every call
 *     into it happens on [executor].
 *  2. **Never close a conversation while native work is in flight.** Doing so
 *     segfaults inside `liblitertlm_jni.so`. Cancel with [Conversation.cancelProcess],
 *     then wait for `onDone`/`onError`, and only then close. Cancelling the
 *     surrounding coroutine does not stop native inference by itself.
 *  3. **Close exactly once.** A second `close()` throws, so ownership is tracked
 *     explicitly rather than left to `use {}` on a shared object.
 */
object LiteRtLmEngine {

    private const val TAG = "cycloptics.litertlm"

    /** How long to keep waiting for a terminal callback after cancelling. */
    private const val CANCEL_GRACE_MS = 15_000L

    class Session internal constructor(
        private val engine: Engine,
        private val executor: ExecutorService,
        private val maxOutputTokens: Int,
        private val deadlineMs: Long,
        val backendLabel: String,
    ) : Recognizer {

        @Volatile private var active: Conversation? = null
        @Volatile private var cancelRequested = false
        @Volatile private var closed = false

        /**
         * A fresh conversation per crop. PaddleOCR-VL is task-prompted and
         * stateless: carrying history between regions degrades recognition, so
         * nothing is reused but the engine itself.
         */
        override fun recognize(bitmap: Bitmap, task: String, maxTokens: Int): String {
            check(!closed) { "Session is closed" }
            cancelRequested = false

            val png = ByteArrayOutputStream(bitmap.width * bitmap.height / 4).also {
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
            }.toByteArray()
            val contents = Contents.of(Content.Text(task), Content.ImageBytes(png))
            val budget = if (maxTokens > 0) maxTokens else maxOutputTokens

            val done = CountDownLatch(1)
            val text = StringBuilder()
            var failure: Throwable? = null
            var conversation: Conversation? = null

            val started = System.currentTimeMillis()
            executor.submit {
                try {
                    val conv = engine.createConversation(
                        ConversationConfig(
                            // Greedy: OCR has one right answer, and sampling only
                            // adds ways to be wrong.
                            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                            maxOutputToken = budget,
                        ),
                    )
                    conversation = conv
                    active = conv
                    conv.sendMessageAsync(contents, object : MessageCallback {
                        override fun onMessage(message: Message) {
                            val piece = textOf(message)
                            if (piece.isNotEmpty()) synchronized(text) { text.append(piece) }
                        }

                        override fun onDone() { done.countDown() }

                        override fun onError(throwable: Throwable) {
                            failure = throwable
                            done.countDown()
                        }
                    })
                } catch (t: Throwable) {
                    failure = t
                    done.countDown()
                }
            }

            val deadline = started + deadlineMs
            var timedOut = false
            var abandoned = false
            while (!done.await(200, TimeUnit.MILLISECONDS)) {
                val expired = System.currentTimeMillis() > deadline
                if (cancelRequested || expired) {
                    timedOut = expired && !cancelRequested
                    // Repeat the request: a single cancel can be consumed by the
                    // prefill step and not reach decode.
                    runCatching { active?.cancelProcess() }
                    if (System.currentTimeMillis() > deadline + CANCEL_GRACE_MS ||
                        (cancelRequested && System.currentTimeMillis() > started + CANCEL_GRACE_MS)
                    ) {
                        abandoned = true
                        break
                    }
                }
            }

            val conv = conversation
            active = null
            if (conv != null && !abandoned) {
                // Safe now: the terminal callback has fired, so no native work is
                // running on this conversation.
                runCatching {
                    executor.submit { runCatching { conv.close() } }
                        .get(10, TimeUnit.SECONDS)
                }
            } else if (conv != null) {
                // Deliberately leaked. Closing here is the documented way to turn
                // a stall into a SIGSEGV, so the conversation is dropped instead.
                Log.w(TAG, "conversation did not stop; leaving it unclosed to avoid a native crash")
            }

            val elapsed = System.currentTimeMillis() - started
            val out = synchronized(text) { text.toString() }
            Log.i(TAG, "recognize task=$task in ${elapsed}ms, ${out.length} chars, backend=$backendLabel")

            failure?.let { throw asRecognizeError(it) }
            if (cancelRequested) throw CancellationException("(cancelled)")
            if (timedOut || abandoned) {
                throw VlmException(
                    "Reading this image took longer than ${deadlineMs / 1000}s and was stopped. " +
                        "Try a smaller part of the page, or switch the LiteRT-LM backend in Settings.",
                )
            }
            return out.trim()
        }

        override fun cancel() {
            cancelRequested = true
            // Called from the UI thread while recognize() blocks: cancelProcess is
            // the one LiteRT-LM entry point that is safe to use concurrently.
            runCatching { active?.cancelProcess() }
        }

        override fun close() {
            if (closed) return
            closed = true
            cancel()
            runCatching {
                executor.submit { runCatching { engine.close() } }.get(30, TimeUnit.SECONDS)
            }
            executor.shutdown()
        }

        private fun textOf(message: Message): String =
            message.contents.contents
                .filterIsInstance<Content.Text>()
                .joinToString("") { it.text }

        private fun asRecognizeError(t: Throwable): Throwable = when (t) {
            is CancellationException -> t
            is VlmException -> t
            else -> VlmException(t.message ?: t.javaClass.simpleName)
        }
    }

    private fun configFor(
        choice: LiteRtLmPolicy.Choice,
        modelPath: String,
        threads: Int,
        maxNumTokens: Int,
        cacheDir: File,
    ): EngineConfig {
        val backend: Backend = when (choice) {
            LiteRtLmPolicy.Choice.CPU -> Backend.CPU(threadCount = threads)
            LiteRtLmPolicy.Choice.GPU -> Backend.GPU()
        }
        return EngineConfig(
            modelPath = modelPath,
            backend = backend,
            // Vision follows the decoder so both halves share one delegate and one
            // weight cache. Leaving visionBackend null disables image input.
            visionBackend = backend,
            maxNumTokens = maxNumTokens,
            maxNumImages = 1,
            cacheDir = cacheDir.absolutePath,
        )
    }

    /**
     * Loads the bundle from a path we own (see ModelFiles). Blocking; call from a
     * worker. [cacheDir] must be writable: LiteRT-LM puts compiled weight caches
     * beside the model, hundreds of megabytes of them.
     */
    fun open(
        modelPath: String,
        variant: LiteRtLmHeader.Variant,
        preference: LiteRtLmPolicy.Preference,
        threads: Int,
        maxNumTokens: Int,
        maxOutputTokens: Int,
        deadlineMs: Long,
        cacheDir: File,
    ): Session {
        val choice = LiteRtLmPolicy.resolve(variant, preference)
        Log.i(TAG, "open: ${LiteRtLmPolicy.explain(variant, preference)}")

        cacheDir.mkdirs()
        val executor: ExecutorService = Executors.newSingleThreadExecutor { r ->
            Thread(r, "litert-lm").apply { isDaemon = true }
        }

        // GPU init genuinely fails on some SoCs (vendor OpenCL rejects the
        // generated kernels), so a GPU choice that cannot initialise retries on
        // CPU rather than leaving the user with an unusable model. The fallback is
        // logged and shown, never silent.
        val attempts = if (choice.useGpu) {
            listOf(LiteRtLmPolicy.Choice.GPU, LiteRtLmPolicy.Choice.CPU)
        } else {
            listOf(LiteRtLmPolicy.Choice.CPU)
        }
        var lastFailure: Throwable? = null
        for ((index, attempt) in attempts.withIndex()) {
            val started = System.currentTimeMillis()
            try {
                val engine = executor.submit<Engine> {
                    Engine(configFor(attempt, modelPath, threads, maxNumTokens, cacheDir))
                        .also { it.initialize() }
                }.get()
                val label = if (index == 0) attempt.label else "${attempt.label} (GPU fallback)"
                Log.i(TAG, "initialized in ${System.currentTimeMillis() - started}ms on $label")
                return Session(engine, executor, maxOutputTokens, deadlineMs, label)
            } catch (t: Throwable) {
                val cause = t.cause ?: t
                lastFailure = cause
                Log.w(TAG, "init on ${attempt.label} failed: ${cause.message ?: cause.javaClass.simpleName}")
            }
        }
        executor.shutdown()
        throw VlmException(
            "Could not load the LiteRT-LM bundle: " +
                (lastFailure?.message ?: lastFailure?.javaClass?.simpleName ?: "unknown error"),
        )
    }
}
