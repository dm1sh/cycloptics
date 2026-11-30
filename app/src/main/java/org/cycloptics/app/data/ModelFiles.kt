package org.cycloptics.app.data

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.io.IOException
import java.security.MessageDigest

/**
 * Makes SAF-picked models readable by the native loaders.
 *
 * Both native engines take a *path*, not a descriptor: ONNX Runtime opens the
 * graph with its own file API and llama.cpp calls `fopen`. Handing them
 * `/proc/self/fd/<n>` looks like it should work and does not: that magic symlink
 * resolves to the underlying file, so `open()` re-checks permissions against the
 * real inode. A SAF grant gives us a descriptor, not path access, so the reopen
 * fails with EACCES -- surfaced by ORT as
 * "Load model from /proc/self/fd/128 failed: system error number 13".
 *
 * The only reliable fix is to copy the bytes somewhere we own and pass that
 * path. The copy is local, one-time per file, and reused afterwards; it is keyed
 * by URI + size so re-picking the same document does not copy twice. Nothing is
 * downloaded -- the app has no INTERNET permission at all.
 */
object ModelFiles {

    private const val DIR = "models"

    class InsufficientSpace(needed: Long, available: Long) : IOException(
        "Not enough free space to prepare the model: need " +
            "${needed / (1024 * 1024)} MB, have ${available / (1024 * 1024)} MB free. " +
            "Free some space, or clear the prepared copies in Settings.",
    )

    private fun dir(context: Context): File =
        File(context.cacheDir, DIR).apply { mkdirs() }

    private fun key(entry: ModelEntry): String {
        val md = MessageDigest.getInstance("SHA-256")
        md.update(entry.uri.toByteArray())
        md.update(entry.sizeBytes.toString().toByteArray())
        return md.digest().take(8).joinToString("") { "%02x".format(it) }
    }

    /** Deterministic destination for a given pick, so repeat loads reuse it. */
    fun target(context: Context, slot: ModelSlot, entry: ModelEntry): File {
        val ext = when (slot) {
            ModelSlot.LAYOUT -> "onnx"
            ModelSlot.LITERTLM -> "litertlm"
            else -> "gguf"
        }
        return File(dir(context), "${slot.name.lowercase()}-${key(entry)}.$ext")
    }

    /**
     * Copies the document into our cache unless an identical copy is already
     * there. [onProgress] receives (bytesCopied, totalBytes); totalBytes is 0
     * when the provider does not report a size.
     */
    suspend fun stage(
        context: Context,
        slot: ModelSlot,
        entry: ModelEntry,
        onProgress: (Long, Long) -> Unit,
    ): File {
        val out = target(context, slot, entry)
        val expected = entry.sizeBytes
        if (out.exists() && expected > 0 && out.length() == expected) return out

        val resolver = context.contentResolver
        val uri = Uri.parse(entry.uri)

        // Ask the provider for the size when the stored entry has none.
        var total = expected
        if (total <= 0) {
            runCatching {
                resolver.query(uri, null, null, null, null)?.use { c ->
                    val i = c.getColumnIndex(android.provider.OpenableColumns.SIZE)
                    if (i >= 0 && c.moveToFirst() && !c.isNull(i)) total = c.getLong(i)
                }
            }
        }

        val free = dir(context).usableSpace
        if (total > 0 && free < total + 64L * 1024 * 1024) {
            throw InsufficientSpace(total, free)
        }

        val tmp = File(out.parentFile, out.name + ".part")
        runCatching { tmp.delete() }
        var copied = 0L
        try {
            val input = resolver.openInputStream(uri)
                ?: throw IOException("Lost access to ${entry.displayName}. Re-select it in Models.")
            input.use { src ->
                tmp.outputStream().use { dst ->
                    val buf = ByteArray(1 shl 20)
                    onProgress(0L, total)
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val n = src.read(buf)
                        if (n < 0) break
                        dst.write(buf, 0, n)
                        copied += n
                        onProgress(copied, total)
                    }
                    dst.flush()
                }
            }
            if (total > 0 && copied != total) {
                throw IOException(
                    "${entry.displayName} was truncated while copying " +
                        "($copied of $total bytes). Re-select the file.",
                )
            }
            if (!tmp.renameTo(out)) {
                // Rename can fail if a stale file is in the way; replace it.
                out.delete()
                if (!tmp.renameTo(out)) throw IOException("Could not finish preparing ${entry.displayName}.")
            }
            return out
        } catch (t: Throwable) {
            runCatching { tmp.delete() }
            throw t
        }
    }

    /**
     * LiteRT-LM writes compiled weight caches next to the model — hundreds of
     * megabytes for the CPU path — so they count as prepared copies too and are
     * reclaimed by the same action.
     */
    private fun liteRtCacheDir(context: Context): File = File(context.cacheDir, "litertlm")

    private fun bytesIn(dir: File): Long =
        dir.listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L

    fun cachedBytes(context: Context): Long =
        bytesIn(dir(context)) + bytesIn(liteRtCacheDir(context))

    /** Frees the prepared copies. The user's original files are untouched. */
    fun clear(context: Context): Long {
        val before = cachedBytes(context)
        dir(context).listFiles()?.forEach { runCatching { it.delete() } }
        liteRtCacheDir(context).listFiles()?.forEach { runCatching { it.delete() } }
        return before
    }
}
