package org.cycloptics.app.engine

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Diagnostic log that does not depend on logcat.
 *
 * Why this exists: the v1.0.6 device capture contained **zero** app lines and 161
 * `liblog: dropped=N` notices totalling 521 lost records. Once the native code was
 * optimised the encoder logged far faster than logd would accept, so the very
 * evidence needed to diagnose recognition was the thing being discarded. A file
 * we own has no such limit, and the user can hand it over with SAF.
 *
 * Both Kotlin and the JNI layer append to the same path. Each line is written
 * with a single append-mode write, which Linux keeps atomic for small buffers, so
 * the two writers interleave by line rather than corrupting each other. No lock
 * is shared across the language boundary and none is needed.
 *
 * Logging must never become the bottleneck it is meant to measure: writes are
 * unbuffered-but-small, failures are swallowed, and the file is capped with one
 * rotation so a long session cannot fill the disk.
 */
object DiagLog {

    private const val TAG = "DiagLog"
    private const val MAX_BYTES = 8L * 1024 * 1024
    private const val DIR = "logs"
    private const val NAME = "cycloptics.log"
    private const val PREV = "cycloptics.prev.log"

    private val lock = Any()
    private var out: FileOutputStream? = null
    private var written = 0L
    private var path: File? = null

    private val stamp = SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.US)

    /**
     * Opens the log and points the native layer at it. Safe to call more than
     * once; later calls are no-ops so an activity restart does not rotate.
     */
    fun start(context: Context) {
        synchronized(lock) {
            if (out != null) return
            try {
                val dir = File(context.filesDir, DIR).apply { mkdirs() }
                val file = File(dir, NAME)
                if (file.length() > MAX_BYTES) rotate(dir, file)
                written = file.length()
                out = FileOutputStream(file, true)
                path = file
                runCatching { VlmBridge.nativeSetLogFile(file.absolutePath) }
                write("I", TAG, "log opened: ${file.absolutePath} (${written} B already)")
            } catch (t: Throwable) {
                // Never let logging prevent the app from running.
                Log.w(TAG, "could not open a log file: ${t.message}")
            }
        }
    }

    private fun rotate(dir: File, file: File) {
        runCatching {
            val prev = File(dir, PREV)
            prev.delete()
            file.renameTo(prev)
        }
    }

    fun file(): File? = synchronized(lock) { path }

    fun previousFile(): File? = synchronized(lock) {
        path?.parentFile?.let { File(it, PREV).takeIf { f -> f.isFile } }
    }

    fun i(tag: String, message: String) { Log.i(tag, message); write("I", tag, message) }
    fun w(tag: String, message: String) { Log.w(tag, message); write("W", tag, message) }
    fun e(tag: String, message: String) { Log.e(tag, message); write("E", tag, message) }

    fun e(tag: String, message: String, t: Throwable) {
        Log.e(tag, message, t)
        write("E", tag, "$message: ${t.javaClass.simpleName}: ${t.message}")
    }

    private fun write(level: String, tag: String, message: String) {
        val line = "${stamp.format(Date())} $level $tag: $message\n"
        val bytes = line.toByteArray(Charsets.UTF_8)
        synchronized(lock) {
            val stream = out ?: return
            try {
                if (written + bytes.size > MAX_BYTES) {
                    // One rotation mid-session, then keep going in a fresh file.
                    stream.close()
                    val current = path ?: return
                    current.parentFile?.let { rotate(it, current) }
                    out = FileOutputStream(current, false)
                    written = 0
                }
                out?.write(bytes)
                written += bytes.size
            } catch (_: Throwable) {
                // A full disk must not take recognition down with it.
            }
        }
    }

    /** Copies the log (and its rotation, if any) somewhere the user chose. */
    fun exportTo(context: Context, dest: android.net.Uri): Long {
        val files = listOfNotNull(file(), previousFile()).filter { it.isFile }
        var total = 0L
        context.contentResolver.openOutputStream(dest, "wt")?.use { sink ->
            // Oldest first, so the rotation reads before the current file.
            for (f in files.sortedBy { it.lastModified() }) {
                sink.write("===== ${f.name} =====\n".toByteArray(Charsets.UTF_8))
                f.inputStream().use { src ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = src.read(buf)
                        if (n <= 0) break
                        sink.write(buf, 0, n)
                        total += n
                    }
                }
            }
        } ?: throw IllegalStateException("Could not open the destination file")
        return total
    }
}
