package org.cycloptics.app.ui

import android.graphics.BitmapFactory
import android.text.method.LinkMovementMethod
import android.widget.TextView
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import io.noties.markwon.Markwon
import io.noties.markwon.inlineparser.MarkwonInlineParserPlugin
import io.noties.markwon.ext.latex.JLatexMathPlugin
import io.noties.markwon.ext.strikethrough.StrikethroughPlugin
import io.noties.markwon.ext.tables.TablePlugin
import io.noties.markwon.ext.tasklist.TaskListPlugin
import org.cycloptics.app.markdown.DocumentImages
import org.cycloptics.app.markdown.InlineMath

/**
 * Renders Markdown with tables, task lists, strike-through and LaTeX.
 *
 * Figures are handled outside Markwon: block-level image lines are split out and
 * drawn by Compose, which keeps base64 payloads out of the text layout engine
 * and lets us honour both `images/...` references and pasted `data:` URIs.
 */
@Composable
fun MarkdownView(
    markdown: String,
    images: DocumentImages,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val textColor = MaterialTheme.colorScheme.onSurface
    val linkColor = MaterialTheme.colorScheme.primary
    val textSizePx = with(LocalDensity.current) { 16.sp.toPx() }

    val (markwon, latexEnabled) = remember(context, textColor, linkColor, textSizePx) {
        val builder = Markwon.builder(context)
            .usePlugin(TablePlugin.create(context))
            .usePlugin(StrikethroughPlugin.create())
            .usePlugin(TaskListPlugin.create(context))
            // Inline LaTeX nodes are parsed by this plugin, not by core Markwon;
            // JLatexMathPlugin requires it. See InlineMath for the $ -> $$ rewrite.
            .usePlugin(MarkwonInlineParserPlugin.create())
        // LaTeX is optional at runtime: a malformed formula must never take the
        // whole document view down with it.
        val latex = runCatching {
            builder.usePlugin(
                JLatexMathPlugin.create(textSizePx) { b ->
                    b.inlinesEnabled(true)
                    // Otherwise formulas render black regardless of the theme.
                    b.theme().textColor(textColor.toArgb())
                },
            )
        }.isSuccess
        builder.build() to latex
    }

    val blocks = remember(markdown) { splitBlocks(markdown) }

    Column(modifier) {
        blocks.forEach { block ->
            when (block) {
                is Block.Figure -> {
                    val bytes = images.get(block.ref) ?: DocumentImages.decodeDataUri(block.ref)
                    val bitmap = remember(block.ref, bytes) {
                        bytes?.let { runCatching { BitmapFactory.decodeByteArray(it, 0, it.size) }.getOrNull() }
                    }
                    if (bitmap != null) {
                        Box(
                            Modifier.fillMaxWidth().padding(vertical = 10.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Image(
                                bitmap = bitmap.asImageBitmap(),
                                contentDescription = block.alt.ifBlank { "Figure from the document" },
                                modifier = Modifier.fillMaxWidth(),
                                contentScale = ContentScale.FillWidth,
                            )
                        }
                    } else {
                        Text(
                            "[missing figure: ${block.ref}]",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(vertical = 6.dp),
                        )
                    }
                }

                is Block.Text -> {
                    if (block.body.isBlank()) return@forEach
                    AndroidView(
                        modifier = Modifier.fillMaxWidth(),
                        factory = { ctx ->
                            TextView(ctx).apply {
                                setTextColor(textColor.toArgb())
                                setLinkTextColor(linkColor.toArgb())
                                textSize = 16f
                                setLineSpacing(0f, 1.25f)
                                movementMethod = LinkMovementMethod.getInstance()
                                setTextIsSelectable(true)
                            }
                        },
                        update = { view ->
                            view.setTextColor(textColor.toArgb())
                            // Only rewrite when the renderer can actually draw it,
                            // or a failed plugin would leave literal $$ on screen.
                            val body = if (latexEnabled) InlineMath.toMarkwon(block.body) else block.body
                            markwon.setMarkdown(view, body)
                        },
                    )
                }
            }
        }
    }
}

private sealed interface Block {
    data class Text(val body: String) : Block
    data class Figure(val alt: String, val ref: String) : Block
}

private val figureLine = Regex("^!\\[([^\\]]*)\\]\\(([^)\\s]+)\\)\\s*$")

private fun splitBlocks(markdown: String): List<Block> {
    val out = ArrayList<Block>()
    val buffer = StringBuilder()
    markdown.lines().forEach { line ->
        val m = figureLine.matchEntire(line.trim())
        if (m != null) {
            if (buffer.isNotEmpty()) {
                out += Block.Text(buffer.toString())
                buffer.setLength(0)
            }
            out += Block.Figure(m.groupValues[1], m.groupValues[2])
        } else {
            buffer.append(line).append('\n')
        }
    }
    if (buffer.isNotEmpty()) out += Block.Text(buffer.toString())
    return out
}
