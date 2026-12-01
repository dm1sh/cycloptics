package org.cycloptics.app.markdown

/**
 * Single-dollar inline maths, which Markwon does not parse on its own.
 *
 * Markwon's LaTeX extension uses `$$…$$` for **inline** nodes (and `$$` on its own
 * lines for blocks); a lone `$…$` is left as literal text. PaddleOCR-VL emits
 * `$…$` for inline formulas, so those have to be rewritten before the renderer
 * sees them. See https://noties.io/Markwon/docs/v4/ext-latex/ — inline nodes also
 * require MarkwonInlineParserPlugin and `inlinesEnabled(true)`.
 *
 * The rewrite is deliberately conservative. A document can legitimately contain
 * "costs $5 and $10", and turning that into a formula would be worse than not
 * rendering maths at all, so a span is only converted when it looks like maths.
 *
 * Pure Kotlin so the rules can be tested on the host.
 */
object InlineMath {

    /**
     * Rewrites `$…$` to Markwon's `$$…$$`, leaving existing maths, code and
     * escaped dollars exactly as they were.
     */
    fun toMarkwon(text: String): String {
        if (text.indexOf('$') < 0) return text
        val (shielded, saved) = protect(text)
        val converted = SINGLE.replace(shielded) { m ->
            val inner = m.groupValues[1]
            if (looksLikeMath(inner)) "\$\$$inner\$\$" else m.value
        }
        return restore(converted, saved)
    }

    /**
     * Whether a span is maths rather than money or prose.
     *
     * A LaTeX command, subscript, superscript or brace is decisive. Otherwise the
     * span must be short, contain a letter, and either have no spaces (a symbol
     * like `x`) or carry an operator (a relation like `E = mc2`). Pure numbers are
     * money and never maths.
     */
    fun looksLikeMath(raw: String): Boolean {
        val t = raw.trim()
        if (t.isEmpty()) return false
        if (t.any { it == '\\' || it == '^' || it == '_' || it == '{' || it == '}' }) return true
        if (MONEY.matches(t)) return false
        if (t.length > 24) return false
        if (!t.any { it.isLetter() }) return false
        if (!t.contains(' ')) return true
        return t.any { it == '+' || it == '-' || it == '*' || it == '/' || it == '=' || it == '<' || it == '>' }
    }

    private val SINGLE = Regex("\\$([^$\n]+)\\$")
    private val MONEY = Regex("[0-9]+(?:[.,][0-9]+)*")
    private val PLACEHOLDER = Regex("\u0000M([0-9]+)\u0000")

    /**
     * Replaces the regions that must not be rewritten with opaque tokens: fenced
     * code, inline code, existing `$$…$$` maths, and `\$`. Without this a dollar
     * inside a code sample would be mangled, and an existing block formula would
     * be matched again as two single-dollar spans.
     */
    private fun protect(text: String): Pair<String, List<String>> {
        val out = StringBuilder(text.length)
        val saved = ArrayList<String>()
        fun stash(s: String) {
            out.append('\u0000').append('M').append(saved.size).append('\u0000')
            saved += s
        }
        var i = 0
        while (i < text.length) {
            when {
                text.startsWith("```", i) -> {
                    val end = text.indexOf("```", i + 3)
                    val stop = if (end < 0) text.length else end + 3
                    stash(text.substring(i, stop)); i = stop
                }
                text.startsWith("\$\$", i) -> {
                    val end = text.indexOf("\$\$", i + 2)
                    val stop = if (end < 0) text.length else end + 2
                    stash(text.substring(i, stop)); i = stop
                }
                text[i] == '\\' && i + 1 < text.length && text[i + 1] == '$' -> {
                    stash("\\$"); i += 2
                }
                text[i] == '`' -> {
                    val end = text.indexOf('`', i + 1)
                    val stop = if (end < 0) text.length else end + 1
                    stash(text.substring(i, stop)); i = stop
                }
                else -> { out.append(text[i]); i++ }
            }
        }
        return out.toString() to saved
    }

    private fun restore(text: String, saved: List<String>): String =
        PLACEHOLDER.replace(text) { m ->
            val i = m.groupValues[1].toIntOrNull() ?: return@replace m.value
            saved.getOrElse(i) { m.value }
        }
}
