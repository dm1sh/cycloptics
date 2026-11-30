package org.cycloptics.app.markdown

/**
 * PaddleOCR-VL emits tables as **OTSL** (Optimized Table Structure Language), not
 * HTML. [HtmlTable] only understands `<table>`, so OTSL fell straight through into
 * the Markdown: a real device run produced
 *
 * ```
 * <fcel>CI passing<fcel>license<fcel>Apache-2.0 ... <nl><ecel><fcel>2.78T\nparameters ...
 * ```
 *
 * which is unreadable. This converts that token stream into a pipe table.
 *
 * Vocabulary (Lysak et al., "Optimized Table Tokenization for Table Structure
 * Recognition", arXiv:2305.03393; as used by Docling / SmolDocling):
 *
 *  | token  | meaning                                        |
 *  |--------|------------------------------------------------|
 *  | `fcel` | cell carrying content                          |
 *  | `ecel` | empty cell                                     |
 *  | `lcel` | left-looking: continues the cell to its left    |
 *  | `ucel` | up-looking: continues the cell above            |
 *  | `xcel` | 2-D span, continues both left and up            |
 *  | `nl`   | end of row                                     |
 *  | `ched` | column header cell (content-bearing)            |
 *  | `rhed` | row header cell (content-bearing)               |
 *  | `srow` | section row cell (content-bearing)              |
 *
 * Markdown pipe tables cannot express a span, so spans are flattened exactly as
 * [HtmlTable] does it: a horizontal continuation repeats the text it continues,
 * a vertical continuation is left empty so the text stays in its first row.
 * Nothing recognised is dropped.
 *
 * Three serialisation styles are accepted, because different exports of the same
 * model differ: open (`<fcel>text<fcel>`), self-closing (`<fcel/>`) and closed
 * (`<fcel>text</fcel>`), with an optional `<otsl>` wrapper.
 */
object OtslTable {

    private val tokenRe = Regex(
        "<(/?)(otsl|fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|nl)\\s*(/?)>",
        RegexOption.IGNORE_CASE,
    )

    /** Tags that occupy a grid position and carry text. */
    private val CONTENT = setOf("fcel", "ecel", "ched", "rhed", "srow")

    fun containsOtsl(text: String): Boolean =
        tokenRe.findAll(text).any { it.groupValues[2].lowercase() != "otsl" }

    /**
     * Converts an OTSL stream to a Markdown pipe table, or returns null when
     * [text] holds no OTSL tokens (so the caller can fall back to HTML or prose).
     */
    fun toMarkdown(text: String): String? {
        val matches = tokenRe.findAll(text).toList()
        if (matches.none { it.groupValues[2].lowercase() != "otsl" }) return null

        val rows = ArrayList<MutableList<String>>()
        var row = ArrayList<String>()
        // Text outside the token stream is kept rather than discarded: a model
        // sometimes prefixes a caption or trails a footnote.
        val leading = text.substring(0, matches.first().range.first).trim()
        val trailing = text.substring(matches.last().range.last + 1).trim()

        for ((i, m) in matches.withIndex()) {
            val closing = m.groupValues[1] == "/"
            val selfClosing = m.groupValues[3] == "/"
            val tag = m.groupValues[2].lowercase()
            if (closing || tag == "otsl") continue

            if (tag == "nl") {
                if (row.isNotEmpty()) rows.add(row)
                row = ArrayList()
                continue
            }

            val value = when {
                tag == "lcel" -> row.lastOrNull().orEmpty()
                tag == "ucel" || tag == "xcel" -> ""
                selfClosing || tag == "ecel" -> ""
                else -> {
                    val end = matches.getOrNull(i + 1)?.range?.first ?: text.length
                    cleanCell(text.substring(m.range.last + 1, end))
                }
            }
            row.add(value)
        }
        if (row.isNotEmpty()) rows.add(row)
        if (rows.isEmpty()) return null

        val width = rows.maxOf { it.size }
        if (width == 0) return null

        val sb = StringBuilder()
        if (leading.isNotEmpty()) sb.append(leading).append("\n\n")
        rows.forEachIndexed { index, r ->
            sb.append('|')
            for (c in 0 until width) {
                sb.append(' ').append(r.getOrNull(c).orEmpty().ifBlank { " " }).append(" |")
            }
            sb.append('\n')
            if (index == 0) {
                sb.append('|')
                repeat(width) { sb.append(" --- |") }
                sb.append('\n')
            }
        }
        if (trailing.isNotEmpty()) sb.append('\n').append(trailing).append('\n')
        return sb.toString().trimEnd()
    }

    private fun cleanCell(raw: String): String {
        var s = raw
        // The model writes an escaped "\n" for a line break inside a cell, and
        // sometimes a real one. Neither can survive inside a pipe-table row.
        s = s.replace("\\n", " ").replace("\r", " ").replace("\n", " ")
        s = s.replace(Regex("<br\\s*/?>", RegexOption.IGNORE_CASE), " ")
        s = HtmlTable.unescape(s)
        return s.replace("|", "\\|").replace(Regex("\\s+"), " ").trim()
    }
}
