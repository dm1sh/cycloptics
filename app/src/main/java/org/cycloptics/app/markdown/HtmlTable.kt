package org.cycloptics.app.markdown

/**
 * PaddleOCR-VL emits tables as HTML, including `colspan` / `rowspan` for merged
 * cells. Markdown pipe tables cannot express a span, so we flatten:
 *
 *  - colspan  -> the cell text is repeated across the spanned columns
 *  - rowspan  -> the text stays in the first row, continuation cells are empty
 *
 * That keeps every recognised character in the output (nothing is silently
 * dropped) while producing a table that renders everywhere. The original HTML
 * is preserved in the region log for anyone who needs the exact structure.
 */
object HtmlTable {

    private val tableRe = Regex("<table[^>]*>(.*?)</table>", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    private val rowRe = Regex("<tr[^>]*>(.*?)</tr>", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    private val cellRe = Regex("<t([dh])([^>]*)>(.*?)</t\\1>", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    private val attrRe = Regex("(colspan|rowspan)\\s*=\\s*[\"']?(\\d+)", RegexOption.IGNORE_CASE)
    private val tagRe = Regex("<[^>]+>")

    fun containsTable(text: String): Boolean =
        text.contains("<table", ignoreCase = true)

    /** Converts the first HTML table in [text]; returns null if there is none. */
    fun toMarkdown(text: String): String? {
        val body = tableRe.find(text)?.groupValues?.get(1) ?: return null
        val rows = rowRe.findAll(body).map { it.groupValues[1] }.toList()
        if (rows.isEmpty()) return null

        val grid = ArrayList<MutableList<String?>>()
        val pending = HashMap<Pair<Int, Int>, String>() // (row,col) -> text carried by a rowspan

        fun ensureRow(r: Int): MutableList<String?> {
            while (grid.size <= r) grid.add(ArrayList())
            return grid[r]
        }

        fun put(r: Int, c: Int, value: String?) {
            val row = ensureRow(r)
            while (row.size <= c) row.add(null)
            if (row[c] == null) row[c] = value
        }

        rows.forEachIndexed { r, rowHtml ->
            var c = 0
            for (m in cellRe.findAll(rowHtml)) {
                while (pending.containsKey(r to c) || ensureRow(r).getOrNull(c) != null) c++
                val attrs = m.groupValues[2]
                var colspan = 1
                var rowspan = 1
                for (a in attrRe.findAll(attrs)) {
                    val v = a.groupValues[2].toIntOrNull() ?: 1
                    if (a.groupValues[1].equals("colspan", true)) colspan = v.coerceIn(1, 64)
                    else rowspan = v.coerceIn(1, 256)
                }
                val content = cleanCell(m.groupValues[3])
                for (k in 0 until colspan) {
                    put(r, c + k, content)
                    for (rr in 1 until rowspan) {
                        ensureRow(r + rr)
                        put(r + rr, c + k, "")
                        pending[r + rr to (c + k)] = ""
                    }
                }
                c += colspan
            }
        }

        if (grid.isEmpty()) return null
        val width = grid.maxOf { it.size }
        if (width == 0) return null

        val sb = StringBuilder()
        grid.forEachIndexed { index, row ->
            sb.append('|')
            for (c in 0 until width) {
                sb.append(' ').append(row.getOrNull(c).orEmpty().ifBlank { " " }).append(" |")
            }
            sb.append('\n')
            if (index == 0) {
                sb.append('|')
                repeat(width) { sb.append(" --- |") }
                sb.append('\n')
            }
        }
        return sb.toString().trimEnd()
    }

    private fun cleanCell(html: String): String {
        var s = html.replace(Regex("<br\\s*/?>", RegexOption.IGNORE_CASE), " ")
        s = tagRe.replace(s, "")
        s = unescape(s)
        return s.replace("|", "\\|").replace(Regex("\\s+"), " ").trim()
    }

    fun unescape(s: String): String = s
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}
