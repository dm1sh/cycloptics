import org.cycloptics.app.markdown.HtmlTable
import org.cycloptics.app.markdown.OtslTable

/**
 * OTSL -> Markdown, checked against the **actual device output** that exposed the
 * bug (run 0d9dc4b12ab4, v1.1.1 / code 12), plus synthetic cases for the span and
 * serialisation variants the real capture did not happen to contain.
 *
 *   kotlinc app/src/main/java/org/cycloptics/app/markdown/HtmlTable.kt \
 *           app/src/main/java/org/cycloptics/app/markdown/OtslTable.kt \
 *           tests/otsl_table_check.kt -include-runtime -d otsl.jar
 *   java -jar otsl.jar
 */
private var fails = 0

private fun check(label: String, ok: Boolean, extra: String = "") {
    println("$label -> ${if (ok) "PASS" else "FAIL"}${if (extra.isEmpty()) "" else " ($extra)"}")
    if (!ok) fails++
}

// Verbatim from the device, including the escaped "\n" the model writes inside
// cells and the literal '|' in "Linux | macOS | Windows".
private const val DEVICE_BADGES =
    """<fcel>CI passing<fcel>license<fcel>Apache-2.0<fcel>C99<fcel>portable<fcel>platform<fcel>Linux | macOS | Windows<fcel>version<fcel>1.1.0<nl><ecel><fcel>2.78T\nparameters<fcel>1.56 TB\ncheckpoint on disk<fcel>8.24 GB\npeak RSS, measured<lcel><lcel><fcel>176 KB\nthe whole engine<fcel>0\nGPUs<ecel><ecel><nl>"""

private const val DEVICE_MACHINES =
    """<fcel>the machine you have<fcel>RAM<fcel>time per token<fcel>what is going on<nl><fcel>an ordinary laptop<fcel>8 GB<fcel>26.5 s<fcel>the whole model streams off the disk on every step<nl><fcel>a high-end laptop<fcel>32 GB<fcel>24.2 s<fcel>some of the model now sits in memory<nl><fcel>a desktop<fcel>64 GB<fcel>19.8 s<fcel>more of it sits in memory<nl><fcel>a heavy workstation<fcel>128 GB+<fcel>5.6 s<fcel>the model fits entirely in memory, the disk wait is gone<nl>"""

fun main() {
    println("real device output:")

    val machines = OtslTable.toMarkdown(DEVICE_MACHINES)
    check("  machine table converts", machines != null)
    val m = machines.orEmpty()
    val mRows = m.lines().filter { it.startsWith("|") }
    // 5 data rows + 1 separator row
    check("  5 rows plus a separator", mRows.size == 6, "${mRows.size} pipe lines")
    check("  4 columns", mRows.first().count { it == '|' } == 5)
    check("  header text survives", m.contains("the machine you have") && m.contains("time per token"))
    check("  last row survives", m.contains("a heavy workstation") && m.contains("5.6 s"))
    check("  no OTSL tokens remain", !m.contains("<fcel>") && !m.contains("<nl>"))

    val badges = OtslTable.toMarkdown(DEVICE_BADGES)
    check("  badge table converts", badges != null)
    val b = badges.orEmpty()
    check("  no OTSL tokens remain", !b.contains("<fcel>") && !b.contains("<ecel>") &&
        !b.contains("<lcel>") && !b.contains("<nl>"))
    check("  escaped \\n inside cells is gone", !b.contains("\\n"))
    check("  cell text kept across the line break", b.contains("2.78T parameters"))
    check("  literal pipe is escaped, not turned into a column", b.contains("Linux \\| macOS \\| Windows"))
    check("  lcel repeats the text it continues", b.contains("8.24 GB peak RSS, measured | 8.24 GB peak RSS, measured"))
    // Count only *unescaped* pipes: a cell containing "Linux \| macOS" contributes
    // escaped pipes that are content, not column separators.
    val unescaped = Regex("(?<!\\\\)\\|")
    check("  ragged rows are padded to one width",
        b.lines().filter { it.startsWith("|") }
            .map { unescaped.findAll(it).count() }.distinct().size == 1,
        b.lines().filter { it.startsWith("|") }.joinToString(",") { unescaped.findAll(it).count().toString() })

    println("\nspans and serialisation styles:")

    val vert = OtslTable.toMarkdown("<fcel>A<fcel>B<nl><ucel><fcel>C<nl>").orEmpty()
    check("  ucel leaves the continuation empty", vert.lines().last().startsWith("|   |"), vert.lines().last())
    check("  ucel keeps the original text in row 1", vert.contains("| A | B |"))

    val cross = OtslTable.toMarkdown("<fcel>A<fcel>B<nl><xcel><fcel>C<nl>").orEmpty()
    check("  xcel leaves the continuation empty", cross.lines().last().startsWith("|   |"))

    val horiz = OtslTable.toMarkdown("<fcel>A<lcel><fcel>B<nl>").orEmpty()
    check("  lcel repeats horizontally", horiz.contains("| A | A | B |"), horiz.lines().first())

    val closed = OtslTable.toMarkdown("<fcel>A</fcel><fcel>B</fcel><nl>").orEmpty()
    check("  closed style parses", closed.contains("| A | B |"), closed.lines().first())

    val selfClosed = OtslTable.toMarkdown("<fcel/><fcel>B<nl>").orEmpty()
    check("  self-closing style parses", selfClosed.startsWith("|   | B |"), selfClosed.lines().first())

    val wrapped = OtslTable.toMarkdown("<otsl><fcel>A<fcel>B<nl></otsl>").orEmpty()
    check("  otsl wrapper is ignored", wrapped.contains("| A | B |") && !wrapped.contains("otsl"))

    val headers = OtslTable.toMarkdown("<ched>Name<ched>Age<nl><rhed>Bob<fcel>25<nl>").orEmpty()
    check("  ched/rhed carry content", headers.contains("Name") && headers.contains("Bob"))

    val empty = OtslTable.toMarkdown("<ecel><ecel><nl>").orEmpty()
    check("  all-empty table still yields a grid", empty.startsWith("|"))

    println("\nfallback behaviour:")
    check("  plain prose returns null", OtslTable.toMarkdown("just some text") == null)
    check("  an HTML table returns null so HtmlTable handles it",
        OtslTable.toMarkdown("<table><tr><td>a</td><td>b</td></tr></table>") == null)
    check("  HTML path still works",
        HtmlTable.toMarkdown("<table><tr><td>a</td><td>b</td></tr></table>")?.contains("| a | b |") == true)
    check("  containsOtsl detects a real stream", OtslTable.containsOtsl(DEVICE_MACHINES))
    check("  containsOtsl rejects a bare wrapper", !OtslTable.containsOtsl("<otsl></otsl>"))

    println(if (fails == 0) "\nall checks passed" else "\n$fails FAILURES")
    if (fails != 0) kotlin.system.exitProcess(1)
}
