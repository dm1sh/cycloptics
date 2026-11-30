package org.cycloptics.app.engine

/**
 * Per-region output token budgets.
 *
 * The `.litertlm` vision encoder is a fixed **[1, 560, 560, 3] -> [1, 1600, 1152]**
 * graph (read out of the bundle's own TFLite section, not guessed). Every crop
 * therefore costs the same 1600-token prefill whether it is a whole page or a
 * 268x48 title. Prefill is a fixed tax we cannot avoid per region; what we *can*
 * bound is decode.
 *
 * That matters because the device log shows a `paragraph_title` generating 396
 * characters (int8) and 454 (fp16) and still running when the 60 s deadline hit.
 * A title is one line. Handing every region the same 1536-token budget lets a
 * confused region burn the entire deadline on text that was never wanted, and
 * takes the rest of the page down with it.
 *
 * Caps are deliberately generous next to what the region should contain, so a
 * legitimate long title is not truncated; they exist to stop runaway generation,
 * not to shorten real output.
 */
object RegionBudget {

    /** Short single-line regions: titles, running heads, page numbers, seals. */
    private const val LINE_TOKENS = 96

    /** Furniture is dropped by default anyway; when kept it is still one line. */
    private const val FURNITURE_TOKENS = 64

    fun maxTokens(label: String, ceiling: Int): Int {
        val cap = when (label) {
            "doc_title", "paragraph_title" -> LINE_TOKENS
            "seal" -> FURNITURE_TOKENS
            "header", "footer", "number", "content" -> FURNITURE_TOKENS
            "inline_formula" -> 256
            "display_formula" -> 512
            "chart" -> 768
            // Tables and body text genuinely need the full budget.
            else -> ceiling
        }
        return cap.coerceIn(16, maxOf(16, ceiling))
    }
}
