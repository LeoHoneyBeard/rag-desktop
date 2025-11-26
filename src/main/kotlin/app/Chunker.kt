package app

data class ChunkSlice(
    val text: String,
    val heading: String?,
    val paragraphRange: IntRange?,
    val tokenCount: Int
)

/**
 * Splits text into adaptive paragraph-based chunks with optional overlap.
 */
object Chunker {
    private val headingRegex = Regex("^\\s{0,3}(#{1,6})\\s+(.+?)\\s*$")

    fun chunkTextDetailed(
        text: String,
        chunkSize: Int,
        overlap: Int
    ): List<ChunkSlice> {
        if (text.isBlank()) return emptyList()
        val paragraphs = extractParagraphs(text)
        if (paragraphs.isEmpty()) {
            val cleaned = text.trim()
            if (cleaned.isEmpty()) return emptyList()
            val tokens = countTokens(cleaned)
            return listOf(ChunkSlice(cleaned, heading = null, paragraphRange = null, tokenCount = tokens))
        }
        val safeChunk = chunkSize.coerceAtLeast(50)
        val safeOverlap = overlap.coerceAtLeast(0)

        val slices = mutableListOf<ChunkSlice>()
        var start = 0
        while (start < paragraphs.size) {
            var tokens = 0
            var heading: String? = null
            var end = start
            val builder = StringBuilder()
            while (end < paragraphs.size && (tokens == 0 || tokens < safeChunk)) {
                val paragraph = paragraphs[end]
                if (heading == null && !paragraph.heading.isNullOrBlank()) {
                    heading = paragraph.heading
                }
                if (!paragraph.heading.isNullOrBlank()) {
                    builder.appendLine(paragraph.heading)
                }
                builder.appendLine(paragraph.text.trim())
                builder.appendLine()
                tokens += paragraph.tokenCount
                end++
            }
            val chunkText = builder.toString().trim()
            if (chunkText.isNotEmpty()) {
                val range = if (end - 1 >= start) start..(end - 1) else start..start
                slices += ChunkSlice(
                    text = chunkText,
                    heading = heading,
                    paragraphRange = range,
                    tokenCount = tokens
                )
            }
            if (end >= paragraphs.size) break
            if (safeOverlap <= 0) {
                start = end
            } else {
                var overlapTokens = 0
                var newStart = end
                var idx = end - 1
                while (idx >= start && overlapTokens < safeOverlap) {
                    overlapTokens += paragraphs[idx].tokenCount
                    newStart = idx
                    idx--
                }
                if (newStart == start) {
                    start = end
                } else {
                    start = newStart
                }
            }
        }
        return slices
    }

    private fun extractParagraphs(text: String): List<Paragraph> {
        val lines = text.replace("\u0000", " ").split(Regex("\\r?\\n"))
        val paragraphs = mutableListOf<Paragraph>()
        val builder = StringBuilder()
        var paragraphIndex = 0
        var currentHeading: String? = null

        fun flushParagraph() {
            val content = builder.toString().trim()
            if (content.isNotEmpty()) {
                paragraphs += Paragraph(
                    index = paragraphIndex++,
                    text = content,
                    heading = currentHeading,
                    tokenCount = countTokens(content)
                )
            }
            builder.setLength(0)
        }

        for (line in lines) {
            val headingMatch = headingRegex.matchEntire(line)
            if (headingMatch != null) {
                flushParagraph()
                currentHeading = headingMatch.groupValues[2].trim()
                continue
            }
            if (line.isBlank()) {
                flushParagraph()
            } else {
                builder.appendLine(line)
            }
        }
        flushParagraph()
        return paragraphs
    }

    private fun countTokens(text: String): Int =
        text.split("\\s+".toRegex()).count { it.isNotBlank() }

    private data class Paragraph(
        val index: Int,
        val text: String,
        val heading: String?,
        val tokenCount: Int
    )
}
