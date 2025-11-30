package app

data class ChunkSlice(
    val text: String,
    val heading: String?,
    val headingHierarchy: List<String>,
    val paragraphRange: IntRange?,
    val tokenCount: Int,
    val contentType: String,
    val tags: List<String>
)

/**
 * Splits text into adaptive paragraph-based chunks with optional overlap.
 */
object Chunker {
    private val headingRegex = Regex("^\\s{0,3}(#{1,6})\\s+(.+?)\\s*$")
    private val bulletRegex = Regex("^\\s*(?:[-*•]|\\d+[.)])\\s+.+")
    private val pageNumberRegex = Regex("^\\s*(?:page\\s+)?\\d+\\s*$", RegexOption.IGNORE_CASE)
    private val tocRegex = Regex("^\\s*(?:table of contents|contents)\\s*$", RegexOption.IGNORE_CASE)
    private const val MIN_CHUNK_TOKENS = 20

    fun chunkTextDetailed(
        text: String,
        chunkSize: Int,
        overlap: Int
    ): List<ChunkSlice> {
        if (text.isBlank()) return emptyList()
        val paragraphs = extractParagraphs(text, chunkSize)
        if (paragraphs.isEmpty()) {
            val cleaned = text.trim()
            if (cleaned.isEmpty()) return emptyList()
            val tokens = Tokenizer.countTokens(cleaned)
            return listOf(
                ChunkSlice(
                    text = cleaned,
                    heading = null,
                    headingHierarchy = emptyList(),
                    paragraphRange = null,
                    tokenCount = tokens,
                    contentType = "paragraph",
                    tags = emptyList()
                )
            )
        }
        val safeChunk = chunkSize.coerceAtLeast(50)
        val safeOverlap = overlap.coerceAtLeast(0)

        val slices = mutableListOf<ChunkSlice>()
        var start = 0
        while (start < paragraphs.size) {
            var tokens = 0
            var heading: String? = null
            var headingHierarchy: List<String> = emptyList()
            var contentType = "paragraph"
            val tags = linkedSetOf<String>()
            var end = start
            val builder = StringBuilder()
            while (end < paragraphs.size && (tokens == 0 || tokens < safeChunk)) {
                val paragraph = paragraphs[end]
                if (heading == null && !paragraph.heading.isNullOrBlank()) {
                    heading = paragraph.heading
                }
                if (paragraph.headingHierarchy.isNotEmpty()) {
                    headingHierarchy = paragraph.headingHierarchy
                    tags.addAll(paragraph.headingHierarchy)
                }
                if (paragraph.tags.isNotEmpty()) {
                    tags.addAll(paragraph.tags)
                }
                if (contentType == "paragraph" && paragraph.contentType != "paragraph") {
                    contentType = paragraph.contentType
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
            if (chunkText.isNotEmpty() && tokens >= MIN_CHUNK_TOKENS) {
                val range = if (end - 1 >= start) start..(end - 1) else start..start
                slices += ChunkSlice(
                    text = chunkText,
                    heading = heading,
                    headingHierarchy = headingHierarchy,
                    paragraphRange = range,
                    tokenCount = tokens,
                    contentType = contentType,
                    tags = tags.toList()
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

    private fun extractParagraphs(text: String, preferredTokens: Int): List<Paragraph> {
        val lines = text.replace("\u0000", " ").split(Regex("\\r?\\n"))
        val paragraphs = mutableListOf<Paragraph>()
        val builder = StringBuilder()
        var paragraphIndex = 0
        var currentHeading: String? = null
        var currentContentType = "paragraph"
        val headingStack = ArrayDeque<HeadingFrame>()

        fun currentHierarchy(): List<String> = headingStack.map { it.title }

        fun flushParagraph() {
            val content = builder.toString().trim()
            if (content.isNotEmpty()) {
                val tokens = Tokenizer.countTokens(content)
                if (isNoiseParagraph(content, tokens)) {
                    builder.setLength(0)
                    currentContentType = "paragraph"
                    return@flushParagraph
                }
                val baseParagraph = Paragraph(
                    index = paragraphIndex++,
                    text = content,
                    heading = currentHeading,
                    headingHierarchy = currentHierarchy(),
                    tokenCount = tokens,
                    contentType = currentContentType,
                    tags = currentHierarchy()
                )
                if (tokens > preferredTokens * 3 / 2) {
                    paragraphs += splitParagraph(baseParagraph, preferredTokens)
                } else {
                    paragraphs += baseParagraph
                }
            }
            builder.setLength(0)
            currentContentType = "paragraph"
        }

        for (line in lines) {
            val headingMatch = headingRegex.matchEntire(line)
            if (headingMatch != null) {
                flushParagraph()
                val level = headingMatch.groupValues[1].length
                while (headingStack.isNotEmpty() && headingStack.last().level >= level) {
                    headingStack.removeLast()
                }
                val title = headingMatch.groupValues[2].trim()
                headingStack.addLast(HeadingFrame(level, title))
                currentHeading = title
                continue
            }
            if (line.isBlank()) {
                flushParagraph()
            } else {
                if (bulletRegex.matches(line)) {
                    currentContentType = "list"
                }
                builder.appendLine(line)
            }
        }
        flushParagraph()
        return paragraphs
    }

    private fun splitParagraph(paragraph: Paragraph, preferredTokens: Int): List<Paragraph> {
        val sentences = paragraph.text.split(Regex("(?<=[.!?])\\s+"))
        if (sentences.size == 1) return listOf(paragraph)
        val chunks = mutableListOf<Paragraph>()
        val builder = StringBuilder()
        var tokens = 0
        var indexCounter = paragraph.index

        fun flush() {
            val content = builder.toString().trim()
            if (content.isNotEmpty()) {
                val tokenCount = Tokenizer.countTokens(content)
                if (!isNoiseParagraph(content, tokenCount)) {
                    chunks += paragraph.copy(
                        index = indexCounter++,
                        text = content,
                        tokenCount = tokenCount
                    )
                }
            }
            builder.setLength(0)
            tokens = 0
        }

        sentences.forEach { sentence ->
            val trimmed = sentence.trim()
            if (trimmed.isEmpty()) return@forEach
            val tokenCount = Tokenizer.countTokens(trimmed)
            if (tokens + tokenCount > preferredTokens && builder.isNotEmpty()) {
                flush()
            }
            builder.append(trimmed).append(' ')
            tokens += tokenCount
        }
        flush()
        return chunks
    }

    private data class Paragraph(
        val index: Int,
        val text: String,
        val heading: String?,
        val headingHierarchy: List<String>,
        val tokenCount: Int,
        val contentType: String,
        val tags: List<String>
    )

    private data class HeadingFrame(
        val level: Int,
        val title: String
    )

    private fun isNoiseParagraph(text: String, tokens: Int): Boolean {
        if (tokens == 0) return true
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return true
        if (pageNumberRegex.matches(trimmed)) return true
        if (tocRegex.matches(trimmed)) return true
        if (tokens < 5 && !headingRegex.matches(trimmed)) return true
        if (trimmed.length <= 3) return true
        return false
    }
}
