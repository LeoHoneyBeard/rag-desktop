package app

/**
 * Splits plain text into overlapping chunks that roughly align with word boundaries.
 */
object Chunker {
    fun chunkText(
        text: String,
        chunkSize: Int,
        overlap: Int
    ): List<String> {
        if (text.isBlank()) return emptyList()
        val safeChunk = chunkSize.coerceAtLeast(10)
        val safeOverlap = overlap.coerceIn(0, safeChunk - 1)
        val tokens = text
            .replace("\u0000", " ")
            .split("\\s+".toRegex())
            .filter { it.isNotBlank() }
        if (tokens.isEmpty()) return emptyList()

        val chunks = mutableListOf<String>()
        var index = 0
        val step = (safeChunk - safeOverlap).coerceAtLeast(1)
        while (index < tokens.size) {
            val end = minOf(tokens.size, index + safeChunk)
            chunks += tokens.subList(index, end).joinToString(" ")
            if (end == tokens.size) break
            index += step
        }
        return chunks
    }
}
