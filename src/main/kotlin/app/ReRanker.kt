package app

class RagReRanker {
    fun rerank(query: String, matches: List<SearchMatch>): List<SearchMatch> {
        if (matches.isEmpty()) return matches
        val queryTokens = tokenize(query)
        if (queryTokens.isEmpty()) return matches
        return matches
            .map { match ->
                val textTokens = tokenize(match.chunk.text)
                val overlap = textTokens.intersect(queryTokens)
                val overlapScore = overlap.size.toDouble() / queryTokens.size.coerceAtLeast(1)

                val headingTokens = match.chunk.metadata?.heading?.let { tokenize(it) } ?: emptySet()
                val headingScore = if (headingTokens.isNotEmpty()) {
                    headingTokens.intersect(queryTokens).size.toDouble() / headingTokens.size
                } else 0.0

                val lengthBonus = when {
                    match.chunk.metadata?.tokenCount ?: 0 > 400 -> 0.05
                    match.chunk.metadata?.tokenCount ?: 0 > 200 -> 0.1
                    else -> 0.0
                }

                val combined = match.similarity * 0.7 + overlapScore * 0.2 + headingScore * 0.1 + lengthBonus
                match.copy(similarity = combined)
            }
            .sortedByDescending { it.similarity }
    }

    private fun tokenize(text: String): Set<String> =
        text.lowercase()
            .split("\\W+".toRegex())
            .filter { it.isNotBlank() }
            .toSet()
}
