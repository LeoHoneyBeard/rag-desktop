package app

data class SearchMatch(
    val chunk: DocumentChunk,
    val similarity: Double
)

class RagSearcher(
    private val embeddingModelFactory: (String) -> EmbeddingModel = { model -> OllamaEmbeddingModel(model) }
) {
    suspend fun search(
        query: String,
        index: DocumentIndex,
        topK: Int = 5,
        sortBySimilarity: Boolean = true,
        minSimilarity: Double? = null
    ): List<SearchMatch> {
        val model = embeddingModelFactory(index.model)
        val queryEmbedding = normalizeEmbedding(model.embed(query))
        if (queryEmbedding.isEmpty()) return emptyList()
        val scored = index.items.map { chunk ->
            SearchMatch(
                chunk = chunk,
                similarity = dotProduct(queryEmbedding, chunk.embeddingVector())
            )
        }
        val filtered = minSimilarity?.let { threshold ->
            scored.filter { it.similarity >= threshold }
        } ?: scored
        val ordered = if (sortBySimilarity) {
            filtered.sortedByDescending { it.similarity }
        } else {
            filtered
        }
        return ordered.take(topK)
    }

    private fun normalizeEmbedding(source: List<Double>): FloatArray {
        if (source.isEmpty()) return FloatArray(0)
        var sum = 0.0
        source.forEach { sum += it * it }
        val norm = kotlin.math.sqrt(sum)
        if (norm == 0.0) return FloatArray(source.size)
        val normalized = FloatArray(source.size)
        source.forEachIndexed { index, value ->
            normalized[index] = (value / norm).toFloat()
        }
        return normalized
    }

    private fun dotProduct(a: FloatArray, b: FloatArray): Double {
        if (a.isEmpty() || b.isEmpty() || a.size != b.size) return 0.0
        var dot = 0.0
        for (i in a.indices) {
            dot += a[i] * b[i]
        }
        return dot
    }
}
