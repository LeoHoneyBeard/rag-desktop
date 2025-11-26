package app

import kotlin.math.sqrt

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
        sortBySimilarity: Boolean = true
    ): List<SearchMatch> {
        val model = embeddingModelFactory(index.model)
        val queryEmbedding = model.embed(query)
        val scored = index.items.map { chunk ->
            SearchMatch(
                chunk = chunk,
                similarity = cosineSimilarity(queryEmbedding, chunk.embedding)
            )
        }
        return if (sortBySimilarity) {
            scored.sortedByDescending { it.similarity }.take(topK)
        } else {
            scored.take(topK)
        }
    }

    private fun cosineSimilarity(a: List<Double>, b: List<Double>): Double {
        if (a.isEmpty() || b.isEmpty() || a.size != b.size) return 0.0
        var dot = 0.0
        var magA = 0.0
        var magB = 0.0
        for (i in a.indices) {
            val va = a[i]
            val vb = b[i]
            dot += va * vb
            magA += va * va
            magB += vb * vb
        }
        return if (magA == 0.0 || magB == 0.0) 0.0 else dot / (sqrt(magA) * sqrt(magB))
    }
}
