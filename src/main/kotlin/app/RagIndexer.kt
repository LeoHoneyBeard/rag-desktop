package app

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.charset.Charset
import java.nio.file.Files
import java.nio.file.Path

class RagIndexer(
    private val repository: IndexRepository,
    private val charset: Charset = Charsets.UTF_8
) {
    suspend fun buildIndex(
        files: List<Path>,
        chunkSize: Int,
        overlap: Int,
        indexName: String,
        modelName: String,
        onProgress: (String) -> Unit = {}
    ): Path {
        require(files.isNotEmpty()) { "Add at least one document before building the index." }
        val embeddingModel = OllamaEmbeddingModel(modelName)
        val chunks = mutableListOf<DocumentChunk>()

        files.forEachIndexed { fileIdx, path ->
            onProgress("Reading ${path.fileName} (${fileIdx + 1}/${files.size})")
            val text = readFile(path)
            val parts = Chunker.chunkText(text, chunkSize, overlap)
            parts.forEachIndexed { chunkIndex, chunkText ->
                onProgress("Embedding ${path.fileName} chunk ${chunkIndex + 1}/${parts.size}")
                val embedding = embeddingModel.embed(chunkText)
                chunks += DocumentChunk(
                    sourcePath = path.toAbsolutePath().toString(),
                    chunkIndex = chunkIndex,
                    text = chunkText,
                    embedding = embedding
                )
            }
        }

        val index = DocumentIndex(
            name = indexName,
            model = modelName,
            chunkSize = chunkSize,
            chunkOverlap = overlap,
            items = chunks
        )
        val saved = repository.save(index)
        onProgress("Index written to ${saved.toAbsolutePath()}")
        return saved
    }

    private suspend fun readFile(path: Path): String = withContext(Dispatchers.IO) {
        Files.readString(path, charset)
    }
}
