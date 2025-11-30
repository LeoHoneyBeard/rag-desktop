package app

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.apache.pdfbox.pdmodel.PDDocument
import org.apache.pdfbox.text.PDFTextStripper
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.Charset
import java.nio.file.Files
import java.nio.file.Path
import java.util.Base64
import kotlin.math.sqrt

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
            val text = TextCleaner.clean(readFile(path))
            val slices = Chunker.chunkTextDetailed(text, chunkSize, overlap)
            slices.forEachIndexed { chunkIndex, slice ->
                onProgress("Embedding ${path.fileName} chunk ${chunkIndex + 1}/${slices.size}")
                val embedding = embeddingModel.embed(slice.text)
                val normalized = normalizeEmbedding(embedding)
                val encoded = encodeEmbedding(normalized)
                chunks += DocumentChunk(
                    sourcePath = path.toAbsolutePath().toString(),
                    sourceUri = path.toUri().toString(),
                    chunkIndex = chunkIndex,
                    text = slice.text,
                    embeddingEncoded = encoded,
                    embeddingSize = normalized.size,
                    metadata = ChunkMetadata(
                        heading = slice.heading,
                        headingHierarchy = slice.headingHierarchy,
                        paragraphStart = slice.paragraphRange?.first,
                        paragraphEnd = slice.paragraphRange?.last,
                        tokenCount = slice.tokenCount,
                        contentType = slice.contentType,
                        tags = slice.tags
                    )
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
        if (path.toString().lowercase().endsWith(".pdf")) {
            readPdf(path)
        } else {
            Files.readString(path, charset)
        }
    }

    private fun readPdf(path: Path): String {
        Files.newInputStream(path).use { input: InputStream ->
            PDDocument.load(input).use { document ->
                val stripper = PDFTextStripper()
                return stripper.getText(document)
            }
        }
    }

    private fun normalizeEmbedding(vector: List<Double>): FloatArray {
        if (vector.isEmpty()) return FloatArray(0)
        var sum = 0.0
        vector.forEach { value -> sum += value * value }
        val norm = sqrt(sum)
        if (norm == 0.0) return FloatArray(vector.size)
        val result = FloatArray(vector.size)
        vector.forEachIndexed { index, value ->
            result[index] = (value / norm).toFloat()
        }
        return result
    }

    private fun encodeEmbedding(values: FloatArray): String {
        if (values.isEmpty()) return ""
        val buffer = ByteBuffer.allocate(values.size * 4).order(ByteOrder.BIG_ENDIAN)
        values.forEach { buffer.putFloat(it) }
        return Base64.getEncoder().encodeToString(buffer.array())
    }
}
