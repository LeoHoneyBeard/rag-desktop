package app

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.apache.pdfbox.pdmodel.PDDocument
import org.apache.pdfbox.text.PDFTextStripper
import java.io.InputStream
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
            val slices = Chunker.chunkTextDetailed(text, chunkSize, overlap)
            slices.forEachIndexed { chunkIndex, slice ->
                onProgress("Embedding ${path.fileName} chunk ${chunkIndex + 1}/${slices.size}")
                val embedding = embeddingModel.embed(slice.text)
                chunks += DocumentChunk(
                    sourcePath = path.toAbsolutePath().toString(),
                    chunkIndex = chunkIndex,
                    text = slice.text,
                    embedding = embedding,
                    metadata = ChunkMetadata(
                        heading = slice.heading,
                        paragraphStart = slice.paragraphRange?.first,
                        paragraphEnd = slice.paragraphRange?.last,
                        tokenCount = slice.tokenCount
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
}
