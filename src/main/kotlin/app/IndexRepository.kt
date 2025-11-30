package app

import kotlinx.serialization.Serializable
import kotlinx.serialization.Transient
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.Paths
import java.time.Instant
import java.time.format.DateTimeFormatter
import java.util.Base64
import java.util.UUID
import java.util.stream.Collectors
import kotlin.math.sqrt

@Serializable
data class DocumentChunk(
    val id: String = UUID.randomUUID().toString(),
    val sourcePath: String,
    val sourceUri: String? = null,
    val chunkIndex: Int,
    val text: String,
    val embeddingEncoded: String = "",
    val embeddingSize: Int = 0,
    val metadata: ChunkMetadata? = null,
    val legacyEmbedding: List<Double>? = null
) {
    @Transient
    private var cachedVector: FloatArray? = null

    fun embeddingVector(): FloatArray {
        cachedVector?.let { return it }
        val vector = when {
            embeddingEncoded.isNotBlank() && embeddingSize > 0 -> {
                val bytes = Base64.getDecoder().decode(embeddingEncoded)
                val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
                FloatArray(embeddingSize) { buffer.float }
            }
            legacyEmbedding != null -> {
                val floats = FloatArray(legacyEmbedding.size)
                legacyEmbedding.forEachIndexed { index, value ->
                    floats[index] = value.toFloat()
                }
                val norm = sqrt(floats.fold(0.0) { acc, v -> acc + v * v }.toDouble()).toFloat()
                if (norm > 0f) {
                    for (i in floats.indices) {
                        floats[i] /= norm
                    }
                }
                floats
            }
            else -> FloatArray(0)
        }
        cachedVector = vector
        return vector
    }
}

@Serializable
data class ChunkMetadata(
    val heading: String? = null,
    val headingHierarchy: List<String> = emptyList(),
    val paragraphStart: Int? = null,
    val paragraphEnd: Int? = null,
    val tokenCount: Int = 0,
    val contentType: String = "paragraph",
    val tags: List<String> = emptyList()
)

@Serializable
data class DocumentIndex(
    val name: String,
    val createdAt: String = DateTimeFormatter.ISO_INSTANT.format(Instant.now()),
    val model: String,
    val chunkSize: Int,
    val chunkOverlap: Int,
    val items: List<DocumentChunk>
)

class IndexRepository(
    private val root: Path = Paths.get("indexes"),
    private val json: Json = Json {
        prettyPrint = true
        ignoreUnknownKeys = true
    }
) {
    fun save(index: DocumentIndex): Path {
        if (!Files.exists(root)) {
            Files.createDirectories(root)
        }
        val fileName = sanitize(index.name) + ".json"
        val file = root.resolve(fileName)
        Files.writeString(file, json.encodeToString(index))
        return file
    }

    fun listSavedIndexes(): List<SavedIndex> {
        if (!Files.exists(root)) return emptyList()
        return Files.list(root).use { stream ->
            stream
                .filter { Files.isRegularFile(it) && it.fileName.toString().endsWith(".json", ignoreCase = true) }
                .map { path ->
                    try {
                        val content = Files.readString(path)
                        val doc = json.decodeFromString(DocumentIndex.serializer(), content)
                        SavedIndex(path, doc)
                    } catch (_: IOException) {
                        null
                    } catch (_: Exception) {
                        null
                    }
                }
                .filter { it != null }
                .map { it!! }
                .collect(Collectors.toList())
        }
    }

    private fun sanitize(name: String): String {
        val replaced = name.trim().replace(Regex("[\\\\/:*?\"<>|]"), "_")
        return replaced.ifBlank { "index-${System.currentTimeMillis()}" }
    }
}

data class SavedIndex(
    val path: Path,
    val index: DocumentIndex
)
