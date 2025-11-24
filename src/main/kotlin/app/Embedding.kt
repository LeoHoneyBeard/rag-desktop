package app

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

interface EmbeddingModel {
    suspend fun embed(input: String): List<Double>
}

class OllamaEmbeddingModel(
    private val model: String,
    private val baseUrl: String = "http://localhost:11434",
    private val timeout: Duration = 60.seconds,
    private val json: Json = Json { ignoreUnknownKeys = true }
) : EmbeddingModel {

    private val httpClient: HttpClient = HttpClient.newBuilder()
        .connectTimeout(java.time.Duration.ofSeconds(timeout.inWholeSeconds))
        .build()

    override suspend fun embed(input: String): List<Double> = withContext(Dispatchers.IO) {
        val body = json.encodeToString(EmbeddingRequest.serializer(), EmbeddingRequest(model, input))
        val request = HttpRequest.newBuilder()
            .uri(URI.create("$baseUrl/api/embeddings"))
            .header("Content-Type", "application/json")
            .timeout(java.time.Duration.ofSeconds(timeout.inWholeSeconds))
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build()

        val response = try {
            httpClient.send(request, HttpResponse.BodyHandlers.ofString())
        } catch (ex: IOException) {
            throw OllamaUnavailableException("Failed to reach Ollama at $baseUrl. Is it running?", ex)
        } catch (ex: InterruptedException) {
            Thread.currentThread().interrupt()
            throw OllamaUnavailableException("Embedding request interrupted", ex)
        }

        if (response.statusCode() !in 200..299) {
            throw OllamaUnavailableException("Ollama returned ${response.statusCode()}: ${response.body()}")
        }

        val payload = json.decodeFromString(EmbeddingResponse.serializer(), response.body())
        payload.embedding
    }
}

class OllamaUnavailableException(message: String, cause: Throwable? = null) : RuntimeException(message, cause)

@Serializable
private data class EmbeddingRequest(
    val model: String,
    @SerialName("prompt") val prompt: String
)

@Serializable
private data class EmbeddingResponse(
    val embedding: List<Double>
)
