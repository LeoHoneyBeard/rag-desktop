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

class OllamaClient(
    private val baseUrl: String = "http://localhost:11434",
    private val json: Json = Json { ignoreUnknownKeys = true }
) {
    private val httpClient = HttpClient.newHttpClient()

    suspend fun listLocalModels(): List<OllamaModel> = withContext(Dispatchers.IO) {
        val request = HttpRequest.newBuilder()
            .uri(URI.create("$baseUrl/api/tags"))
            .GET()
            .build()

        val response = try {
            httpClient.send(request, HttpResponse.BodyHandlers.ofString())
        } catch (ex: IOException) {
            throw OllamaUnavailableException("Failed to request Ollama models: ${ex.message}", ex)
        } catch (ex: InterruptedException) {
            Thread.currentThread().interrupt()
            throw OllamaUnavailableException("Model listing request interrupted", ex)
        }

        if (response.statusCode() !in 200..299) {
            throw OllamaUnavailableException("Ollama /api/tags returned ${response.statusCode()}: ${response.body()}")
        }

        val payload = json.decodeFromString(TagsResponse.serializer(), response.body())
        payload.models
    }
}

@Serializable
data class OllamaModel(
    val name: String,
    @SerialName("modified_at") val modifiedAt: String? = null,
    val size: Long? = null,
    val digest: String? = null
)

@Serializable
private data class TagsResponse(
    val models: List<OllamaModel> = emptyList()
)
