package app

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse

class OllamaChatClient(
    private val baseUrl: String = "http://localhost:11434",
    private val json: Json = Json { ignoreUnknownKeys = true }
) {
    private val httpClient = HttpClient.newHttpClient()

    suspend fun ask(
        model: String,
        prompt: String,
        system: String? = null,
        temperature: Double = 0.3
    ): String = withContext(Dispatchers.IO) {
        val body = json.encodeToString(
            GenerateRequest.serializer(),
            GenerateRequest(model = model, prompt = prompt, system = system, temperature = temperature, stream = false)
        )
        val request = HttpRequest.newBuilder()
            .uri(URI.create("$baseUrl/api/generate"))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(body))
            .build()

        val response = try {
            httpClient.send(request, HttpResponse.BodyHandlers.ofString())
        } catch (ex: IOException) {
            throw OllamaUnavailableException("Failed to call Ollama chat: ${ex.message}", ex)
        } catch (ex: InterruptedException) {
            Thread.currentThread().interrupt()
            throw OllamaUnavailableException("Chat request interrupted", ex)
        }

        if (response.statusCode() !in 200..299) {
            throw OllamaUnavailableException("Ollama /api/generate returned ${response.statusCode()}: ${response.body()}")
        }

        val payloads = response.body()
            .lineSequence()
            .mapNotNull { line ->
                val trimmed = line.trim()
                if (trimmed.isEmpty()) return@mapNotNull null
                try {
                    json.decodeFromString(GenerateResponse.serializer(), trimmed)
                } catch (_: Exception) {
                    null
                }
            }
            .toList()

        val combined = buildString {
            payloads.forEach { chunk ->
                chunk.response?.let { append(it) }
            }
        }.trim()

        if (combined.isEmpty()) {
            throw OllamaUnavailableException("Empty response from Ollama chat")
        }
        combined
    }
}

@Serializable
private data class GenerateRequest(
    val model: String,
    val prompt: String,
    val system: String? = null,
    val temperature: Double = 0.3,
    val stream: Boolean = false
)

@Serializable
private data class GenerateResponse(
    val response: String? = null,
    val done: Boolean = false
)
