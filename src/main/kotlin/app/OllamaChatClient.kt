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
        messages: List<ChatPromptMessage>,
        system: String? = null,
        temperature: Double = 0.3
    ): String = withContext(Dispatchers.IO) {
        val payloadMessages = buildList {
            if (!system.isNullOrBlank()) {
                add(ChatMessagePayload(role = "system", content = system))
            }
            messages.forEach { promptMessage ->
                add(ChatMessagePayload(role = promptMessage.role, content = promptMessage.content))
            }
        }

        val body = json.encodeToString(
            ChatRequest.serializer(),
            ChatRequest(
                model = model,
                messages = payloadMessages,
                stream = false,
                options = ChatOptions(temperature = temperature)
            )
        )
        val request = HttpRequest.newBuilder()
            .uri(URI.create("$baseUrl/api/chat"))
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
            throw OllamaUnavailableException("Ollama /api/chat returned ${response.statusCode()}: ${response.body()}")
        }

        val payloads = response.body()
            .lineSequence()
            .mapNotNull { line ->
                val trimmed = line.trim()
                if (trimmed.isEmpty()) return@mapNotNull null
                try {
                    json.decodeFromString(ChatResponse.serializer(), trimmed)
                } catch (_: Exception) {
                    null
                }
            }
            .toList()

        val combined = buildString {
            payloads.forEach { chunk ->
                chunk.message?.content?.let { append(it) }
            }
        }.trim()

        if (combined.isEmpty()) {
            throw OllamaUnavailableException("Empty response from Ollama chat")
        }
        combined
    }
}

@Serializable
private data class ChatRequest(
    val model: String,
    val messages: List<ChatMessagePayload>,
    val stream: Boolean = false,
    val options: ChatOptions? = null
)

@Serializable
private data class ChatMessagePayload(
    val role: String,
    val content: String
)

@Serializable
private data class ChatOptions(
    val temperature: Double? = null
)

@Serializable
private data class ChatResponse(
    val message: ChatMessagePayload? = null,
    val done: Boolean = false
)
