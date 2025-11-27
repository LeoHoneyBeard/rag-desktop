package app

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.Button
import androidx.compose.material.Checkbox
import androidx.compose.material.CircularProgressIndicator
import androidx.compose.material.DropdownMenu
import androidx.compose.material.DropdownMenuItem
import androidx.compose.material.MaterialTheme
import androidx.compose.material.OutlinedButton
import androidx.compose.material.OutlinedTextField
import androidx.compose.material.SnackbarHost
import androidx.compose.material.SnackbarHostState
import androidx.compose.material.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import kotlinx.coroutines.launch
import java.awt.FileDialog
import java.awt.Frame
import java.awt.Toolkit
import java.awt.datatransfer.StringSelection
import java.nio.file.Path
import java.time.Instant
import java.time.format.DateTimeFormatter

fun main() = application {
    Window(onCloseRequest = ::exitApplication, title = "RAG Indexer") {
        App()
    }
}

@Composable
private fun App() {
    MaterialTheme {
        val scope = rememberCoroutineScope()
        val repository = remember { IndexRepository() }
        val ollamaClient = remember { OllamaClient() }
        val chatClient = remember { OllamaChatClient() }
        val searcher = remember { RagSearcher() }
        val reRanker = remember { RagReRanker() }
        val scrollState = rememberScrollState()
        val selectedFiles = remember { mutableStateListOf<Path>() }
        var isServerRunning by remember { mutableStateOf(OllamaServerManager.isRunning()) }
        var chunkSize by remember { mutableStateOf("256") }
        var overlap by remember { mutableStateOf("64") }
        var modelName by remember { mutableStateOf("nomic-embed-text") }
        var indexName by remember { mutableStateOf(defaultIndexName()) }
        var status by remember { mutableStateOf("Waiting for input") }
        val snackbarHostState = remember { SnackbarHostState() }
        var isIndexing by remember { mutableStateOf(false) }
        var lastIndexPath by remember { mutableStateOf<String?>(null) }
        var availableModels by remember { mutableStateOf<List<OllamaModel>>(emptyList()) }
        var isModelMenuOpen by remember { mutableStateOf(false) }
        val savedIndexes = remember { mutableStateListOf<SavedIndex>() }
        var selectedSavedIndex by remember { mutableStateOf<SavedIndex?>(null) }
        var isIndexMenuOpen by remember { mutableStateOf(false) }
        var queryText by remember { mutableStateOf("") }
        var isChatModelMenuOpen by remember { mutableStateOf(false) }
        var chatModelName by remember { mutableStateOf("qwen") }
        var chatResponse by remember { mutableStateOf("") }
        var lastMatches by remember { mutableStateOf<List<SearchMatch>>(emptyList()) }
        var isChatting by remember { mutableStateOf(false) }
        var useIndexContext by remember { mutableStateOf(true) }
        var useMostRelevant by remember { mutableStateOf(true) }
        var temperature by remember { mutableStateOf("0.3") }

        LaunchedEffect(Unit) {
            refreshModels(
                client = ollamaClient,
                onResult = { list ->
                    availableModels = list
                    if (modelName.isBlank() && list.isNotEmpty()) {
                        modelName = list.first().name
                    }
                    if (chatModelName.isBlank() && list.isNotEmpty()) {
                        chatModelName = list.first().name
                    }
                },
                onStatus = { status = it }
            )
            val loadedIndexes = refreshSavedIndexes(repository) { status = it }
            savedIndexes.clear()
            savedIndexes.addAll(loadedIndexes)
            if (selectedSavedIndex == null) {
                selectedSavedIndex = loadedIndexes.firstOrNull()
            }
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(scrollState)
                .padding(16.dp),
            verticalArrangement = Arrangement.Top
        ) {
            Text("Local RAG indexer", style = MaterialTheme.typography.h5, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            if (lastMatches.isNotEmpty()) {
                SelectedChunksBox(matches = lastMatches)
            }
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Button(onClick = {
                    scope.launch {
                        try {
                            status = "Starting Ollama server..."
                            val started = OllamaServerManager.start()
                            if (started) {
                                isServerRunning = true
                                status = "Ollama server started locally"
                            } else {
                                status = "Ollama server already running"
                            }
                        } catch (ex: Exception) {
                            status = "Failed to start Ollama server: ${ex.message}"
                        }
                    }
                }, enabled = !isServerRunning) {
                    Text("Start Ollama server")
                }
                Spacer(Modifier.width(12.dp))
                Text(
                    if (isServerRunning) "Server status: running" else "Server status: stopped",
                    color = if (isServerRunning) Color(0xFF2E7D32) else Color(0xFFC62828)
                )
            }
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Button(onClick = {
                    val files = pickFiles()
                    if (files.isEmpty()) {
                        status = "No files were selected"
                    } else {
                        selectedFiles += files.filter { it !in selectedFiles }
                        status = "Added files: ${files.size}"
                    }
                }) {
                    Text("Add files")
                }
                Spacer(Modifier.width(8.dp))
                OutlinedButton(onClick = {
                    selectedFiles.clear()
                    status = "Selection cleared"
                }, enabled = selectedFiles.isNotEmpty() && !isIndexing) {
                    Text("Clear list")
                }
            }

            Spacer(Modifier.height(16.dp))
            FileList(selectedFiles)

            Spacer(Modifier.height(16.dp))
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    label = { Text("Chunk size (words)") },
                    value = chunkSize,
                    onValueChange = { chunkSize = it },
                    modifier = Modifier.weight(1f),
                    singleLine = true
                )
                OutlinedTextField(
                    label = { Text("Overlap (words)") },
                    value = overlap,
                    onValueChange = { overlap = it },
                    modifier = Modifier.weight(1f),
                    singleLine = true
                )
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    label = { Text("Ollama model") },
                    value = modelName,
                    onValueChange = { modelName = it },
                    modifier = Modifier.weight(1f),
                    singleLine = true,
                    enabled = availableModels.isEmpty()
                )
                if (availableModels.isNotEmpty()) {
                    Box {
                        OutlinedButton(onClick = { isModelMenuOpen = true }) {
                            Text("Choose model")
                        }
                        DropdownMenu(
                            expanded = isModelMenuOpen,
                            onDismissRequest = { isModelMenuOpen = false }
                        ) {
                            availableModels.forEach { model ->
                                DropdownMenuItem(onClick = {
                                    modelName = model.name
                                    isModelMenuOpen = false
                                }) {
                                    Column {
                                        Text(model.name, fontWeight = FontWeight.Medium)
                                        model.digest?.let { Text(it.take(10) + "...", style = MaterialTheme.typography.caption) }
                                    }
                                }
                            }
                        }
                    }
                }
                OutlinedTextField(
                    label = { Text("Index name") },
                    value = indexName,
                    onValueChange = { indexName = it },
                    modifier = Modifier.weight(1f),
                    singleLine = true
                )
            }
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = {
                scope.launch {
                    refreshModels(
                        client = ollamaClient,
                        onResult = { list ->
                            availableModels = list
                            if (modelName.isBlank() && list.isNotEmpty()) {
                                modelName = list.first().name
                            }
                            if (chatModelName.isBlank() && list.isNotEmpty()) {
                                chatModelName = list.first().name
                            }
                        },
                        onStatus = { status = it }
                    )
                }
            }) {
                Text("Refresh models (${availableModels.size})")
            }

            Spacer(Modifier.height(16.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Button(
                    onClick = {
                        val chunk = chunkSize.toIntOrNull()
                        val lap = overlap.toIntOrNull()
                        if (chunk == null || chunk <= 0) {
                            status = "Chunk size must be a positive number"
                            return@Button
                        }
                        if (lap == null || lap < 0) {
                            status = "Overlap must be zero or greater"
                            return@Button
                        }
                        if (indexName.isBlank()) {
                            status = "Index name cannot be empty"
                            return@Button
                        }
                        if (selectedFiles.isEmpty()) {
                            status = "Add at least one file"
                            return@Button
                        }
                        scope.launch {
                            isIndexing = true
                            status = "Building index..."
                            try {
                                val indexer = RagIndexer(repository)
                                val resultPath = indexer.buildIndex(
                                    files = selectedFiles.toList(),
                                    chunkSize = chunk,
                                    overlap = lap,
                                    indexName = indexName.trim(),
                                    modelName = modelName.trim()
                                ) { message ->
                                    status = message
                                }
                                val absolutePath = resultPath.toAbsolutePath().toString()
                                lastIndexPath = absolutePath
                                snackbarHostState.showSnackbar("Index saved to $absolutePath")
                                val previous = selectedSavedIndex?.path
                                val loadedIndexes = refreshSavedIndexes(repository) { status = it }
                                savedIndexes.clear()
                                savedIndexes.addAll(loadedIndexes)
                                selectedSavedIndex = loadedIndexes.find { it.path == previous } ?: loadedIndexes.firstOrNull()
                            } catch (ex: Exception) {
                                status = "Error: ${ex.message}"
                            } finally {
                                isIndexing = false
                            }
                        }
                    },
                    enabled = selectedFiles.isNotEmpty() && !isIndexing
                ) {
                    Text("Build index")
                }
                if (isIndexing) {
                    Spacer(Modifier.width(16.dp))
                    CircularProgressIndicator()
                }
            }

            Spacer(Modifier.height(16.dp))
            Text("Chat with indexed data", style = MaterialTheme.typography.h6, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(onClick = {
                    scope.launch {
                        val previous = selectedSavedIndex?.path
                        val loaded = refreshSavedIndexes(repository) { status = it }
                        savedIndexes.clear()
                        savedIndexes.addAll(loaded)
                        selectedSavedIndex = loaded.find { it.path == previous } ?: loaded.firstOrNull()
                    }
                }) {
                    Text("Reload indexes (${savedIndexes.size})")
                }
                Spacer(Modifier.width(12.dp))
                Box {
                    OutlinedButton(
                        onClick = { isIndexMenuOpen = true },
                        enabled = savedIndexes.isNotEmpty()
                    ) {
                        Text(selectedSavedIndex?.index?.name ?: "Choose index")
                    }
                    DropdownMenu(
                        expanded = isIndexMenuOpen,
                        onDismissRequest = { isIndexMenuOpen = false }
                    ) {
                        savedIndexes.forEach { saved ->
                            DropdownMenuItem(onClick = {
                                selectedSavedIndex = saved
                                isIndexMenuOpen = false
                            }) {
                                Column {
                                    Text(saved.index.name, fontWeight = FontWeight.Medium)
                                    Text(saved.path.fileName.toString(), style = MaterialTheme.typography.caption)
                                }
                            }
                        }
                    }
                }
            }
            OutlinedTextField(
                label = { Text("Question / prompt") },
                value = queryText,
                onValueChange = { queryText = it },
                modifier = Modifier.fillMaxWidth(),
                singleLine = false
            )
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(
                    checked = useIndexContext,
                    onCheckedChange = { useIndexContext = it }
                )
                Spacer(Modifier.width(8.dp))
                Text("Use index context (chunks from selected index)")
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(
                    checked = useMostRelevant,
                    onCheckedChange = { useMostRelevant = it }
                )
                Spacer(Modifier.width(8.dp))
                Text("Most relevant (sort chunks by similarity)")
            }
            Spacer(Modifier.height(8.dp))
            OutlinedTextField(
                label = { Text("Temperature") },
                value = temperature,
                onValueChange = { temperature = it },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true
            )
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Button(
                    onClick = {
                        val indexTarget = selectedSavedIndex
                        if (queryText.isBlank()) {
                            status = "Enter a prompt/question"
                            return@Button
                        }
                        val model = chatModelName.ifBlank { indexTarget?.index?.model.orEmpty() }
                        if (model.isBlank()) {
                            status = "Specify a chat model"
                            return@Button
                        }
                        scope.launch {
                            isChatting = true
                            status = "Asking $model..."
                            try {
                                val tempValue = temperature.toDoubleOrNull() ?: 0.3
                                val matches = if (useIndexContext) {
                                    indexTarget?.let {
                                        status = if (useMostRelevant) {
                                            "Retrieving most relevant context..."
                                        } else {
                                            "Collecting first chunks from index..."
                                        }
                                        var initial = searcher.search(
                                            query = queryText,
                                            index = it.index,
                                            topK = 6,
                                            sortBySimilarity = useMostRelevant
                                        )
                                        if (useMostRelevant) {
                                            initial = reRanker.rerank(queryText, initial)
                                        }
                                        initial
                                    } ?: emptyList()
                                } else {
                                    emptyList()
                                }
                                lastMatches = if (useIndexContext) matches else emptyList()
                                val prompt = buildChatPrompt(
                                    query = queryText,
                                    matches = matches
                                )
                                val answer = chatClient.ask(model, prompt.user, prompt.system, temperature = tempValue)
                                chatResponse = answer.trim()
                                status = "LLM responded with ${answer.length} characters"
                            } catch (ex: Exception) {
                                status = "Chat failed: ${ex.message}"
                            } finally {
                                isChatting = false
                            }
                        }
                    },
                    enabled = queryText.isNotBlank() && !isChatting
                ) {
                    Text("Ask LLM")
                }
                if (isChatting) {
                    Spacer(Modifier.width(16.dp))
                    CircularProgressIndicator()
                }
            }
            Spacer(Modifier.height(8.dp))
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(
                    label = { Text("Chat model") },
                    value = chatModelName,
                    onValueChange = { chatModelName = it },
                    modifier = Modifier.weight(1f),
                    singleLine = true
                )
                Box {
                    OutlinedButton(
                        onClick = { isChatModelMenuOpen = true },
                        enabled = availableModels.isNotEmpty()
                    ) {
                        Text("Choose chat model")
                    }
                    DropdownMenu(
                        expanded = isChatModelMenuOpen,
                        onDismissRequest = { isChatModelMenuOpen = false }
                    ) {
                        availableModels.forEach { model ->
                            DropdownMenuItem(onClick = {
                                chatModelName = model.name
                                isChatModelMenuOpen = false
                            }) {
                                Column {
                                    Text(model.name, fontWeight = FontWeight.Medium)
                                    model.digest?.let {
                                        Text(it.take(10) + "...", style = MaterialTheme.typography.caption)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (chatResponse.isNotBlank()) {
                Spacer(Modifier.height(12.dp))
                ChatAnswerBox(chatResponse)
            }

            Spacer(Modifier.height(16.dp))
            StatusArea(
                status = status,
                onCopy = {
                    copyToClipboard(status)
                    scope.launch {
                        snackbarHostState.showSnackbar("Status copied to clipboard")
                    }
                }
            )
            if (!lastIndexPath.isNullOrBlank()) {
                Spacer(Modifier.height(12.dp))
                LastIndexPath(path = lastIndexPath!!)
            }

            Spacer(Modifier.height(8.dp))
            SnackbarHost(hostState = snackbarHostState)
        }
    }
}

@Composable
private fun FileList(files: List<Path>) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Text("Selected files (${files.size})", fontWeight = FontWeight.Medium)
        Spacer(Modifier.height(8.dp))
        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .height(160.dp)
                .background(Color(0xFFF4F4F4))
                .padding(8.dp)
        ) {
            items(files) { path ->
                Text("${path.fileName} - ${path.toAbsolutePath()}")
            }
        }
    }
}

@Composable
private fun StatusArea(
    status: String,
    onCopy: (() -> Unit)? = null
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xFF101010).copy(alpha = 0.85f))
            .padding(12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            Text(
                "Status",
                color = Color.White,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.weight(1f)
            )
            if (!status.isBlank() && onCopy != null) {
                OutlinedButton(onClick = onCopy) {
                    Text("Copy", color = Color.White)
                }
            }
        }
        Spacer(Modifier.height(4.dp))
        Text(status, color = Color.White)
    }
}

@Composable
private fun LastIndexPath(path: String) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xFFE8F5E9))
            .padding(12.dp)
    ) {
        Text("Last index file", fontWeight = FontWeight.Medium, color = Color(0xFF1B5E20))
        Spacer(Modifier.height(4.dp))
        Text(path, color = Color(0xFF1B5E20))
    }
}

@Composable
private fun ChatAnswerBox(answer: String) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xFFE3F2FD))
            .padding(12.dp)
    ) {
        Text("LLM answer", fontWeight = FontWeight.Medium)
        Spacer(Modifier.height(6.dp))
        Text(answer)
    }
}

@Composable
private fun SelectedChunksBox(matches: List<SearchMatch>) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(max = 240.dp)
            .background(Color(0xFFF1F8E9))
            .padding(12.dp)
    ) {
        Text("Selected chunks (${matches.size})", fontWeight = FontWeight.Medium)
        Spacer(Modifier.height(8.dp))
        LazyColumn(
            modifier = Modifier.fillMaxWidth()
        ) {
            items(matches) { match ->
                Column(modifier = Modifier.padding(bottom = 10.dp)) {
                    val score = "%.3f".format(match.similarity)
                    val heading = match.chunk.metadata?.heading
                    val paragraphInfo = match.chunk.metadata?.let { meta ->
                        if (meta.paragraphStart != null && meta.paragraphEnd != null) {
                            "Paragraphs ${meta.paragraphStart}-${meta.paragraphEnd}"
                        } else null
                    }
                    Text(
                        buildString {
                            append("Chunk ${match.chunk.chunkIndex} � Score $score")
                            if (!heading.isNullOrBlank()) append(" � ").append(heading)
                            if (!paragraphInfo.isNullOrBlank()) append(" � ").append(paragraphInfo)
                        },
                        fontWeight = FontWeight.SemiBold
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(match.chunk.text.trim())
                }
            }
        }
    }
}

private fun pickFiles(): List<Path> {
    val dialog = FileDialog(null as Frame?, "Select files", FileDialog.LOAD).apply {
        isMultipleMode = true
        isVisible = true
    }
    val selected = dialog.files ?: return emptyList()
    return selected.map { it.toPath() }
}

private fun copyToClipboard(text: String) {
    val clipboard = Toolkit.getDefaultToolkit().systemClipboard ?: return
    clipboard.setContents(StringSelection(text), null)
}

private fun defaultIndexName(): String {
    val iso = DateTimeFormatter.ISO_INSTANT.format(Instant.now())
    return ("index-" + iso).replace(":", "-")
}

private fun buildChatPrompt(
    query: String,
    matches: List<SearchMatch>
): ChatPrompt {
    val builder = StringBuilder()

    if (matches.isNotEmpty()) {
        builder.appendLine("Контекстные секции:")
        matches.forEachIndexed { index, match ->
            val score = "%.3f".format(match.similarity)
            val link = buildSourceLink(match.chunk)
            builder.appendLine("Секция ${index + 1} (chunk ${match.chunk.chunkIndex}, source path = ${match.chunk.sourcePath}, score $score). Ссылка - $link:")
            builder.appendLine(match.chunk.text.trim())
            builder.appendLine("---")
        }
    } else {
        builder.appendLine("Внешний контекст отсутствует. Опирайся только на свои знания.")
    }

    builder.appendLine()
    builder.appendLine("Вопрос:")
    builder.appendLine(query)
    builder.appendLine()
    builder.appendLine("В конце ответа ОБЯЗАТЕЛЬНО!!! выведи все использованные в ответе чанки в в виде ссылки из секции(строка, которая начинается 'Ссылка - [source ...'.")

    val system = if (matches.isEmpty()) {
        "Ты — полезный помощник. Контекст не предоставлен, отвечай, опираясь только на собственные знания."
    } else {
        "Отвечай строго на основе указанного контекста; " +
            "если ответа в контексте нет, честно напиши, что информация неизвестна. " +
            "В конце ответа ОБЯЗАТЕЛЬНО!!! выведи все использованные в ответе чанки в виде ссылки из секции(строка, которая начинается 'Ссылка - [source ...'."
    }

    return ChatPrompt(system = system, user = builder.toString().trim())
}

private fun buildSourceLink(chunk: DocumentChunk): String {
    val normalizedPath = chunk.sourcePath
        .replace("\\", "/")
        .replace(" ", "%20")
    return "[source ${chunk.chunkIndex}](file://$normalizedPath#chunk-${chunk.chunkIndex})"
}

data class ChatPrompt(
    val system: String?,
    val user: String
)

private suspend fun refreshModels(
    client: OllamaClient,
    onResult: (List<OllamaModel>) -> Unit,
    onStatus: (String) -> Unit
) {
    onStatus("Fetching available models from Ollama...")
    try {
        val models = client.listLocalModels()
        onResult(models)
        onStatus("Loaded ${models.size} models from Ollama")
    } catch (ex: Exception) {
        onStatus("Failed to fetch models: ${ex.message}")
    }
}

private fun refreshSavedIndexes(
    repository: IndexRepository,
    onStatus: (String) -> Unit
): List<SavedIndex> {
    onStatus("Loading saved indexes...")
    return try {
        val loaded = repository.listSavedIndexes()
        onStatus("Loaded ${loaded.size} saved indexes")
        loaded
    } catch (ex: Exception) {
        onStatus("Failed to load indexes: ${ex.message}")
        emptyList()
    }
}

