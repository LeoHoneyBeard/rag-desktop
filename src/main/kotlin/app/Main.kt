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
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.Button
import androidx.compose.material.Checkbox
import androidx.compose.material.CircularProgressIndicator
import androidx.compose.material.DropdownMenu
import androidx.compose.material.DropdownMenuItem
import androidx.compose.material.MaterialTheme
import androidx.compose.material.OutlinedButton
import androidx.compose.material.OutlinedTextField
import androidx.compose.material.Tab
import androidx.compose.material.TabRow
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
import java.time.ZoneId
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
        val indexScrollState = rememberScrollState()
        val chatListState = rememberLazyListState()
        val selectedFiles = remember { mutableStateListOf<Path>() }
        val chatHistory = remember { mutableStateListOf<ChatMessage>() }
        var isServerRunning by remember { mutableStateOf(OllamaServerManager.isRunning()) }
        var chunkSize by remember { mutableStateOf("256") }
        var overlap by remember { mutableStateOf("64") }
        var modelName by remember { mutableStateOf("mxbai-embed-large") }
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
        var activeTab by remember { mutableStateOf(AppTab.Indexing) }
        var queryText by remember { mutableStateOf("") }
        var isChatModelMenuOpen by remember { mutableStateOf(false) }
        var chatModelName by remember { mutableStateOf("qwen") }
        var isChatting by remember { mutableStateOf(false) }
        var useIndexContext by remember { mutableStateOf(true) }
        var useMostRelevant by remember { mutableStateOf(true) }
        var temperature by remember { mutableStateOf("0.3") }
        var similarityThreshold by remember { mutableStateOf("0.25") }
        var lastContextUsed by remember { mutableStateOf(false) }
        var lastContextSummary by remember { mutableStateOf("Контекст ещё не использовался") }
        var showContextPanel by remember { mutableStateOf(true) }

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

        LaunchedEffect(chatHistory.size) {
            if (chatHistory.isNotEmpty()) {
                chatListState.animateScrollToItem(chatHistory.lastIndex)
            }
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp)
        ) {
            Text("Local RAG indexer", style = MaterialTheme.typography.h5, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            TabRow(selectedTabIndex = activeTab.ordinal) {
                AppTab.entries.forEach { tab ->
                    Tab(
                        selected = activeTab == tab,
                        onClick = { activeTab = tab },
                        text = { Text(tab.title) }
                    )
                }
            }
            Spacer(Modifier.height(16.dp))
            if (activeTab == AppTab.Indexing) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .verticalScroll(indexScrollState)
                ) {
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
                            label = { Text("Chunk size (tokens)") },
                            value = chunkSize,
                            onValueChange = { chunkSize = it },
                            modifier = Modifier.weight(1f),
                            singleLine = true
                        )
                        OutlinedTextField(
                            label = { Text("Overlap (tokens)") },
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
                                    status = "Chunk size (tokens) must be a positive number"
                                    return@Button
                                }
                                if (lap == null || lap < 0) {
                                    status = "Overlap (tokens) must be zero or greater"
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
                }
            }

            if (activeTab == AppTab.Chat) {
                val sendMessage = send@{
                    val trimmedQuery = queryText.trim()
                    val indexTarget = selectedSavedIndex
                    if (trimmedQuery.isBlank()) {
                        status = "Введите вопрос или подсказку"
                        return@send
                    }
                    val model = chatModelName.ifBlank { indexTarget?.index?.model.orEmpty() }
                    if (model.isBlank()) {
                        status = "Укажите чат-модель"
                        return@send
                    }
                    val parsedThreshold = similarityThreshold.toDoubleOrNull()?.coerceIn(0.0, 1.0)
                    val userMessage = ChatMessage(role = MessageRole.USER, content = trimmedQuery)
                    chatHistory.add(userMessage)
                    val userMessageIndex = chatHistory.lastIndex
                    scope.launch {
                        isChatting = true
                        status = "Спрашиваем $model..."
                        try {
                            val tempValue = temperature.toDoubleOrNull() ?: 0.3
                            var thresholdLabel = ""
                            val matches = if (useIndexContext) {
                                val idx = indexTarget
                                if (idx == null) {
                                    status = "Выберите сохранённый индекс, чтобы использовать контекст"
                                    emptyList()
                                } else {
                                    status = if (useMostRelevant) {
                                        "Ищем самые релевантные чанки..."
                                    } else {
                                        "Берём первые найденные чанки..."
                                    }
                                    var initial = searcher.search(
                                        query = trimmedQuery,
                                        index = idx.index,
                                        topK = 3,
                                        sortBySimilarity = useMostRelevant,
                                        minSimilarity = parsedThreshold?.takeIf { it > 0.0 }
                                    )
                                    if (useMostRelevant && initial.isNotEmpty()) {
                                        initial = reRanker.rerank(trimmedQuery, initial)
                                    }
                                    thresholdLabel = parsedThreshold?.let { " (порог ${"%.2f".format(it)})" }.orEmpty()
                                    if (initial.isEmpty()) {
                                        status = "Не нашли подходящих чанков$thresholdLabel — ответим без контекста"
                                    } else {
                                        status = "Используем ${initial.size} чанков$thresholdLabel"
                                    }
                                    initial
                                }
                            } else {
                                status = "Ответим без индексного контекста (опция выключена)"
                                emptyList()
                            }
                            if (!useIndexContext) {
                                lastContextUsed = false
                                lastContextSummary = "Контекст отключён — ответ без ссылок"
                            } else if (matches.isEmpty()) {
                                lastContextUsed = false
                                lastContextSummary = "Ответ без индексного контекста"
                            } else {
                                lastContextUsed = true
                                lastContextSummary = "Используем ${matches.size} чанков${if (thresholdLabel.isNotEmpty()) thresholdLabel else ""}"
                            }
                            if (userMessageIndex in chatHistory.indices) {
                                chatHistory[userMessageIndex] = chatHistory[userMessageIndex].copy(chunks = matches)
                            }
                            val previousHistory = if (userMessageIndex > 0) chatHistory.dropLast(1) else emptyList()
                            val prompt = buildChatPrompt(
                                query = trimmedQuery,
                                matches = matches,
                                history = previousHistory
                            )
                            val answer = chatClient.ask(
                                model = model,
                                messages = prompt.messages,
                                system = prompt.system,
                                temperature = tempValue
                            )
                            chatHistory.add(
                                ChatMessage(
                                    role = MessageRole.ASSISTANT,
                                    content = answer.trim(),
                                    chunks = matches
                                )
                            )
                            status = "LLM ответила, длина ${answer.length} символов"
                            queryText = ""
                        } catch (ex: Exception) {
                            status = "Не удалось получить ответ: ${ex.message}"
                        } finally {
                            isChatting = false
                        }
                    }
                }

                Column(modifier = Modifier.fillMaxSize()) {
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
                    Spacer(Modifier.height(8.dp))
                    Column {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(
                                checked = useIndexContext,
                                onCheckedChange = {
                                useIndexContext = it
                                    if (!it) {
                                        lastContextUsed = false
                                        lastContextSummary = "Контекст отключён — ответ без ссылок"
                                    }
                                }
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
                    OutlinedTextField(
                        label = { Text("Мин. схожесть (0..1)") },
                        value = similarityThreshold,
                        onValueChange = { similarityThreshold = it },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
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
                    Spacer(Modifier.height(12.dp))
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                    ) {
                        if (chatHistory.isEmpty()) {
                            Box(
                                modifier = Modifier.fillMaxSize(),
                                contentAlignment = Alignment.Center
                            ) {
                                Text("Пока нет сообщений")
                            }
                        } else {
                            LazyColumn(
                                modifier = Modifier.fillMaxSize(),
                                state = chatListState,
                                verticalArrangement = Arrangement.spacedBy(12.dp)
                            ) {
                                items(chatHistory) { message ->
                                    ChatBubble(message)
                                }
                            }
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    val summaryColor = if (lastContextUsed) Color(0xFF2E7D32) else Color(0xFFEF6C00)
                    Text(lastContextSummary, color = summaryColor, fontWeight = FontWeight.Medium)
                    Spacer(Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Button(
                            onClick = {
                                chatHistory.clear()
                                queryText = ""
                                lastContextUsed = false
                                lastContextSummary = "История очищена"
                                status = "История чата очищена"
                            }
                        ) {
                            Text("Очистить чат")
                        }
                        Text(
                            "Сообщений: ${chatHistory.size}",
                            style = MaterialTheme.typography.caption
                        )
                    }
                    Spacer(Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Checkbox(
                            checked = showContextPanel,
                            onCheckedChange = { showContextPanel = it }
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Показывать детали использованных чанков")
                    }
                    if (showContextPanel && chatHistory.any { it.role == MessageRole.ASSISTANT && it.chunks.isNotEmpty() }) {
                        Spacer(Modifier.height(8.dp))
                        val latestAssistantChunks = chatHistory
                            .asReversed()
                            .firstOrNull { it.role == MessageRole.ASSISTANT && it.chunks.isNotEmpty() }
                            ?.chunks
                            .orEmpty()
                        if (latestAssistantChunks.isNotEmpty()) {
                            SelectedChunksBox(matches = latestAssistantChunks)
                        } else {
                            Text("Чанков для отображения нет", style = MaterialTheme.typography.caption)
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    ChatInputBar(
                        query = queryText,
                        onQueryChange = { queryText = it },
                        onSend = sendMessage,
                        isChatting = isChatting
                    )
                }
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
private fun SelectedChunksBox(matches: List<SearchMatch>) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(max = 240.dp)
            .background(Color(0xFFF1F8E9))
            .padding(12.dp)
    ) {
        Text("Чанки (${matches.size})", fontWeight = FontWeight.Medium)
        Spacer(Modifier.height(8.dp))
        LazyColumn(
            modifier = Modifier.fillMaxWidth()
        ) {
            items(matches) { match ->
                Column(modifier = Modifier.padding(bottom = 10.dp)) {
                    val score = "%.3f".format(match.similarity)
                    val paragraphInfo = match.chunk.metadata?.let { meta ->
                        if (meta.paragraphStart != null && meta.paragraphEnd != null) {
                            "Параграфы ${meta.paragraphStart}-${meta.paragraphEnd}"
                        } else null
                    }
                    val hierarchy = match.chunk.metadata?.headingHierarchy?.takeIf { it.isNotEmpty() }
                    val contentType = match.chunk.metadata?.contentType
                    val tags = match.chunk.metadata?.tags?.takeIf { it.isNotEmpty() }
                    Text(
                        buildString {
                            append("Чанк ${match.chunk.chunkIndex} · score $score")
                            if (!paragraphInfo.isNullOrBlank()) append(" · ").append(paragraphInfo)
                            if (!contentType.isNullOrBlank()) append(" · тип ").append(contentType)
                        },
                        fontWeight = FontWeight.SemiBold
                    )
                    Text("Источник: ${chunkLabel(match.chunk)}", style = MaterialTheme.typography.caption)
                    hierarchy?.let {
                        Spacer(Modifier.height(2.dp))
                        Text("Разделы: ${it.joinToString(" > ")}", style = MaterialTheme.typography.caption)
                    }
                    tags?.let {
                        Spacer(Modifier.height(2.dp))
                        Text("Теги: ${it.joinToString()}", style = MaterialTheme.typography.caption)
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(match.chunk.text.trim())
                }
            }
        }
    }
}

@Composable
private fun ChatInputBar(
    query: String,
    onQueryChange: (String) -> Unit,
    onSend: () -> Unit,
    isChatting: Boolean
) {
    Column {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Bottom
        ) {
            OutlinedTextField(
                value = query,
                onValueChange = onQueryChange,
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = 64.dp),
                placeholder = { Text("Введите сообщение...") },
                maxLines = 4
            )
            Spacer(Modifier.width(8.dp))
            Button(
                onClick = onSend,
                enabled = query.isNotBlank() && !isChatting
            ) {
                Text("Отправить")
            }
        }
        if (isChatting) {
            Spacer(Modifier.height(6.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End,
                verticalAlignment = Alignment.CenterVertically
            ) {
                CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                Spacer(Modifier.width(6.dp))
                Text("Ждём ответ...", style = MaterialTheme.typography.caption)
            }
        }
    }
}

@Composable
private fun ChatBubble(message: ChatMessage) {
    val isUser = message.role == MessageRole.USER
    val bubbleColor = if (isUser) Color(0xFFDCF8C6) else Color.White
    val alignment = if (isUser) Arrangement.End else Arrangement.Start

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = alignment
    ) {
        Column(
            modifier = Modifier
                .widthIn(max = 520.dp)
                .background(bubbleColor, RoundedCornerShape(16.dp))
                .padding(12.dp)
        ) {
            Text(
                if (isUser) "Вы" else "Ассистент",
                fontWeight = FontWeight.SemiBold,
                color = Color(0xFF424242)
            )
            Spacer(Modifier.height(4.dp))
            Text(message.content)
            Spacer(Modifier.height(6.dp))
            Text(
                formatTimestamp(message.timestamp),
                style = MaterialTheme.typography.caption
            )
        }
    }
}

private val historyTimeFormatter =
    DateTimeFormatter.ofPattern("HH:mm:ss").withZone(ZoneId.systemDefault())

private fun formatTimestamp(instant: Instant): String = historyTimeFormatter.format(instant)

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
    matches: List<SearchMatch>,
    history: List<ChatMessage>
): ChatPrompt {
    val messages = history.map { message ->
        ChatPromptMessage(
            role = message.role.apiRole(),
            content = message.content
        )
    }.toMutableList()

    val builder = StringBuilder()
    if (matches.isNotEmpty()) {
        builder.appendLine(
            "Ниже перечислены фрагменты из локального индекса." +
                "Если факт не подтверждён фрагментом, лучше честно напиши, что информации нет. В конце ответа добавь отдельный раздел \"Источники:\" и перечисли ссылки на использованные фрагменты в формате [N · файл · заголовок], где N — номер из списка ниже, в порядке их появления, без повторов. " +
                "Не придумывай новые номера или ссылки; если понадобился фрагмент, но ссылку дать не можешь, лучше не используй его."
        )
        matches.forEachIndexed { index, match ->
            val score = "%.3f".format(match.similarity)
            val label = chunkLabel(match.chunk)
            val link = buildSourceLink(match.chunk)
            builder.appendLine("Фрагмент ${index + 1} (оценка $score, $label)")
            builder.appendLine("Ссылка: $link")
            builder.appendLine(match.chunk.text.trim())
            builder.appendLine("---")
        }
    }
    builder.appendLine()
    builder.appendLine("Вопрос пользователя:")
    builder.appendLine(query)

    val userContent = builder.toString().trim()
    messages += ChatPromptMessage(role = "user", content = userContent)

    val system = if (matches.isEmpty()) {
        "Ты — дружелюбный русскоязычный помощник. У тебя нет дополнительного контекста, поэтому отвечай кратко и честно без выдумок."
    } else {
        "Ты — дружелюбный помощник. Строго опирайся только на переданные фрагменты. Важно: самое главное правило - В конце ОБЯЗАТЕЛЬНО добавь раздел 'Источники:' и перечисли только реально использованные фрагменты в виде ссылки [N · файл · заголовок] без повторов. Если ни один фрагмент не подошёл, напиши 'Источники: нет' и объясни, что данных недостаточно."
    }

    return ChatPrompt(system = system, messages = messages)
}

private fun buildSourceLink(chunk: DocumentChunk): String {
    val normalizedPath = chunk.sourcePath
        .replace("\\", "/")
        .replace(" ", "%20")
    val label = chunkLabel(chunk)
    return "[$label](file://$normalizedPath#chunk-${chunk.chunkIndex})"
}

private fun chunkLabel(chunk: DocumentChunk): String {
    val file = chunkFileName(chunk.sourcePath)
    val heading = chunkHeading(chunk)
    return "${chunk.chunkIndex} · $file · $heading"
}

private fun chunkFileName(path: String): String {
    val normalized = path.replace("\\", "/")
    return normalized.substringAfterLast('/', normalized)
}

private fun chunkHeading(chunk: DocumentChunk): String {
    val direct = chunk.metadata?.heading?.takeIf { it.isNotBlank() }?.trim()
    if (!direct.isNullOrBlank()) return direct
    val hierarchy = chunk.metadata?.headingHierarchy?.lastOrNull()?.takeIf { it.isNotBlank() }
    return hierarchy ?: "без заголовка"
}

data class ChatPrompt(
    val system: String?,
    val messages: List<ChatPromptMessage>
)

data class ChatPromptMessage(
    val role: String,
    val content: String
)

data class ChatMessage(
    val role: MessageRole,
    val content: String,
    val timestamp: Instant = Instant.now(),
    val chunks: List<SearchMatch> = emptyList()
)

enum class MessageRole {
    USER,
    ASSISTANT
}

private fun MessageRole.apiRole(): String = when (this) {
    MessageRole.USER -> "user"
    MessageRole.ASSISTANT -> "assistant"
}

private enum class AppTab(val title: String) {
    Indexing("Indexing"),
    Chat("Chat")
}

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

