# Desktop RAG Indexer

Compose Desktop application that builds a local Retrieval-Augmented Generation (RAG) index from arbitrary text files. It chunkifies each document, calls a local Ollama embedding model, and stores the resulting vectors + metadata inside JSON files under `indexes/`.

## Requirements
- JDK 17+
- Local Ollama service running (default `http://localhost:11434`) with an embedding-capable model pulled, e.g. `ollama pull nomic-embed-text`
- Gradle 8+ (or use the Gradle wrapper if you add one)

## Running
```bash
# from repository root
gradle run   # or ./gradlew run if you add the wrapper
```
This launches a desktop window named "RAG Indexer".

## Workflow
1. Click **Add files** and pick any UTF-8 text sources (README, markdown, code, etc.) or PDFs (text is extracted via PDFBox).
2. Tune chunk size/overlap (words) and click **Refresh models** to fetch available Ollama models, then choose one from the dropdown (or type the name manually).
3. Provide an index name. The output will be written to `indexes/<index-name>.json`.
4. Press **Build index**. Progress and errors appear inside the status box and in a snackbar toast when finished.
5. To chat, open **Chat with indexed data**: reload the list, pick an index (optional), type your question, choose whether to include the index context, toggle **Most relevant** if needed, pick a chat-capable model (e.g., `qwen`) and hit **Ask LLM**. The answer, context chunks, and Markdown citations back to the original files appear inline.

Each chunk is embedded sequentially via Ollama's `/api/embeddings` endpoint. The UI prevents concurrent runs and keeps previously selected files until cleared.

### Why the chunks are useful
- Text is split adaptively by paragraphs/headings so metadata (heading, paragraph range, token count) is preserved.
- Selected chunks are displayed under the chat controls so you always see what context was forwarded to the LLM.
- When **Most relevant** is enabled, retrieved chunks pass through an extra re-ranking pass (token overlap + heading match) before the prompt is compiled.

## Index format
Saved JSON files follow the schema defined in `DocumentIndex`:
- `name`, `model`, `chunkSize`, `chunkOverlap`, `createdAt`
- `items`: array of chunks, each containing `sourcePath`, `chunkIndex`, raw `text`, and the floating-point `embedding` vector

These files can be loaded later to perform similarity search (e.g., compute query embedding and run cosine similarity in-memory).

## Built-in chat
- Click **Reload indexes** to scan the `indexes/` folder and pick the desired JSON index (or leave unselected if you want to ask without context).
- Enter a natural-language query, decide whether to keep the "Use index context" checkbox enabled, toggle **Most relevant** if you want similarity-based ranking + re-ranking, and set the **Chat model** field to the Ollama model you want to use (defaults to the model stored in the index, if any). Then click **Ask LLM**. The app sends your question-with or without chunked context-to `/api/generate` and shows which chunks were used, along with the Markdown links the LLM is instructed to cite.
- The answer appears under the button so you can copy/paste it or iterate on the conversation by tweaking the prompt and context toggle.

## Next steps
- Add cached embeddings or parallel requests for large corpora
- Integrate a lightweight ANN search structure (HNSW, IVF) once the dataset grows
- Extend file importers (PDF parsing, HTML, etc.) and add preview of stored indexes inside the UI
