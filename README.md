# Policy Document Q&A

A FastAPI backend and Streamlit regression app that answer policy questions using LangChain, OpenAI, and hybrid retrieval with FAISS and BM25. It accepts text-based PDFs and UTF-8 text files.

## Setup

Use Python 3.11 or 3.12. From the project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `OPENAI_API_KEY` in `.env`. Keep the file private. The `OPENAI_CHAT_MODEL` setting is optional and defaults to `gpt-4.1-mini`. Environment variables already set in the shell take precedence.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` for the pip and Streamlit commands and `cp -n .env.example .env` to create the settings file.

## React frontend

PolicyLens is the React interface for uploading documents, asking questions, and reviewing citations. Start FastAPI on port 8000 using the command below. In a second terminal, from the project root:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open [PolicyLens](http://localhost:5173). On macOS or Linux, use `npm` in place of `npm.cmd`. Use Node.js 22. The default API URL is `http://127.0.0.1:8000`. To use a different backend, copy `frontend/.env.example` to `frontend/.env`, set `VITE_API_URL`, and restart Vite. If you serve the frontend from a different origin, add it to the backend's `CORS_ORIGINS`. Keep OpenAI credentials in the backend environment.

Upload a PDF or TXT file and wait for indexing. Select a document, then press Enter to ask a question or Shift+Enter for a line break. Open a citation to inspect the policy excerpt. Switching documents restores their individual chats for the current browser session. New Chat clears the selected conversation, and reloading the page clears every conversation. Appearance switches between light and dark.

From `frontend/`, run `npm.cmd run build` to type-check and create the production bundle in `dist/`.

## FastAPI backend

From the project root, start a single server process:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs), or check `GET /api/health`. The health endpoint checks whether the server is running and makes no model calls. A project-root `.env` still works. You can also put the file in `backend/.env`. Shell variables take precedence, followed by `backend/.env` and then the root file. CORS allows the React dev server on localhost and 127.0.0.1 port 5173 by default. Set `CORS_ORIGINS` to a comma-separated list to change this.

| Method and path | Input and result |
| --- | --- |
| `GET /api/health` | Server status |
| `POST /api/documents/upload` | Multipart `file` (PDF or UTF-8 TXT, up to 10 MiB). Returns 201 with a document UUID, chunk count and indexing latency. |
| `GET /api/documents` | List indexed documents. |
| `GET /api/documents/{document_id}` | Get document metadata. |
| `DELETE /api/documents/{document_id}` | Remove the document, FAISS index and BM25 index. Returns 204. |
| `POST /api/chat` | Submit a document UUID and question. Returns an answer, citations referenced in the answer, and latency measurements. |
| `POST /api/search` | Submit the same JSON as chat. Returns ranked candidates with RRF and cross-encoder scores. |
| `GET /api/documents/{document_id}/chunks` | Get excerpts, page metadata, heading hierarchy, removed lines and chunking fallback details. |

Try uploading `sample_policy.txt` in Swagger. Copy the returned UUID into the JSON body for chat or search.

```json
{
  "document_id": "00000000-0000-0000-0000-000000000000",
  "question": "Who approves international travel?"
}
```

Replace the example UUID with the upload's UUID. For search, `selected_count` identifies how many of the first ranked results would be sent to the answer model. Citations use one-based PDF page numbers and include the end page of spanning excerpts. Page values for TXT files are null.

The API stores documents and indexes in memory for that server process. Each successful upload gets a new UUID, including repeated uploads of the same file. A restart clears all documents, so reupload after restarting. Use one worker because each process has its own registry. Keep the development server local. Every question is independent, and the API stores no conversation history.

## Streamlit regression app

The original Streamlit interface uses the same RAG package and keeps its own index for the current browser session.

## Use the app

Upload one PDF or TXT file, select **Prepare document**, and then ask a question. Match the numbers in the answer to the excerpts under **Cited sources**. Each source shows its filename and PDF page when available. PDFs need selectable text. Scanned PDFs require OCR before upload.

Use the sidebar to choose **Section-Aware Recursive Chunking** (the default) or **Normal Recursive Chunking**. Changing modes clears the current answer and both indexes. Select **Prepare document** to build the indexes for the selected mode. Open **Chunking details** to compare detected headings, section and chunk counts, mean chunk size, fallback status, and the text and metadata of individual chunks.

Section-aware mode removes recurring PDF margin text and page labels before heading detection. It also excludes recognizable entries under a contents label. The document title is kept in chunk metadata when available from the PDF or inferred from a prominent recurring header. **Chunking details** lists removed text and original page numbers. Normal mode provides an unprocessed baseline.

For a demo, upload `sample_policy.txt` and ask who approves international travel. Ask for a meal reimbursement limit to try a question the sample doesn't answer.

## Architecture

The FastAPI entry point is `backend/main.py`. Routes live in `backend/api/`, Pydantic contracts in `backend/schemas/`, and document and question services in `backend/services/`.

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit upload, indexing controls, session state, questions, and citation display |
| `backend/config.py` | Loads `.env` and defines model, chunking, retrieval, and request settings |
| `backend/rag/document_loader.py` | Extracts source text, filename and page metadata, and reads PDF typography and layout with PyMuPDF |
| `backend/rag/preprocessing.py` | Detects repeated margin text, page labels and contents entries before section detection |
| `backend/rag/section_detector.py` | Detects headings and groups text under the active hierarchy, including across PDF pages |
| `backend/rag/chunking.py` | Splits sections recursively and emits heading prefixes, stable chunk IDs, page ranges, and diagnostics |
| `backend/rag/embeddings.py` | Initializes OpenAI embeddings for document chunks and questions |
| `backend/rag/vector_store.py` | Embeds chunks and indexes normalized vectors with FAISS |
| `backend/rag/retriever.py` | Builds the BM25 keyword index and combines keyword and FAISS rankings using Reciprocal Rank Fusion |
| `backend/rag/reranker.py` | Caches the local cross-encoder, scores candidates in one batch, and reports ranks and fallback status |
| `backend/rag/llm.py` | Initializes the configured OpenAI chat model |
| `backend/rag/prompts.py` | Defines the grounding instructions, citation format, and fallback response |
| `backend/rag/rag_chain.py` | Coordinates indexing, retrieval, LCEL answer generation, and citation validation |
| `backend/rag/hybrid_search.py` | Fuses the FAISS and BM25 rankings |

## RAG workflow

1. Write the upload to a temporary file for `PyPDFLoader` or `TextLoader`. Keep the original filename and one-based PDF page numbers in metadata, then remove the temporary file.
2. Detect logical sections using numbering patterns, title cues, and PDF layout. PDF detection compares text size with the document's typical body size and also considers boldness, line spacing, block boundaries, and indentation. TXT detection uses numbering, Markdown headings, and isolated title-like lines. Each section owns its introductory text and continues across pages until a new heading. Keep a section intact when it fits, or recursively split at paragraph, line, sentence, and word boundaries. The default limit is 1,200 characters including the heading prefix, with up to 200 characters of body overlap within a section. If heading detection fails or the heading prefix cannot fit, use page-local recursive splitting.
3. Embed the chunks with `text-embedding-3-small` for FAISS and use their tokens to build the BM25 index locally. The browser session reuses both indexes across questions and reruns. Removing or replacing the upload clears the indexes.
4. Rank up to 12 candidates each by vector cosine similarity and BM25 keyword relevance. [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) adds `1 / (60 + rank)` from each ranking that includes a chunk, with ranks starting at one. It selects up to 12 unique chunks for reranking. Adjust the search depth and fused pool size together with `RETRIEVAL_CANDIDATES`. The optional `RETRIEVAL_MIN_SIMILARITY` cutoff applies to vector results only.
5. The local cross-encoder scores all question–chunk pairs in one call. By default, `cross-encoder/ms-marco-MiniLM-L6-v2` uses a batch size of 16 and truncates inputs at 512 tokens. The top four chunks go to the answer model. If loading or scoring fails, the top four RRF results are used. **Retrieval details** shows original ranks, cross-encoder scores, final ranks, and latency, including initial loading on the first question. Set `RERANKING_ENABLED`, `RERANKER_MODEL`, `RERANKER_BATCH_SIZE`, `RERANKER_MAX_LENGTH`, and `RETRIEVAL_TOP_K` in `config.py`.
6. Send the question and numbered excerpts through a LangChain prompt, chat model, and text parser. The app returns a fallback if evidence is unavailable or citation labels are missing or invalid. The model judges whether each excerpt supports the claim. The app validates citation numbers.

Document chunks and questions are sent to OpenAI for embedding. The question and retrieved excerpts are also sent to OpenAI for answer generation. The index is held in memory and must be rebuilt after restarting the server.

Reranking itself runs on the local CPU. The first use downloads the public model weights if they are missing from the Hugging Face cache and loads the model once per process. After resolving an initialization failure, restart Streamlit to retry the load.

Set `CHUNK_SIZE`, `CHUNK_OVERLAP`, `SECTION_AWARE_CHUNKING`, and `PRESERVE_HEADING_HIERARCHY` in `config.py`. With hierarchy prefixes disabled, chunks still include the immediate heading and retain the full path in metadata. PDF page ranges refer to the body text present in each chunk. Repeated text that makes overlap offsets ambiguous is split at page boundaries within the same section. Heading detection is heuristic, so plain-text numbered lists with title-like items and PDFs with complex layouts can be ambiguous.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

The tests cover document loading, hierarchy, fallback, size and overlap, page attribution, hybrid retrieval, and citations without OpenAI calls. The HTTP tests also cover document isolation, index reuse, independent questions, validation, and Swagger.

Compare RRF retrieval with and without the real local cross-encoder using:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -p compare_reranking.py -v
```

This benchmark uses the bundled travel policy plus synthetic distractor sections, hand-labeled questions, BM25, and deterministic token vectors in FAISS. It reports Hit@1, Hit@4, mean reciprocal rank at four, and warm local retrieval latency. It measures retrieval on those samples without OpenAI calls or answer generation.

Run the offline comparison with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -p compare_chunking.py -v
```

The comparison uses the bundled travel TXT policy and a generated two-page eligibility PDF, with BM25 and deterministic token vectors in FAISS. For both travel questions, both strategies ranked a chunk containing the expected evidence first. Section-aware chunking produced four more focused chunks averaging 104 characters, while normal chunking produced one 419-character chunk. For the PDF question, both strategies surfaced the expected evidence across the retrieved chunks. Section-aware chunking kept the rule and its exception together in one first-ranked chunk, while normal chunking split them across two pages. These three examples test retrieval coverage and context grouping. They do not measure OpenAI semantic retrieval or answer quality.
