# PolicyLens

PolicyLens lets you upload a policy document, ask questions about it, and see the passages behind each answer. The React interface connects to a FastAPI backend that searches the selected document. The original Streamlit interface is available for testing and comparing document processing.

## Features

- Upload a PDF with selectable text or a UTF-8 TXT file up to 10 MiB. Choose a file or drag it into the document sidebar.
- Keep multiple documents available and switch between them. Questions search the selected document.
- See numbered sources with supporting text, PDF page numbers, and a section heading when available.
- Review separate conversations for each document, start a new chat, and switch between light and dark mode.
- Use Swagger UI to test the HTTP API, including a search endpoint that returns supporting passages without generating an answer.

## Quick start

You need Python 3.11 or 3.12, Node.js 22 with npm, and an OpenAI API key with access to the configured models. Run the backend and frontend in separate terminals.

### 1. Start the backend

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Open the root `.env` and enter your key on the `OPENAI_API_KEY=` line. Then start FastAPI:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
# Set OPENAI_API_KEY in .env before starting the server.
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Check [API health](http://127.0.0.1:8000/api/health) for `{"status":"ok"}`. Opening the backend root redirects to [Swagger UI](http://127.0.0.1:8000/docs). The health endpoint checks the server process without calling OpenAI.

### 2. Start the frontend

In a second terminal, from the project root:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

On macOS or Linux, use `npm` in place of `npm.cmd`. Open [PolicyLens](http://localhost:5173).

### 3. Try a question

1. Upload [sample_policy.txt](sample_policy.txt) and wait for **Ready to use**.
2. Ask “Who approves international travel?” Press **Enter** to send or **Shift+Enter** to add a line break.
3. Expand a card under **Sources** to read the supporting policy text.
4. Ask “What is the meal reimbursement limit?” to try a question the sample policy does not answer.
5. Select **New chat** to clear the conversation for the selected document. Use a document’s options menu to delete it.

## Configuration

| Setting | Where to set it | Default or purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Root `.env`, `backend/.env`, or server environment | Required for uploading and asking questions. |
| `OPENAI_CHAT_MODEL` | Backend environment | `gpt-4.1-mini` |
| `CORS_ORIGINS` | Backend environment | Comma-separated list. Defaults to `http://localhost:5173,http://127.0.0.1:5173`. |
| `VITE_API_URL` | `frontend/.env` | `http://127.0.0.1:8000`. Use the backend base URL without `/api`. |

Environment variables set in the shell take precedence over `backend/.env`, followed by the root `.env`. Copy [frontend/.env.example](frontend/.env.example) to `frontend/.env` only if you need to change the API URL. Restart the affected server after changing its environment. Keep API keys in the backend environment. Vite exposes `VITE_*` values to the browser.

## API reference

The request and response schemas are available in [Swagger UI](http://127.0.0.1:8000/docs) and at [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).

| Method | Endpoint | Result |
| --- | --- | --- |
| GET | `/api/health` | Server status. |
| POST | `/api/documents/upload` | Accepts multipart field `file`. Returns document details and a UUID with status 201. |
| GET | `/api/documents` | Lists prepared documents. |
| GET | `/api/documents/{document_id}` | Returns filename, size, creation time, chunk count, fallback status, and indexing time. |
| DELETE | `/api/documents/{document_id}` | Removes the document and both indexes. Returns 204. |
| POST | `/api/chat` | Returns an answer, sources cited in the answer, and timing and retrieval diagnostics. |
| POST | `/api/search` | Returns ranked passages and diagnostics without generating an answer. |
| GET | `/api/documents/{document_id}/chunks` | Returns chunk text, headings, metadata, and preprocessing details. |

Run this from the project root in PowerShell to upload and ask a question:

```powershell
$base = 'http://127.0.0.1:8000/api'
$doc = curl.exe --fail --silent --show-error -F 'file=@sample_policy.txt' "$base/documents/upload" | ConvertFrom-Json
$body = @{ document_id = $doc.document_id; question = 'Who approves international travel?' } | ConvertTo-Json
Invoke-RestMethod -Uri "$base/chat" -Method Post -ContentType 'application/json' -Body $body
```

Use the same JSON body with `/api/search` to inspect candidate passages. `selected_count` gives the number of top-ranked passages used for answer generation. Source numbers correspond to references in the answer. PDF pages are one-based, spanning passages include an end page, and TXT page fields are null.

Common responses include 404 for a missing document UUID, 413 for oversized uploads, 415 for unsupported file types, and 422 for invalid inputs or unreadable documents. The request question has a 4,000-character limit.

## Architecture

| Path | Responsibility |
| --- | --- |
| `frontend/src/pages/`, `frontend/src/components/` | React workspace, document sidebar, question composer, Markdown answers, and expandable source cards. |
| `frontend/src/hooks/`, `frontend/src/services/`, `frontend/src/types.ts` | Document and chat state, HTTP calls, and TypeScript API types. |
| `backend/main.py`, `backend/config.py` | FastAPI setup and configuration for models, retrieval, file limits, and allowed origins. |
| `backend/api/`, `backend/schemas/` | HTTP routing and Pydantic models. |
| `backend/services/` | Document lifecycle, per-document indexes, search, chat, and diagnostics. |
| `backend/rag/` | Document loading, preprocessing, chunking, embeddings, hybrid search, reranking, and answer generation. |
| `backend/tests/` | API tests, RAG unit tests, and retrieval comparisons. |
| `app.py` | Streamlit interface using the shared RAG code. |

### How a question is answered

1. **Extract and clean.** PyPDF and PyMuPDF provide text, page numbers, and PDF layout information. Section-aware preprocessing removes recurring margin text, page labels, and recognizable contents entries.
2. **Split.** Section-aware chunking uses headings and recursively splits longer sections. It defaults to 1,200 characters with up to 200 characters of overlap, and falls back to page-local recursive splitting when needed.
3. **Index.** Each document gets its own normalized FAISS index using `text-embedding-3-small` and its own BM25 keyword index. These indexes are built on upload and reused across questions.
4. **Search and rerank.** FAISS and BM25 each retrieve up to 12 candidates. Reciprocal Rank Fusion combines their rankings using constant 60. A local CPU cross-encoder, `cross-encoder/ms-marco-MiniLM-L6-v2`, reranks up to 12 combined results. The top four passages go to the answer model. If reranking fails, the original fused order is used.
5. **Answer with sources.** The model receives the current question and numbered passages. The backend validates citation numbers and returns a fallback when evidence is unavailable or citation labels are invalid.

Tune chunk sizes, retrieval depth, reranking, and model settings in [backend/config.py](backend/config.py).

## Storage and privacy

- FastAPI keeps documents and indexes in memory for one server process. Use a single worker for local development. Restarting the server clears the document list. Each upload receives a new UUID.
- The browser holds conversations in memory by document. Refreshing the page clears chat history. Every API question is independent and sends the current question and document ID.
- Document text and questions are sent to OpenAI to create embeddings. Answer generation sends the question and selected passages to OpenAI. Reranking runs locally.
- The local API has no user authentication. The startup command binds it to loopback. Keep local settings and secrets out of Git.

## Tests and production build

From the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -p compare_chunking.py -v
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -p compare_reranking.py -v
```

The main suite covers extraction, preprocessing, chunking, retrieval, citation validation, and HTTP behavior without live OpenAI calls. The chunking comparison uses deterministic embeddings. The reranking comparison uses the real local cross-encoder and may download its weights on first use.

To type-check and build the React app:

```powershell
cd frontend
npm.cmd run build
```

Vite writes the static build to `frontend/dist/`. The build uses the API URL set at build time. If you serve it from another origin, configure both the API URL and the backend’s allowed origins.

## Streamlit comparison

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload a policy and select **Prepare document**. The sidebar lets you compare normal recursive chunking with the default section-aware strategy. **Chunking details** and **Retrieval details** show how the document was split and how passages were ranked. Streamlit maintains its own document state.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The frontend cannot connect | Open the health endpoint, confirm `VITE_API_URL` points to the running backend, and check that `CORS_ORIGINS` includes the exact frontend origin and port. |
| Upload or chat fails with an OpenAI error | Check credentials, model access, and account limits. Restart the backend after changing its environment. |
| A PDF has no readable text | Try selecting text in a PDF viewer. For a scanned document, apply OCR before uploading. Upload an unlocked copy of password-protected PDFs. |
| The first answer is slow | The cross-encoder may be downloading weights or loading them into memory. Subsequent questions reuse the loaded model. |
| Documents disappeared | Restarting the backend clears the in-memory indexes. Upload the documents again. |
| The answer cannot be verified | Check whether the selected document contains the rule and try a question that names the relevant policy topic. |

## Publishing the source to GitHub

The project's ignore rules exclude local environment files, virtual environments, dependencies, caches, build output, and local upload artifacts. Commit the example environment files and the frontend package lockfile. Before committing, run `git diff --cached --name-only` and check the staged file list for credentials and private documents. If a secret has already been pushed, revoke it and create a new one.

