# ResearchRAG — Self-RAG Document Chat

Upload PDFs, text or Markdown files and ask questions about them. Answers come
from a **Self-RAG loop**: the system grades its own retrieved chunks and its own
answer, and rewrites the question and tries again when the answer isn't good
enough.

---

## Features

- **Hybrid retrieval** — BM25 keyword search + Chroma vector search, merged
  with LangChain's `EnsembleRetriever`
- **Self-RAG loop** — grade chunks → generate → grade answer → rewrite query
  and retry (up to `SELF_RAG_MAX_ITER` times)
- **Parallel chunk grading** — every chunk is graded at once with `asyncio`,
  not one after another
- **Model routing** — simple questions go to a fast, cheap model; complex ones
  to a stronger model; grading always uses the fast model
- **Three answer modes** — `qa`, `code` and `explain`
- **Free local embeddings** — `all-MiniLM-L6-v2`, cached on disk so files are
  never re-embedded (falls back to OpenAI embeddings)
- **Redis answer cache** and **rate limiting** (30 queries/min, 30 uploads/hour per IP)
- Document library: list, delete one, or clear all

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI, slowapi (rate limiting) |
| RAG framework | LangChain |
| Vector store | ChromaDB |
| Keyword search | BM25 (`rank-bm25`) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` + disk cache |
| LLMs | OpenRouter (OpenAI-compatible API) |
| Cache | Redis (optional) |
| Frontend | Single `index.html` |

## How It Works

```
question
   │
   ▼
Hybrid retrieve (BM25 + vector) ──► grade every chunk in parallel ──► keep relevant
                                                                         │
                                                                         ▼
                                                               generate answer
                                                                         │
                                                                         ▼
                                                     grade answer: good? ── yes ──► return
                                                                         │ no
                                                                         ▼
                                                      rewrite question, retry (≤ max iterations)
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/upload` | Upload and index a PDF / TXT / MD file |
| `POST` | `/query` | Ask a question (`question`, `mode`, `model`, `k`) |
| `GET` | `/library` | List indexed documents and chunk count |
| `DELETE` | `/document/{doc_id}` | Remove one document |
| `DELETE` | `/library` | Clear everything |
| `GET` | `/models` | Available models |
| `GET` | `/health` | Health check |

## Getting Started

```bash
git clone https://github.com/karthikeya-kompella/RAG-CHAT-BOT.git
cd RAG-CHAT-BOT
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
OPENROUTER_API_KEY=sk-or-your-key
REDIS_URL=redis://localhost:6379/0      # optional
```

Start Redis (optional) and the API:

```bash
docker compose up -d redis
uvicorn main:app --reload --port 8000
```

Open http://127.0.0.1:8000 — the API serves the frontend.

> `docker-compose.yml` also defines an `api` service, which needs a
> `Dockerfile` (not in the repo yet).

## Author

**Karthikeya Kompella** — [GitHub](https://github.com/karthikeya-kompella) ·
[LinkedIn](https://www.linkedin.com/in/karthikeyakompella/)
