"""
ResearchRAG — FastAPI backend
Rate limiting: slowapi (per-IP, per-endpoint)
Cache: Redis (persistent, TTL-based) with in-memory dict fallback
Latency: X-Timing-* response headers on every /query call
"""

import os
import json
import uuid
import hashlib
import logging
import time
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv

DOTENV_PATH = Path(__file__).parent / ".env"
EXAMPLE_PATH = Path(__file__).parent / ".env.example"
if not DOTENV_PATH.exists() and EXAMPLE_PATH.exists():
    example_text = EXAMPLE_PATH.read_text(encoding="utf-8")
    with DOTENV_PATH.open("w", encoding="utf-8") as f:
        for line in example_text.splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                f.write("OPENROUTER_API_KEY=\n")
            else:
                f.write(line + "\n")
    print("Created .env from .env.example. Please add your OPENROUTER_API_KEY to .env.")
load_dotenv(dotenv_path=DOTENV_PATH)

from rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Rate limiter ──────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="ResearchRAG API", version="2.0.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./data/uploads"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "./data/chroma_db"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))  # 1 hour default

_engine: Optional[RAGEngine] = None


# ── Redis cache with graceful fallback to dict ────────────────────────────────

class Cache:
    """
    Tries Redis first (persistent, survives restarts, shared across workers).
    Falls back to an in-memory dict if Redis isn't running.
    Swap Redis URL in .env: REDIS_URL=redis://localhost:6379/0
    """

    def __init__(self):
        self._redis = None
        self._fallback: dict = {}
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        try:
            import redis as redis_lib
            r = redis_lib.Redis.from_url(redis_url, socket_connect_timeout=2)
            r.ping()
            self._redis = r
            log.info(f"Cache: Redis connected at {redis_url}")
        except Exception as e:
            log.warning(f"Cache: Redis unavailable ({e}) — using in-memory dict fallback")

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

    def get(self, key: str) -> Optional[dict]:
        if self._redis:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        return self._fallback.get(key)

    def set(self, key: str, value: dict, ttl: int = CACHE_TTL_SECONDS):
        if self._redis:
            try:
                self._redis.setex(key, ttl, json.dumps(value))
                return
            except Exception:
                pass
        # In-memory: no TTL enforcement (acceptable for fallback)
        self._fallback[key] = value

    def delete_pattern(self, pattern: str):
        """Used to invalidate cache after document changes."""
        if self._redis:
            try:
                keys = self._redis.keys(pattern)
                if keys:
                    self._redis.delete(*keys)
                return
            except Exception:
                pass
        self._fallback.clear()  # can't pattern-match dict keys, just clear all

    def size(self) -> int:
        if self._redis:
            try:
                return self._redis.dbsize()
            except Exception:
                pass
        return len(self._fallback)


_cache = Cache()


# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    global _engine
    log.info("Starting ResearchRAG v2...")
    _engine = RAGEngine(chroma_dir=str(CHROMA_DIR))
    log.info(f"Ready. Cache backend: {_cache.backend}")


# ── Models ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    mode: str = "qa"            # qa | code | explain
    model: str = "openai/gpt-4o"
    k: int = 6

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    cached: bool = False
    model: str
    timing: dict = {}           # retrieval_ms, grading_ms, generation_ms, total_ms, iterations

class DocumentInfo(BaseModel):
    id: str
    filename: str
    chunks: int
    size_kb: float

class LibraryResponse(BaseModel):
    documents: List[DocumentInfo]
    total_chunks: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "ResearchRAG API v2", "docs": "/docs"}


@app.post("/upload", response_model=DocumentInfo)
@limiter.limit("30/hour")           # 30 uploads per IP per hour
async def upload_document(request: Request, file: UploadFile = File(...)):
    """Upload PDF/TXT/MD and index it. Rate limited: 30/hour per IP."""
    if not file.filename:
        raise HTTPException(400, "No filename")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, f"Unsupported type: {ext}")

    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 50MB)")

    doc_id    = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{doc_id}_{file.filename}"
    save_path.write_bytes(content)

    try:
        chunks = _engine.index_file(str(save_path), doc_id, file.filename)
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Indexing failed: {e}")

    # Invalidate all cached answers (new docs may change answers)
    _cache.delete_pattern("query:*")

    return DocumentInfo(
        id=doc_id,
        filename=file.filename,
        chunks=chunks,
        size_kb=round(len(content) / 1024, 1),
    )


@app.post("/query", response_model=QueryResponse)
@limiter.limit("30/minute")         # 30 queries per IP per minute
async def query_endpoint(request: Request, body: QueryRequest):
    """
    Self-RAG query endpoint.
    Rate limited: 30/min per IP.
    Cached: Redis (TTL 1h) or in-memory fallback.
    Returns X-Cache and X-Timing-* response headers.
    """
    if not body.question.strip():
        raise HTTPException(400, "Empty question")

    cache_key = "query:" + hashlib.sha256(
        f"{body.question}|{body.mode}|{body.model}|{body.k}".encode()
    ).hexdigest()[:32]

    # ── Cache HIT ─────────────────────────────────────────────────────────
    cached = _cache.get(cache_key)
    if cached:
        log.info(f"Cache HIT: {cache_key[:16]}…")
        return QueryResponse(**cached, cached=True)

    # ── Cache MISS → run Self-RAG ─────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        answer, sources, timing = await _engine.query(
            question=body.question,
            mode=body.mode,
            model=body.model,
            k=body.k,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(500, f"Query failed: {e}")

    result = {
        "answer":  answer,
        "sources": sources,
        "cached":  False,
        "model":   body.model,
        "timing":  timing,
    }
    _cache.set(cache_key, result)

    response = QueryResponse(**result)
    # Attach timing as response headers for easy debugging in devtools
    headers = {
        "X-Cache":              "MISS",
        "X-Cache-Backend":      _cache.backend,
        "X-Timing-Total-Ms":    str(timing.get("total_ms", 0)),
        "X-Timing-Retrieval-Ms":str(timing.get("retrieval_ms", 0)),
        "X-Timing-Grading-Ms":  str(timing.get("grading_ms", 0)),
        "X-Timing-Gen-Ms":      str(timing.get("generation_ms", 0)),
        "X-Self-Rag-Iterations":str(timing.get("iterations", 0)),
    }
    # FastAPI doesn't let you add headers to Pydantic response directly,
    # so we return a raw Response with the JSON payload
    import json as _json
    return Response(
        content=_json.dumps(result),
        media_type="application/json",
        headers=headers,
    )


@app.get("/library", response_model=LibraryResponse)
async def get_library():
    docs, total = _engine.list_documents()
    return LibraryResponse(documents=docs, total_chunks=total)


@app.delete("/document/{doc_id}")
async def delete_document(doc_id: str):
    deleted = _engine.delete_document(doc_id)
    if not deleted:
        raise HTTPException(404, f"Document {doc_id} not found")
    for f in UPLOAD_DIR.glob(f"{doc_id}_*"):
        f.unlink(missing_ok=True)
    _cache.delete_pattern("query:*")
    return {"status": "deleted", "doc_id": doc_id}


@app.delete("/library")
async def clear_library():
    _engine.clear_all()
    for f in UPLOAD_DIR.iterdir():
        f.unlink(missing_ok=True)
    _cache.delete_pattern("query:*")
    return {"status": "cleared"}


@app.get("/models")
async def list_models():
    return {"models": [
        {"id": "openai/gpt-4o",                      "name": "GPT-4o",           "tier": "premium"},
        {"id": "openai/gpt-4o-mini",                 "name": "GPT-4o Mini",       "tier": "fast"},
        {"id": "anthropic/claude-sonnet-4-5",        "name": "Claude Sonnet 4.5", "tier": "premium"},
        {"id": "anthropic/claude-haiku-4-5",         "name": "Claude Haiku 4.5",  "tier": "fast"},
        {"id": "google/gemini-flash-1.5",            "name": "Gemini Flash 1.5",  "tier": "fast"},
        {"id": "meta-llama/llama-3.1-8b-instruct",  "name": "Llama 3.1 8B",      "tier": "free"},
        {"id": "mistralai/mistral-7b-instruct",      "name": "Mistral 7B",        "tier": "cheap"},
    ]}


@app.get("/health")
async def health():
    return {
        "status":         "healthy",
        "version":        "2.0.0",
        "indexed_chunks": _engine.total_chunks() if _engine else 0,
        "cache_backend":  _cache.backend,
        "cache_size":     _cache.size(),
        "self_rag_max_iter": int(os.getenv("SELF_RAG_MAX_ITER", "3")),
    }
