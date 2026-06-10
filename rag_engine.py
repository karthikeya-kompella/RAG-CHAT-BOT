"""
RAG Engine — Self-RAG + Hybrid Retrieval + Latency Optimization
================================================================
Self-RAG loop:
  1. Retrieve k chunks
  2. Grade each chunk: relevant? (yes/no per chunk, parallel)
  3. Filter to only relevant chunks
  4. Generate answer from filtered context
  5. Grade the answer: does it address the question?
  6. If grade=bad AND iterations<MAX_ITER → rewrite query → go to 1
  7. If grade=good OR max iterations reached → return answer

Latency optimizations:
  - Async parallel chunk grading (all chunks graded at once, not sequentially)
  - Cached embeddings (LocalFileStore on disk)
  - Model routing: simple queries → fast/cheap model, complex → smart model
  - BM25 index built once per session, not rebuilt on every query
"""

import os
import asyncio
import time
import logging
from pathlib import Path
from typing import List, Tuple, Optional

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.storage import LocalFileStore
from langchain_classic.embeddings import CacheBackedEmbeddings
log = logging.getLogger(__name__)

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENROUTER_API_KEY  = os.environ.get("OPENROUTER_API_KEY", "")

API_KEY = OPENROUTER_API_KEY or OPENAI_API_KEY
API_BASE = OPENROUTER_BASE_URL if OPENROUTER_API_KEY else OPENAI_API_BASE
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))

# Self-RAG config
SELF_RAG_MAX_ITER  = int(os.environ.get("SELF_RAG_MAX_ITER", "3"))

# Model routing thresholds
SIMPLE_KEYWORDS = {"what is", "define", "who is", "when was", "what are", "list", "name"}


# ── Prompts ───────────────────────────────────────────────────────────────────

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a research assistant with deep expertise in analyzing academic papers.\n"
     "Answer the question using ONLY the provided context from the uploaded documents.\n"
     "- Be precise and cite specific details from the context.\n"
     "- If the context doesn't contain enough information, say so explicitly.\n"
     "- Format your answer clearly. Use markdown headers/bullets for long answers.\n"
     "- Do NOT invent facts not present in the context."),
    ("human",
     "Context from research documents:\n\n{context}\n\n"
     "Question: {question}\n\nAnswer:"),
])

CODE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert programmer who reads research papers and implements their methods.\n"
     "Using the research context provided, write clean, working, well-commented Python code.\n"
     "Rules:\n"
     "- Include all necessary imports.\n"
     "- Add docstrings and inline comments explaining the research concepts.\n"
     "- If the paper describes an algorithm, implement it step by step.\n"
     "- Include a runnable usage example at the bottom.\n"
     "- Use ```python ... ``` for code blocks."),
    ("human",
     "Research context:\n\n{context}\n\nTask: {question}\n\nImplementation:"),
])

EXPLAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a professor who excels at explaining complex research concepts clearly.\n"
     "Using the provided research context, give a deep, structured explanation.\n"
     "Format:\n"
     "## Core Concept\n## How It Works (step by step)\n"
     "## Key Innovations / Contributions\n## Practical Implications\n## Limitations\n"
     "Be thorough but accessible. Use analogies where helpful."),
    ("human",
     "Research context:\n\n{context}\n\nExplain: {question}\n\nExplanation:"),
])

CHUNK_GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a relevance grader. Given a question and a document chunk, "
     "reply with exactly one word: 'yes' if the chunk contains information "
     "useful for answering the question, or 'no' if it is irrelevant.\n"
     "No other output."),
    ("human", "Question: {question}\n\nChunk:\n{chunk}\n\nRelevant?"),
])

ANSWER_GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an answer quality grader. Given a question and an answer, "
     "reply with exactly one word: 'good' if the answer addresses the question "
     "adequately, or 'bad' if it is vague, wrong, or says 'I don't know'.\n"
     "No other output."),
    ("human", "Question: {question}\n\nAnswer: {answer}\n\nGrade:"),
])

QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a query optimizer. The original query failed to retrieve good results. "
     "Rewrite it to be more specific and use different terminology that might appear "
     "in academic papers. Return only the rewritten query, nothing else."),
    ("human", "Original query: {question}\n\nRewritten query:"),
])

PROMPTS = {"qa": QA_PROMPT, "code": CODE_PROMPT, "explain": EXPLAIN_PROMPT}


# ── Engine ────────────────────────────────────────────────────────────────────

class RAGEngine:

    def __init__(self, chroma_dir: str = "./data/chroma_db"):
        self.chroma_dir = chroma_dir
        self._docs_meta: dict = {}
        self._bm25_cache: Optional[BM25Retriever] = None  # rebuilt only when index changes
        self._bm25_dirty: bool = True

        self.embeddings = self._init_embeddings()

        self.vectorstore = Chroma(
            collection_name="research_papers",
            embedding_function=self.embeddings,
            persist_directory=chroma_dir,
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self._load_existing_meta()
        log.info(f"RAGEngine ready. Chunks: {self.total_chunks()}")

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _init_embeddings(self):
        """Local sentence-transformers + disk cache → zero re-embedding cost."""
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            base = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            store = LocalFileStore("./data/embedding_cache")
            cached = CacheBackedEmbeddings.from_bytes_store(
                underlying_embeddings=base,
                document_embedding_cache=store,
                namespace="all-MiniLM-L6-v2",
            )
            log.info("Embeddings: local HuggingFace + disk cache")
            return cached
        except Exception as e:
            log.warning(f"HuggingFace unavailable ({e}), using OpenAI embeddings")
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=OPENROUTER_API_KEY,
                openai_api_base=OPENROUTER_BASE_URL,
            )

    def _make_llm(self, model: str, temperature: float = 0) -> ChatOpenAI:
        if not API_KEY:
            raise ValueError(
                "No API key set. Add OPENROUTER_API_KEY or OPENAI_API_KEY to a .env file or your environment. "
                "See .env.example for the required format."
            )
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=MAX_TOKENS,
            openai_api_key=API_KEY,
            openai_api_base=API_BASE,
            default_headers={
                "HTTP-Referer": "https://github.com/your-username/research-rag",
                "X-Title": "ResearchRAG",
            },
        )

    def _route_model(self, question: str, requested_model: str) -> str:
        """
        Model routing for latency/cost optimization.
        Grading calls always use the fast model regardless of user selection.
        Simple factual queries use gpt-4o-mini even if gpt-4o was requested.
        Returns model string to use.
        """
        q_lower = question.lower()
        if any(kw in q_lower for kw in SIMPLE_KEYWORDS) and len(question) < 80:
            # Downgrade to fast model for simple lookups
            if "gpt-4o" in requested_model and "mini" not in requested_model:
                log.info(f"Model routing: simple query → gpt-4o-mini")
                return "openai/gpt-4o-mini"
            if "claude-sonnet" in requested_model:
                log.info(f"Model routing: simple query → claude-haiku")
                return "anthropic/claude-haiku-4-5"
        return requested_model

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index_file(self, filepath: str, doc_id: str, filename: str) -> int:
        ext = Path(filepath).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(filepath)
        else:
            loader = TextLoader(filepath, encoding="utf-8")

        raw_docs = loader.load()
        if not raw_docs:
            raise ValueError(f"No content extracted from {filename}")

        chunks = self.splitter.split_documents(raw_docs)
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

        self.vectorstore.add_documents(chunks)
        self._docs_meta[doc_id] = {"filename": filename, "chunks": len(chunks)}
        self._bm25_dirty = True  # invalidate BM25 cache
        log.info(f"Indexed '{filename}': {len(chunks)} chunks")
        return len(chunks)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _get_bm25(self) -> Optional[BM25Retriever]:
        """
        BM25 is rebuilt from ChromaDB contents but cached in memory.
        Only rebuilt when _bm25_dirty=True (after new upload or delete).
        Prevents O(n) rebuild on every query.
        """
        if not self._bm25_dirty and self._bm25_cache is not None:
            return self._bm25_cache

        result = self.vectorstore.get()
        if not result or not result.get("documents"):
            return None

        all_docs = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(result["documents"], result["metadatas"])
        ]
        bm25 = BM25Retriever.from_documents(all_docs)
        self._bm25_cache = bm25
        self._bm25_dirty = False
        log.info(f"BM25 index rebuilt: {len(all_docs)} docs")
        return bm25

    def _build_retriever(self, k: int) -> EnsembleRetriever:
        """Hybrid: BM25 (35%) + vector MMR (65%)."""
        vector_ret = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 4, "lambda_mult": 0.6},
        )
        bm25 = self._get_bm25()
        if bm25 is None:
            return vector_ret

        bm25.k = k
        return EnsembleRetriever(
            retrievers=[bm25, vector_ret],
            weights=[0.35, 0.65],
        )

    # ── Self-RAG core ─────────────────────────────────────────────────────────

    async def _grade_chunk(self, question: str, chunk: str, grader_llm) -> bool:
        """Grade a single chunk for relevance. Returns True if relevant."""
        chain = CHUNK_GRADE_PROMPT | grader_llm | StrOutputParser()
        try:
            result = await chain.ainvoke({"question": question, "chunk": chunk})
            return result.strip().lower().startswith("yes")
        except Exception:
            return True  # fail open: keep the chunk if grading errors

    async def _grade_chunks_parallel(
        self, question: str, docs: List[Document], grader_llm
    ) -> List[Document]:
        """
        Grade ALL chunks in parallel (asyncio.gather).
        With k=6 chunks: 6 concurrent LLM calls instead of 6 sequential.
        Typical speedup: 5x vs sequential grading.
        """
        t0 = time.perf_counter()
        tasks = [
            self._grade_chunk(question, doc.page_content, grader_llm)
            for doc in docs
        ]
        grades = await asyncio.gather(*tasks)
        relevant = [doc for doc, ok in zip(docs, grades) if ok]
        elapsed = (time.perf_counter() - t0) * 1000
        log.info(
            f"Chunk grading: {len(docs)} chunks → {len(relevant)} relevant "
            f"({elapsed:.0f}ms, parallel)"
        )
        return relevant

    async def _grade_answer(self, question: str, answer: str, grader_llm) -> str:
        """Grade the final answer. Returns 'good' or 'bad'."""
        chain = ANSWER_GRADE_PROMPT | grader_llm | StrOutputParser()
        try:
            result = await chain.ainvoke({"question": question, "answer": answer})
            return result.strip().lower().split()[0]  # first word only
        except Exception:
            return "good"  # fail open

    async def _rewrite_query(self, question: str, rewriter_llm) -> str:
        """Rewrite the query to improve retrieval on retry."""
        chain = QUERY_REWRITE_PROMPT | rewriter_llm | StrOutputParser()
        try:
            rewritten = await chain.ainvoke({"question": question})
            log.info(f"Query rewritten: '{question}' → '{rewritten.strip()}'")
            return rewritten.strip()
        except Exception:
            return question

    async def query(
        self,
        question: str,
        mode: str = "qa",
        model: str = "openai/gpt-4o",
        k: int = 6,
    ) -> Tuple[str, List[dict], dict]:
        """
        Full Self-RAG pipeline with timing breakdown returned.

        Returns: (answer, sources, timing_dict)
        timing_dict has keys: retrieval_ms, grading_ms, generation_ms, total_ms, iterations
        """
        if self.total_chunks() == 0:
            return ("No documents indexed yet. Upload PDFs first.", [], {})

        total_t0 = time.perf_counter()
        timing = {"retrieval_ms": 0, "grading_ms": 0, "generation_ms": 0, "iterations": 0}

        # Model routing: use fast model for grading/rewriting, routed model for generation
        gen_model  = self._route_model(question, model)
        fast_model = "openai/gpt-4o-mini"  # always fast for grading calls
        if "llama" in model or "mistral" in model or "haiku" in model:
            fast_model = model  # user chose cheap model, use it for grading too

        gen_llm    = self._make_llm(gen_model, temperature=0.1 if mode == "code" else 0)
        grader_llm = self._make_llm(fast_model, temperature=0)

        retriever = self._build_retriever(k)
        current_question = question
        final_docs: List[Document] = []
        answer = ""

        for iteration in range(1, SELF_RAG_MAX_ITER + 1):
            timing["iterations"] = iteration

            # ── Step 1: Retrieve ──────────────────────────────────────────
            t0 = time.perf_counter()
            docs = retriever.invoke(current_question)
            timing["retrieval_ms"] += int((time.perf_counter() - t0) * 1000)

            if not docs:
                answer = "No relevant content found in your documents for this question."
                break

            # ── Step 2: Grade chunks in parallel ─────────────────────────
            t0 = time.perf_counter()
            relevant_docs = await self._grade_chunks_parallel(
                question, docs, grader_llm
            )
            timing["grading_ms"] += int((time.perf_counter() - t0) * 1000)

            # Fall back to all docs if grader filtered everything out
            if not relevant_docs:
                log.warning("All chunks graded irrelevant — falling back to top-2 raw docs")
                relevant_docs = docs[:2]

            final_docs = relevant_docs

            # ── Step 3: Generate ──────────────────────────────────────────
            context = self._format_context(relevant_docs)
            prompt  = PROMPTS.get(mode, PROMPTS["qa"])

            t0 = time.perf_counter()
            chain  = (
                {"context": RunnablePassthrough() | (lambda _: context),
                 "question": RunnablePassthrough()}
                | prompt | gen_llm | StrOutputParser()
            )
            answer = await chain.ainvoke(question)
            timing["generation_ms"] += int((time.perf_counter() - t0) * 1000)

            # ── Step 4: Grade answer ──────────────────────────────────────
            if iteration < SELF_RAG_MAX_ITER:
                grade = await self._grade_answer(question, answer, grader_llm)
                log.info(f"Self-RAG iteration {iteration}: answer grade = {grade}")
                if grade == "good":
                    break
                # Bad answer → rewrite query for next iteration
                current_question = await self._rewrite_query(question, grader_llm)
            # On final iteration, accept whatever we have

        timing["total_ms"] = int((time.perf_counter() - total_t0) * 1000)
        log.info(
            f"Query done in {timing['total_ms']}ms "
            f"(ret={timing['retrieval_ms']}ms, grade={timing['grading_ms']}ms, "
            f"gen={timing['generation_ms']}ms, iter={timing['iterations']})"
        )

        sources = self._extract_sources(final_docs)
        return answer, sources, timing

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _format_context(self, docs: List[Document]) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            filename = doc.metadata.get("filename", "unknown")
            page     = doc.metadata.get("page", "?")
            parts.append(f"[Source {i}: {filename}, page {page}]\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _extract_sources(self, docs: List[Document]) -> List[dict]:
        seen, sources = set(), []
        for doc in docs:
            filename = doc.metadata.get("filename", "unknown")
            page     = doc.metadata.get("page", "?")
            key = f"{filename}:{page}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "filename": filename,
                    "page": page,
                    "snippet": doc.page_content[:200] + "...",
                })
        return sources

    # ── Document management ───────────────────────────────────────────────────

    def _load_existing_meta(self):
        try:
            result = self.vectorstore.get()
            if not result or not result.get("metadatas"):
                return
            for meta in result["metadatas"]:
                doc_id   = meta.get("doc_id")
                filename = meta.get("filename", "unknown")
                if doc_id:
                    if doc_id not in self._docs_meta:
                        self._docs_meta[doc_id] = {"filename": filename, "chunks": 0}
                    self._docs_meta[doc_id]["chunks"] += 1
        except Exception as e:
            log.warning(f"Could not load existing metadata: {e}")

    def list_documents(self) -> Tuple[list, int]:
        docs  = [{"id": k, "filename": v["filename"], "chunks": v["chunks"], "size_kb": 0.0}
                 for k, v in self._docs_meta.items()]
        total = sum(v["chunks"] for v in self._docs_meta.values())
        return docs, total

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._docs_meta:
            return False
        self.vectorstore.delete(where={"doc_id": doc_id})
        del self._docs_meta[doc_id]
        self._bm25_dirty = True
        return True

    def clear_all(self):
        self.vectorstore.delete_collection()
        self.vectorstore = Chroma(
            collection_name="research_papers",
            embedding_function=self.embeddings,
            persist_directory=self.chroma_dir,
        )
        self._docs_meta.clear()
        self._bm25_cache = None
        self._bm25_dirty = True

    def total_chunks(self) -> int:
        try:
            return self.vectorstore._collection.count()
        except Exception:
            return sum(v["chunks"] for v in self._docs_meta.values())
