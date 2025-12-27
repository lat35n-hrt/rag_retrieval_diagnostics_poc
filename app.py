# app.py
"""
RAG Retrieval Diagnostics PoC (FastAPI + Chroma)

Endpoints:
- POST /ingest          : chunk -> embed -> store (with metadata)
- POST /debug/retrieval : return top-k chunks + distances + metadata (no LLM)
- POST /query           : simple RAG answer (optional OpenAI), otherwise returns retrieved context

Notes:
- Persistence is enabled via ./chroma_store
- This PoC focuses on retrieval diagnostics: chunking / metadata filters / dedup / recency

Requirements (example):
  pip install chromadb fastapi uvicorn openai
"""

from __future__ import annotations

import os
import re
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from numpy import where
from pydantic import BaseModel, Field

import chromadb
from chromadb.api.models.Collection import Collection


# -----------------------------
# Config
# -----------------------------
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "docs")

DEBUG_MODE = os.getenv("DEBUG_MODE", "0") == "1"

# Chunking defaults (tune these)
DEFAULT_CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1000"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval defaults (tune these)
DEFAULT_TOP_K = int(os.getenv("TOP_K", "6"))


# Optional: only needed if you switch embeddings to OpenAI
USE_OPENAI = os.getenv("USE_OPENAI", "0") == "1"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")  # example; adjust if needed
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# -----------------------------
# Utility
# -----------------------------
def now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def normalize_text(text: str) -> str:
    # Minimal normalization; keep it conservative for debugging clarity
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_chars: int, overlap: int) -> List[str]:
    """
    Character-based chunking with overlap.
    For PoC: simple and deterministic. Replace with token-based later if needed.
    """
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be > 0")
    if overlap < 0 or overlap >= chunk_chars:
        raise ValueError("overlap must be >= 0 and < chunk_chars")

    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    step = chunk_chars - overlap
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def build_where_filter(
    source_type: Optional[str],
    version_major: Optional[int],
    doc_id: Optional[str],
    min_published_at: Optional[str],  # keep param for API compatibility
) -> Optional[Dict[str, Any]]:
    clauses: List[Dict[str, Any]] = []

    if source_type:
        clauses.append({"source_type": source_type})
    if version_major is not None:
        clauses.append({"version_major": int(version_major)})
    if doc_id:
        clauses.append({"doc_id": doc_id})

    # NOTE: Do NOT include min_published_at in Chroma "where".
    # We'll apply it after retrieval in Python to avoid unsupported operators.

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def ensure_openai_ready() -> None:
    if not USE_OPENAI:
        return
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=400, detail="USE_OPENAI=1 but OPENAI_API_KEY is not set")


def make_rag_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    """
    Prompt enforces grounding and citations using doc_id + chunk_id.
    """
    lines = []
    lines.append("You are a precise assistant. Answer ONLY using the provided context.")
    lines.append("If the answer is not in the context, say you don't know.")
    lines.append("Cite sources as [doc_id:chunk_id].")
    lines.append("")
    lines.append("Context:")
    for c in contexts:
        meta = c.get("metadata", {}) or {}
        doc_id = meta.get("doc_id", "unknown")
        chunk_id = meta.get("chunk_id", "unknown")
        lines.append(f"- [{doc_id}:{chunk_id}] {c.get('document','')}")
    lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Answer:")
    return "\n".join(lines)


# -----------------------------
# Chroma setup
# -----------------------------
def get_collection() -> Collection:
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    col = client.get_or_create_collection(name=COLLECTION_NAME)
    return col


def upsert_chunks(
    col: Collection,
    doc_id: str,
    title: str,
    text: str,
    source_type: str,
    version_major: int,
    published_at: str,
    chunk_chars: int,
    overlap: int,
    tags: Optional[List[str]] = None,
) -> Dict[str, Any]:

    # prevent dupricates by deleting existing chunks for this doc_id
    col.delete(where={"doc_id": doc_id})


    """
    Add chunks to collection. Simple dedup behavior:
    - chunk_id uses deterministic hash of (doc_id + idx + chunk_text)
    - if you ingest same doc again, you will likely create duplicates unless you purge by doc_id.
    For PoC we keep it explicit so you can reproduce the "duplicates" failure mode.
    """
    if not doc_id:
        raise ValueError("doc_id is required")
    if source_type not in {"official_docs", "notes", "blog", "community"}:
        raise ValueError("source_type must be one of: official_docs, notes, blog, community")

    clean_text = normalize_text(text)
    chunks = chunk_text(clean_text, chunk_chars=chunk_chars, overlap=overlap)
    if not chunks:
        raise ValueError("No chunks produced (empty text?)")

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    ingest_id = stable_hash(f"{doc_id}:{published_at}:{now_iso()}")

    for i, ch in enumerate(chunks, start=1):
        chunk_id = f"{i:04d}"
        uid = stable_hash(f"{doc_id}:{chunk_id}:{ch}")
        ids.append(f"{doc_id}:{uid}")
        documents.append(ch)
        metadatas.append(
            {
                "doc_id": doc_id,
                "title": title,
                "source_type": source_type,
                "version_major": int(version_major),
                "published_at": published_at,
                "ingest_id": ingest_id,
                "chunk_id": chunk_id,
                "tags": ",".join(tags or []),
            }
        )

    col.add(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "doc_id": doc_id,
        "ingest_id": ingest_id,
        "chunks_added": len(chunks),
        "chunk_chars": chunk_chars,
        "overlap": overlap,
    }


def purge_doc(col: Collection, doc_id: str) -> Dict[str, Any]:
    """
    Remove all chunks for a doc_id.
    Useful to demonstrate "dedup / outdated" fixes.
    """
    where = {"doc_id": doc_id}
    # Chroma supports delete with where.
    col.delete(where=where)
    return {"deleted_doc_id": doc_id}


def retrieve(
    col: Collection,
    query: str,
    top_k: int,
    where: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Return a normalized list of retrieval results with distances.
    """
    res = col.query(
        query_texts=[query],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0] or []
    metas = res.get("metadatas", [[]])[0] or []
    dists = res.get("distances", [[]])[0] or []

    out: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        out.append(
            {
                "document": doc,
                "metadata": meta,
                "distance": dist,
            }
        )
    return out

# Apply min_published_at filter in Python after retrieval
def filter_by_min_published_at(results: List[Dict[str, Any]], min_published_at: Optional[str]) -> List[Dict[str, Any]]:
    if not min_published_at:
        return results

    # Compare ISO strings (safe if both are ISO Z strings)
    out: List[Dict[str, Any]] = []
    for r in results:
        meta = r.get("metadata", {}) or {}
        pa = meta.get("published_at")
        if isinstance(pa, str) and pa >= min_published_at:
            out.append(r)
    return out


# -----------------------------
# API Models
# -----------------------------
class IngestRequest(BaseModel):
    doc_id: str = Field(..., description="Stable doc identifier (e.g., URL hash or file path hash)")
    title: str = Field(..., description="Document title")
    text: str = Field(..., description="Raw text to chunk and store")
    source_type: str = Field(..., description="official_docs | notes | blog | community")
    version_major: int = Field(..., description="Major version bucket (e.g., 3 or 4)")
    published_at: str = Field(..., description="ISO timestamp like 2025-12-01T00:00:00Z")
    tags: Optional[List[str]] = Field(default=None, description="Optional tags")

    chunk_chars: int = Field(default=DEFAULT_CHUNK_CHARS, ge=200, le=8000)
    overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0, le=4000)


class IngestResponse(BaseModel):
    doc_id: str
    ingest_id: str
    chunks_added: int
    chunk_chars: int
    overlap: int


class DebugRetrievalRequest(BaseModel):
    query: str
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)

    # Optional filters
    source_type: Optional[str] = None
    version_major: Optional[int] = None
    doc_id: Optional[str] = None
    min_published_at: Optional[str] = Field(
        default=None,
        description="ISO timestamp; filter results with published_at >= this value",
    )


class DebugRetrievalResponse(BaseModel):
    query: str
    top_k: int
    where: Optional[Dict[str, Any]]
    results: List[Dict[str, Any]]


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)

    # Optional filters
    source_type: Optional[str] = None
    version_major: Optional[int] = None
    min_published_at: Optional[str] = None

    # Toggle: if false, returns retrieved contexts only
    use_llm: bool = Field(default=False, description="If true and USE_OPENAI=1, will call OpenAI for answer")


class QueryResponse(BaseModel):
    query: str
    where: Optional[Dict[str, Any]]
    contexts: List[Dict[str, Any]]
    answer: Optional[str] = None


class PurgeResponse(BaseModel):
    deleted_doc_id: str


# -----------------------------
# FastAPI
# -----------------------------
app = FastAPI(title="RAG Retrieval Diagnostics PoC", version="0.1.0")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "time": now_iso(), "persist_dir": PERSIST_DIR, "collection": COLLECTION_NAME}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    try:
        col = get_collection()
        out = upsert_chunks(
            col=col,
            doc_id=req.doc_id,
            title=req.title,
            text=req.text,
            source_type=req.source_type,
            version_major=req.version_major,
            published_at=req.published_at,
            chunk_chars=req.chunk_chars,
            overlap=req.overlap,
            tags=req.tags,
        )
        return IngestResponse(**out)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/debug/retrieval", response_model=DebugRetrievalResponse)
def debug_retrieval(req: DebugRetrievalRequest) -> DebugRetrievalResponse:
    col = get_collection()
    where = build_where_filter(
        source_type=req.source_type,
        version_major=req.version_major,
        doc_id=req.doc_id,
        min_published_at=req.min_published_at,
    )

    # Restrict access to debug endpoint unless DEBUG_MODE is enabled
    if not DEBUG_MODE:
        raise HTTPException(status_code=404, detail="Not Found")

    # Retrieve and filter results
    results = retrieve(col=col, query=req.query, top_k=req.top_k, where=where)
    results = filter_by_min_published_at(results, req.min_published_at)

    return DebugRetrievalResponse(query=req.query, top_k=req.top_k, where=where, results=results)


@app.post("/admin/purge/{doc_id}", response_model=PurgeResponse)
def admin_purge(doc_id: str) -> PurgeResponse:
    col = get_collection()
    out = purge_doc(col, doc_id=doc_id)
    return PurgeResponse(**out)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    col = get_collection()
    where = build_where_filter(
        source_type=req.source_type,
        version_major=req.version_major,
        doc_id=None,
        min_published_at=req.min_published_at,
    )
    contexts = retrieve(col=col, query=req.query, top_k=req.top_k, where=where)
    contexts = filter_by_min_published_at(contexts, req.min_published_at)

    # By default, just return contexts (diagnostics-first)
    if not req.use_llm:
        return QueryResponse(query=req.query, where=where, contexts=contexts, answer=None)

    ensure_openai_ready()

    # Lazy import to avoid any accidental dependency friction
    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=OPENAI_API_KEY)
    prompt = make_rag_prompt(req.query, contexts)

    # Minimal chat call; adapt to your preferred API patterns
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You answer with strict grounding and citations."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    answer = resp.choices[0].message.content if resp.choices else ""

    return QueryResponse(query=req.query, where=where, contexts=contexts, answer=answer)
