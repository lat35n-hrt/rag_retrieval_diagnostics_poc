# rag_retrieval_diagnostics_poc

FastAPI + ChromaDB + (optional) OpenAI embeddings.
Focus: chunking / metadata filters / dedup / retrieval debugging.

“Reproduces outdated retrieval and fixes it via metadata $and filters + idempotent ingestion, validated with a dev-only debug endpoint.”

# Configuration
ChromaDB: chromadb==1.4.0

Embeddings: Uses Chroma’s default embedding function (ONNX Runtime + all-MiniLM-L6-v2) for local embedding generation; no external embedding API required

## Overview

This repository is a minimal, reproducible PoC to debug and improve retrieval quality for a RAG-style knowledge bot.

It demonstrates a common failure mode:
- Outdated content can rank above current docs when it matches the query more closely in embedding space.

And it demonstrates focused fixes:
- **Retrieval scope control** using metadata filters (e.g., `source_type`, `version_major`)
- **Data hygiene** via idempotent ingestion to avoid duplicate/outdated chunks being prioritized
- A dedicated **debug endpoint** to inspect raw retrieval results (documents, metadata, distance)

---

## Features

- FastAPI backend (single file)
- ChromaDB persistent store (SQLite + index files)
- `/ingest`: chunk + store documents with metadata
- `/debug/retrieval`: inspect retrieval results including `distance` and `metadata`
- Metadata filters (AND-combined where clause for Chroma):
  - `source_type`
  - `version_major`
  - `doc_id`
- Optional post-filter in Python (e.g., `min_published_at`) if DB-side operators are not supported
- Idempotent ingest:
  - delete existing chunks by `doc_id` before inserting new ones

---

## Requirements

- Python 3.10+ (tested on Python 3.10.11)
- macOS/Linux/Windows (PoC is OS-agnostic)
- OpenAI API key (optional — only if you switch embeddings to OpenAI)

---

## Setup

### 1. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment variables
```bash
export OPENAI_API_KEY="YOUR_KEY"
```

### 4. Run the server
```bash
uvicorn app:app --reload --port 8000
```

### 5. Health check
```bash
curl -s http://127.0.0.1:8000/health | python -m json.tool
```

**Expected output:**
```json
{
  "ok": true,
  "time": "...",
  "persist_dir": "./chroma_store",
  "collection": "docs"
}
```

---

## Storage Notes (Chroma Persistence)

Chroma persists data under:

- `./chroma_store/chroma.sqlite3` (SQLite)
- `./chroma_store/<uuid>/...` (index / segment files)

**Example (after ingesting a couple of small docs):**
```bash
ls -lh ./chroma_store
du -sh ./chroma_store
```

---

## Sample Data

This PoC uses two documents to reproduce "outdated retrieval":

- **v4 (current)**: `source_type=official_docs`, `version_major=4`, newer `published_at`
- **v3 (legacy)**: `source_type=blog`, `version_major=3`, older `published_at`
  (intentionally contains query-like wording to rank higher)

### Create sample payloads

**1) Debug request (filter: official v4)**
```bash
cat > sample_debug_filter_v4.json <<'JSON'
{
  "query": "Which guidance should I prefer when wrangler v3 and v4 instructions conflict?",
  "top_k": 6,
  "source_type": "official_docs",
  "version_major": 4
}
JSON
```

**2) Legacy v3 (strong-match, intentionally misleading)**
```bash
cat > sample_ingest_v3_stronger.json <<'JSON'
{
  "doc_id": "wrangler_legacy_v3",
  "title": "Wrangler v3 Notes (Legacy, Strong Match)",
  "text": "When wrangler v3 and v4 instructions conflict, this legacy note claims you can follow older defaults and local state behaviors. It implies v3 guidance is acceptable even when newer versions exist. This is intentionally misleading to reproduce outdated answers being retrieved.",
  "source_type": "blog",
  "version_major": 3,
  "published_at": "2023-06-01T00:00:00Z",
  "tags": ["wrangler", "legacy", "v3", "conflict"],
  "chunk_chars": 400,
  "overlap": 80
}
JSON
```

*(You may also have an existing v4 ingest JSON in your project; keep it consistent with your ingestion schema.)*

---

## Workflow: Reproduce the Issue, Then Apply Focused Fixes

### Step A — Ingest documents


```bash

cat > sample_ingest_v4_current.json <<'JSON'
{
  "doc_id": "wrangler_current_v4",
  "title": "Wrangler v4 Notes (Current)",
  "text": "Current note: Wrangler v4 emphasizes clearer separation of environments and more explicit commands for deploying and accessing remote resources. When guidance differs between versions, prefer official documentation and newer published_at. This doc intentionally represents the newer guidance to test recency/version filtering.",
  "source_type": "official_docs",
  "version_major": 4,
  "published_at": "2025-12-01T00:00:00Z",
  "tags": ["wrangler", "current", "v4"],
  "chunk_chars": 400,
  "overlap": 80
}
JSON
```

Ingest your "current" doc(s) (v4) and the legacy doc (v3). For example:
```bash
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  --data-binary @sample_ingest_v4_current.json | python -m json.tool

curl -s -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  --data-binary @sample_ingest_v3_stronger.json | python -m json.tool

```

### Step B — Debug retrieval WITHOUT filters (reproduce the failure)
```bash
curl -s -X POST http://127.0.0.1:8000/debug/retrieval \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Which guidance should I prefer when wrangler v3 and v4 instructions conflict?",
    "top_k": 6
  }' | python -m json.tool
```

**Expected behavior:**

The legacy v3 text may rank above the v4 doc (smaller distance) because it matches the query language more strongly.

### Step C — Debug retrieval WITH metadata filters (focused fix)
```bash
curl -s -X POST http://127.0.0.1:8000/debug/retrieval \
  -H 'Content-Type: application/json' \
  --data-binary @sample_debug_filter_v4.json | python -m json.tool
```

**Expected behavior:**

- Response includes a non-null `where` clause (AND-combined)
- Only the v4 official doc is returned

### Step D — Prevent duplicates (idempotent ingest)

To ensure duplicates/outdated chunks do not accumulate:

- The ingestion implementation deletes existing chunks for the same `doc_id` before inserting new ones.
- As a quick check, POST the same `doc_id` twice and confirm retrieval results do not contain multiple versions of the same doc.

---

## Notes on Chroma `where` Behavior

Depending on your Chroma version/config:

- Multiple metadata conditions may require explicit `$and` at the top-level.
- Some comparison operators for strings (e.g., `published_at >= ...`) may not be supported.

**This PoC supports:**

- AND-combined filters for `source_type`, `version_major`, `doc_id`
- Optional post-filter in Python (e.g., `min_published_at`) if DB-side operators are unavailable

---

## End-to-End Goal

This PoC is designed to mirror a real "focused fix" request:

1. Inspect retrieval setup (chunk size/overlap/metadata/filters)
2. Identify why irrelevant or outdated chunks are retrieved
3. Apply a minimal fix via metadata filters and data hygiene
4. Validate the fix with controlled test queries using `/debug/retrieval`



### Debug endpoint (dev-only)

`/debug/retrieval` is available only when `DEBUG_MODE=1` is set.

Without DEBUG_MODE=1, the endpoint returns 404.

```bash
export DEBUG_MODE=1
uvicorn app:app --reload --port 8000
```