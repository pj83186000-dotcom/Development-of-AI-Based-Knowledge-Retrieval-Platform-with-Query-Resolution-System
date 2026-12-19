# Technical Documentation — RAG Knowledge Assistant (Milestones 1–4)

## 1. System Overview & Architecture

The **RAG Knowledge Assistant** is a standalone, offline-capable multi-agent knowledge retrieval and query resolution platform built with FastAPI, SQLite, Sentence-Transformers (`all-MiniLM-L6-v2`, 384-dimensional dense embeddings), and a lightweight vanilla HTML/CSS/JavaScript frontend incorporating Web Speech API voice interaction, an expandable Response Transparency Panel, and a Query Analytics & Knowledge Gap Dashboard.

### End-to-End Architecture Flow

```text
User (Text or Web Speech API STT)
  │
  ▼
Frontend Dashboard (frontend/index.html)
  │  POST /api/query/resolve
  ▼
QueryResolutionOrchestrator (M2.4 / M3 / M4)
  ├─► 1. Pending Clarification Merge & Clarification Gate (M3.1 - ClarificationAgent)
  ├─► 2. Conversation Memory Context Resolution (M3.2 - ConversationMemoryAgent)
  ├─► 3. Query Understanding & Classification (M2.1 - QueryUnderstandingAgent)
  ├─► 4. Semantic Retrieval & Deduplication (M2.2 - RetrievalAgent -> VectorSearchEngine)
  ├─► 5. Grounded Response Synthesis & Confidence Scoring (M2.3 - ResponseGenerationAgent)
  ├─► 6. Conversation Memory Turn Persistence (M3.2 - SQLite conversation_sessions / turns)
  └─► 7. Query Analytics & Knowledge Gap Logging (M4.1 - QueryAnalyticsAgent -> query_analytics)
```

---

## 2. Knowledge Base Ingestion Pipeline

Document ingestion is coordinated by `IngestionPipeline` (`backend/app/ingestion/pipeline.py`):

1. **Validation (`validators.py`)**: Validates supported extensions (`.pdf`, `.docx`, `.txt`, `.csv`), enforces size limits (10 MB max), computes SHA-256 file hashes for deduplication, and generates deterministic/unique `doc_<hex>` identifiers.
2. **Extraction (`extractors.py`)**: Extracts text from PDF (`pypdf`), Word documents (`python-docx`, including structured tables), plain text, and structured CSV rows (`pandas`).
3. **Cleaning (`cleaner.py`)**: Normalizes whitespace, removes redundant control characters, and preserves domain symbols and punctuation.
4. **Chunking (`chunker.py`)**: Splits text into overlapping segments (default `chunk_size=400`, `chunk_overlap=60`, configurable at upload time) tracking character offsets, chunk indices, and page/section metadata.
5. **Embedding (`embedder.py`)**: Encodes each chunk into normalized 384-D `float32` vectors using `sentence-transformers/all-MiniLM-L6-v2` cached in offline local execution mode.
6. **Storage (`repository.py`)**: Persists document records, chunks, and binary 1536-byte embedding BLOBs into SQLite (`documents`, `chunks`, `embeddings`).

---

## 3. Multi-Agent Responsibilities

| Agent | Module | Primary Responsibilities |
| :--- | :--- | :--- |
| **Query Understanding Agent (M2.1)** | `backend/app/agents/query_understanding.py` | Validates queries, expands domain abbreviations (`k8s`, `mtls`, `po`, `sox`, `rfp`), detects domains (`cloud_devops`, `healthcare`, `finance_compliance`, `general`), extracts key entities, and classifies queries as `factual`, `procedural`, `comparative`, or `ambiguous`. |
| **Clarification Agent (M3.1)** | `backend/app/agents/clarification_agent.py` | Detects empty/invalid queries, dangling pronouns without session history, underspecified generic nouns (`policy`, `metrics`, `ranges`, `setup`, `approval`, `audit`, `budget`), incomplete comparisons, and ambiguous multi-part queries; generates targeted follow-up questions and combines user clarification replies into refined queries. |
| **Conversation Memory Agent (M3.2)** | `backend/app/agents/conversation_memory.py` | Maintains persistent multi-turn context (`conversation_sessions`, `conversation_turns`) isolated from permanent KB storage; resolves follow-up pronouns/references, enforces context-switching isolation across domains, and builds bounded history summaries (`max_context_chars=600`). |
| **Retrieval Agent (M2.2)** | `backend/app/agents/retrieval_agent.py` | Executes cosine-similarity dense vector search over indexed chunks, supports configurable `top_k`, `similarity_threshold`, and `domain` filters, filters near-duplicate passages via token Jaccard deduplication (`threshold=0.85`), and preserves full document/chunk provenance. |
| **Response Generation Agent (M2.3)** | `backend/app/agents/response_generation.py` | Synthesizes grounded extractive answers tailored to `factual`, `procedural`, and `comparative` styles strictly from retrieved context; prioritizes exact token & numeric precision matches (`0.68 * overlap + 0.32 * similarity + numeric_bonus`); verifies inline `[Doc: ..., Chunk: ...]` citations; computes heuristic application-level confidence; abstains on insufficient evidence; notes partial-evidence coverage. |
| **Query Analytics Agent (M4.1)** | `backend/app/agents/analytics_agent.py` | Logs every resolved query (classification, resolution path, confidence, top similarity, latency, referenced documents/chunks) into `query_analytics`; groups recurring themes, computes daily confidence trends, supports multi-criteria filtering, and clusters repeated unanswered/low-confidence queries into prioritized `KnowledgeGapEntry` items. |
| **Orchestration Layer (M2.4)** | `backend/app/agents/orchestrator.py` | Executes the sequential multi-agent pipeline in-process reusing cached singleton agent and embedding model instances, passing typed Pydantic schemas cleanly without internal HTTP hops. |

---

## 4. Database Schema (`backend/app/database/schema.sql`)

All runtime data is stored in SQLite (`data/knowledge_base.db` by default, configurable via `KNOWLEDGE_BASE_DB_PATH`):

1. **`documents`**: Stores `id`, `filename`, `file_type`, `file_size_bytes`, `file_hash`, `domain`, `chunk_count`, `status`, `upload_timestamp`.
2. **`chunks`**: Stores `id`, `document_id` (FK), `chunk_index`, `text`, `page_number`, `section`, `token_count`, `char_start`, `char_end`.
3. **`embeddings`**: Stores `chunk_id` (PK/FK), `embedding_blob` (1536 bytes), `embedding_dim` (384), `model_name`.
4. **`queries`** & **`retrieval_results`** & **`responses`**: Permanent M2 audit tables linking queries, ranked retrieved passages, and grounded answers.
5. **`conversation_sessions`** & **`conversation_turns`**: Session-scoped M3.2 conversation history and pending clarification state, strictly separated from KB vector tables.
6. **`query_analytics`**: Isolated M4.1 table storing normalized topic themes, resolution paths (`answered`, `low_confidence`, `unavailable`, `clarification_required`), confidence metrics, latency (`response_time_ms`), and referenced document/chunk metadata with indexes on `(domain)`, `(resolution_path)`, and `(created_at)`.

---

## 5. REST API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /` | Serves the single-page web UI (`frontend/index.html`) for browsers, or service metadata JSON for API clients (`Accept: application/json`). |
| `GET /api/health` | Service status, supported formats, and endpoint directory. |
| `POST /api/documents/upload` | Uploads, extracts, chunks, embeds, and indexes `.pdf`, `.docx`, `.txt`, `.csv` documents. |
| `GET /api/documents/status/{document_id}` | Returns indexing status and chunk count for an uploaded document. |
| `GET /api/documents/list` | Lists all indexed documents with domain and status metadata. |
| `POST /api/query/understand` | Standalone M2.1 query classification endpoint. |
| `POST /api/agents/clarify` | Standalone M3.1 ambiguity analysis & clarification endpoint. |
| `POST /api/agents/retrieve` | Standalone M2.2 semantic retrieval endpoint. |
| `POST /api/agents/generate` | Standalone M2.3 grounded synthesis endpoint. |
| `GET /api/memory/session/{session_id}` | Inspects stored conversation turns for a session. |
| `DELETE /api/memory/session/{session_id}` | Resets conversation memory for a session. |
| `POST /api/query/resolve` | End-to-end M2–M4 multi-agent resolution pipeline endpoint. |
| `GET /api/analytics/summary` | Filtered analytics metrics, confidence trends, recurring themes, and knowledge gaps (`domain`, `query_type`, `confidence_level`, `resolution_status`, `start_date`, `end_date`). |
| `GET /api/analytics/gaps` | Ranked list of detected knowledge gaps (`domain`, `min_gap_repeats`). |
| `DELETE /api/analytics/events` | Clears analytics logs without touching permanent KB tables. |

---

## 6. Voice Interaction & UI Modules (`frontend/index.html`)

- **Web Speech API STT & TTS (M3.3 + M4.3)**: Browser speech recognition (`SpeechRecognition` / `webkitSpeechRecognition`) with `Start Voice`, `Stop Voice`, `Restart Voice`, language selection (`en-US`, `en-GB`, `en-IN`), spoken punctuation normalization (`"question mark"` → `"?"`, `"period"` → `"."`), explicit browser compatibility fallback banner, and `SpeechSynthesisUtterance` playback (`Read Aloud`, `Pause`, `Resume`, `Stop`, auto-read toggle, citation-tag cleanup).
- **Response Transparency Panel (M3.4)**: Expandable `<details>` inspector (`id="response-transparency-panel"`) displaying source documents, clickable `#chunk-...` citation chips, retrieved chunk texts, chunk IDs, chunk indices, document IDs, cosine similarity scores, and application-level confidence indicators.
- **Analytics & Knowledge Gap Panel (M4.1)**: Expandable `<details>` dashboard (`id="analytics-panel"`) with live filters, volume/confidence/latency KPIs, recurring theme counts, and prioritized knowledge gap cards.

---

## 7. Environment Requirements & Execution Procedures

- **Runtime**: Python 3.14 (`.venv`), FastAPI + Uvicorn, SQLite3, `sentence-transformers`, `torch`, `numpy`, `pypdf`, `python-docx`, `pandas`, `pytest`.
- **Offline Execution**: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` ensure all embedding inference runs locally without external API calls.
- **Start Server**:
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
  ```
- **Run Full Test Suite**:
  ```powershell
  .\.venv\Scripts\pytest.exe -v
  ```
- **Run 3-Domain Demo & Optimization Benchmark**:
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_m4_optimization.py
  .\.venv\Scripts\python.exe scripts/run_final_demo.py
  ```
