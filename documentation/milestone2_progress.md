# Milestone 2: Progress Tracker & Verification Log

**Project**: AI-Based Knowledge Retrieval Platform with Query Resolution System  
**Current Phase**: Milestone 2 — Multi-Agent Query Resolution Architecture  
**Active Sub-task**: Milestone 2 Complete — Audited, Optimized & Verified  
**Status**: All Milestone 2 components (M2.1, M2.2, M2.3, M2.4) passed comprehensive technical audit, answer-quality refinement, and efficiency optimization with **112 / 112 automated tests passing** (`38.19s`): 51 Milestone 1 tests, 19 M2.1 tests, 15 M2.2 tests, 15 M2.3 tests, and 12 M2.4 tests. Awaiting user review and approval before Milestone 3.

---

## Milestone 2 Roadmap & Sub-Task Status

| Phase | Sub-Task | Description | Deliverables | Status | Verified? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M2.1** | **Query Understanding Agent** | Intent classification into exactly 4 categories (Factual, Procedural, Comparative, Ambiguous); deterministic routing; entity extraction; structured output | `backend/app/agents/query_understanding.py`, `backend/app/api/query_understanding.py`, `backend/tests/test_query_understanding.py`, `scripts/evaluate_query_understanding.py` | **Completed** | ✅ **100% Verified** (18 M2.1 tests passing, 100% on 24 queries) |
| **M2.2** | **Retrieval Agent Implementation** | Modular semantic retrieval reusing M1 SQLite vector index & embeddings; Top-K ranking; threshold filtering; metadata preservation; structured Pydantic output; FastAPI endpoint | `backend/app/agents/retrieval_agent.py`, `backend/app/api/retrieval_agent.py`, `backend/tests/test_retrieval_agent.py`, `backend/app/retrieval/search.py` | **Completed** | ✅ **100% Verified** (15 M2.2 tests passing) |
| **M2.3** | **Response Generation Agent** | Grounded response synthesis with modular provider interface, verifiable source citations, transparent application-level confidence indicator, hallucination/citation guardrails, and FastAPI endpoint | `backend/app/agents/response_generation.py`, `backend/app/api/response_generation.py`, `backend/tests/test_response_generation.py` | **Completed** | ✅ **100% Verified** (14 M2.3 tests passing) |
| **M2.4** | **Orchestration Layer Implementation** | Sequential multi-agent pipeline (`QUA -> RA -> RGA -> Final Response`), ambiguous short-circuiting, safe stage error handling, cached singleton reuse, and `POST /api/query/resolve` | `backend/app/agents/orchestrator.py`, `backend/app/api/orchestrator.py`, `backend/tests/test_orchestrator.py` | **Completed** | ✅ **100% Verified** (12 M2.4 tests passing; 110/110 full suite) |

---

## Detailed Requirement Checklist for M2.1

### M2.1 – Query Understanding Agent (Completed & Tested)
- [x] Inspect complete Milestone 1 architecture, technologies, and data models (`backend/app/`, `documentation/`).
- [x] Reuse existing project structure, virtual environment, and dependencies without unnecessary modifications.
- [x] Implement `QueryUnderstandingAgent` class in `backend/app/agents/query_understanding.py`.
- [x] Classify user queries into **exactly four categories**:
  - `Factual`: Objective facts, definitions, specifications, property metrics, and parameter ranges.
  - `Procedural`: Step-by-step instructions, operational workflows, configuration guides, and protocols.
  - `Comparative`: Direct comparison, contrasting, and tradeoffs between two or more technologies/protocols.
  - `Ambiguous`: Underspecified, isolated keyword fragments, dangling pronouns, or multi-intent queries.
- [x] Define explicit linguistic rules, regex patterns, and semantic anchor prompts for each category.
- [x] Generate standardized Pydantic `QueryUnderstandingResult` containing:
  - `original_query`: str
  - `query_type`: `QueryType` (factual | procedural | comparative | ambiguous)
  - `confidence_score`: float (bounded in $[0.0, 1.0]$)
  - `routing_target`: `RoutingTarget` (retrieval_agent | clarification_system)
  - `reason`: str (human-readable classification justification)
  - `requires_clarification`: bool
  - `detected_domain`: Optional[str] (`cloud_devops` | `healthcare` | `general`)
  - `key_entities`: List[str]
  - `normalized_query`: str
  - `intent_scores`: Dict[str, float]
- [x] Route factual, procedural, and comparative queries to `retrieval_agent` (`requires_clarification=False`).
- [x] Route ambiguous queries to `clarification_system` for Milestone 3 handling (`requires_clarification=True`).
- [x] Gracefully handle empty queries (`""`, `"   "`), invalid non-string / oversized inputs, internal classification failures, punctuation-only queries (`"???"`), single-token queries (`"dosage"`), and dangling pronouns (`"how do I fix it?"`).
- [x] Expose REST API endpoint: `POST /api/query/understand` in `backend/app/api/query_understanding.py`.
- [x] Register endpoint in `backend/app/main.py` and verify in OpenAPI / Swagger (`/docs`).
- [x] Add comprehensive test suite in `backend/tests/test_query_understanding.py` (18 M2.1 unit & integration tests passing).
- [x] Empirically evaluate 24 standardized queries from Cloud/DevOps and Healthcare domains (100.0% accuracy).

---

## Empirical Classification Benchmark Results (M2.1)

The evaluation suite (`scripts/evaluate_query_understanding.py`) executes 24 standardized domain queries across both domains:

| Metric | Target Standard | Measured Result | Status |
| :--- | :---: | :---: | :---: |
| **Total Standardized Queries** | 24 queries | **24 queries** | Completed |
| **Overall Classification Accuracy** | $\ge 90.0\%$ | **100.0%** (24 / 24 correct) | **Exceeds Target** |
| **Factual Classification Accuracy** | $\ge 80.0\%$ | **100.0%** (6 / 6 correct) | **Perfect Score** |
| **Procedural Classification Accuracy** | $\ge 80.0\%$ | **100.0%** (6 / 6 correct) | **Perfect Score** |
| **Comparative Classification Accuracy** | $\ge 80.0\%$ | **100.0%** (6 / 6 correct) | **Perfect Score** |
| **Ambiguous Classification Accuracy** | $\ge 80.0\%$ | **100.0%** (6 / 6 correct) | **Perfect Score** |
| **Cloud & DevOps Domain Accuracy** | $\ge 90.0\%$ | **100.0%** (12 / 12 correct) | **Perfect Score** |
| **Healthcare Domain Accuracy** | $\ge 90.0\%$ | **100.0%** (12 / 12 correct) | **Perfect Score** |
| **Average Classification Latency** | $< 50\text{ ms}$ | **$< 8\text{ ms}$** per query | **High-Performance** |

### Per-Query Classification Log

| Query ID & Domain | Query Text | Predicted Category | Confidence | Routing Target | Correct? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `CLOUD-FACT-01` | "What is the role of etcd in Kubernetes cluster architecture?" | `factual` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-FACT-02` | "What is the default port number for the Kubernetes API server?" | `factual` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-FACT-03` | "What encryption protocol is required for zero trust network security policy?" | `factual` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-PROC-01` | "How do I configure a rolling update deployment in Kubernetes?" | `procedural` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-PROC-02` | "What are the steps to deploy a container image using Helm charts?" | `procedural` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-PROC-03` | "How to recover an etcd cluster from snapshot after a control plane failure?" | `procedural` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-COMP-01` | "Compare container virtualization with Docker versus hypervisor virtual machines." | `comparative` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-COMP-02` | "What is the difference between kubelet and kube-proxy in worker node responsibilities?" | `comparative` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-COMP-03` | "Compare mutual TLS vs basic authentication for inter-service communication." | `comparative` | 0.8500 | `retrieval_agent` | ✅ YES |
| `CLOUD-AMBI-01` | "kubernetes" | `ambiguous` | 0.9500 | `clarification_system` | ✅ YES |
| `CLOUD-AMBI-02` | "cluster update?" | `ambiguous` | 0.9000 | `clarification_system` | ✅ YES |
| `CLOUD-AMBI-03` | "Why did it fail?" | `ambiguous` | 0.8800 | `clarification_system` | ✅ YES |
| `HEALTH-FACT-01` | "What is the normal resting heart rate range for neonates?" | `factual` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-FACT-02` | "What is the primary concern of clinical investigations according to Declaration of Helsinki?" | `factual` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-FACT-03` | "How many healthy human volunteers participate in Phase 1 clinical trial safety evaluations?" | `factual` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-PROC-01` | "What is the step-by-step triage protocol for an ESI Level 2 emergent patient?" | `procedural` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-PROC-02` | "How to report a serious adverse event within 24 hours to the Institutional Review Board?" | `procedural` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-PROC-03` | "What are the clinical guidelines for administering pediatric resuscitation?" | `procedural` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-COMP-01` | "Compare normal resting heart rate ranges for neonates versus adults." | `comparative` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-COMP-02` | "What are the differences between Phase 1 and Phase 2 clinical trials in goals and cohort size?" | `comparative` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-COMP-03` | "Compare ESI Level 1 immediate resuscitation vs ESI Level 2 emergent triage criteria." | `comparative` | 0.8500 | `retrieval_agent` | ✅ YES |
| `HEALTH-AMBI-01` | "dosage" | `ambiguous` | 0.9500 | `clarification_system` | ✅ YES |
| `HEALTH-AMBI-02` | "patient triage?" | `ambiguous` | 0.9000 | `clarification_system` | ✅ YES |
| `HEALTH-AMBI-03` | "How do I administer it?" | `ambiguous` | 0.8800 | `clarification_system` | ✅ YES |

---

## Detailed Implementation & Verification for M2.2 — Retrieval Agent

### M2.2 Implementation Details
- **Core Agent Module**: `backend/app/agents/retrieval_agent.py` (`RetrievalAgent`, `RetrievalStatus`, `SourceMetadata`, `RetrievedPassage`, `RetrievalAgentRequest`, `RetrievalAgentResponse`).
- **Milestone 1 Reuse**: Composes the existing `SemanticSearchEngine` (`backend/app/retrieval/search.py`), SQLite BLOB vector store (`data/knowledge_base.db`), and cached `all-MiniLM-L6-v2` singleton (`backend/app/ingestion/embedder.py`). Enhanced `SemanticSearchEngine.search()` to deserialize SQLite `chunks.metadata_json` into `RetrievedChunk.metadata` so stored format/page/section metadata is preserved without duplicating SQLite queries.
- **M2.1 Integration**: Provides `retrieve_from_understanding(understanding: QueryUnderstandingResult, ...)` for direct handoff from M2.1, preserving `original_query`, `query_type`, `classification_confidence`, `routing_target`, `key_entities`, `detected_domain`, and `normalized_query`.

### Retrieval Workflow
1. **Input & Config Validation**: Validates `query_type`, `top_k` (`1 <= top_k <= 20`), `similarity_threshold` (`-1.0 <= threshold <= 1.0`), and `query` (non-empty string, `<= 1000` chars). Invalid direct calls safely return `retrieval_status = "invalid_query"` with an explanation; FastAPI rejects malformed payloads with HTTP `400` / `422`.
2. **Ambiguous Routing Boundary**: If `query_type == "ambiguous"` or `routing_target == "clarification_system"`, semantic retrieval is skipped and `retrieval_status = "clarification_required"` is returned (deferring clarification UX to Milestone 3).
3. **Vector Search & Ranking**: Invokes `SemanticSearchEngine.search()` using `all-MiniLM-L6-v2` (384-D L2-normalized query embedding) and vectorized NumPy dot-product cosine similarity against SQLite embeddings.
4. **Threshold Filtering & Top-K Slicing**: Drops all candidates scoring strictly below `similarity_threshold` and returns up to `top_k` chunks ordered strictly in descending order of cosine similarity (`rank = 1..K`).
5. **Metadata Preservation**: Extracts and returns `document_id`, `document_name`, `chunk_id`, `chunk_index`, `domain`, `page_number` (when present), `section` (when present), `similarity_score`, and full `extra_metadata` (`format`, `page_count`, `columns`, `chunk_size_target`, etc.).
6. **Empty & Low-Confidence Safety**: Returns `empty_corpus` when no vectors exist or `unavailable` when `max_similarity_score < similarity_threshold`, always accompanied by `has_sufficient_context = false` and a clear human-readable `explanation`.

### Top-K and Threshold Configuration
| Parameter | Default | Allowed Range | Behavior |
| :--- | :---: | :---: | :--- |
| `top_k` | `5` | `1` to `20` | Maximum ranked passages returned |
| `similarity_threshold` | `0.35` | `-1.0` to `1.0` | Minimum cosine similarity required; chunks below are excluded |
| `domain` | `None` (all domains) | `cloud_devops`, `healthcare`, or `None` | Optional SQLite domain filter |
| `log_to_db` | `True` | `True` / `False` | Audit-logs queries and matches to SQLite tables |

### API Details
- **Endpoint**: `POST /api/agents/retrieve` (`backend/app/api/retrieval_agent.py`, registered in `backend/app/main.py` under tag `retrieval-agent`).
- **Request Model**: `RetrievalAgentRequest` (`query`, `query_type`, optional M2.1 fields `normalized_query`, `classification_confidence`, `routing_target`, `key_entities`, `detected_domain`, plus `domain`, `top_k`, `similarity_threshold`, `session_id`, `log_to_db`).
- **Response Model**: `RetrievalAgentResponse` (`original_query`, `query_type`, `retrieved_chunks`, `relevance_scores`, `source_metadata`, `num_retrieved_chunks`, `has_sufficient_context`, `retrieval_status`, `explanation`, plus `query_id`, `session_id`, `max_similarity_score`, `similarity_threshold`, `top_k`, `total_indexed_chunks`, `domain_filter`, `classification_confidence`, `message`).
- **Error Handling**: Returns HTTP `400 Bad Request` on empty/whitespace queries, HTTP `422 Unprocessable Entity` on invalid Pydantic field types/bounds, and HTTP `500` on unexpected internal failures.

### Verbatim Sample Input & Output

#### Sample 1: Grounded Factual Retrieval (`POST /api/agents/retrieve`)
**Request**:
```json
{
  "query": "What is the role of etcd in Kubernetes cluster architecture?",
  "query_type": "factual",
  "classification_confidence": 0.85,
  "top_k": 2,
  "similarity_threshold": 0.35
}
```
**Response**:
```json
{
  "original_query": "What is the role of etcd in Kubernetes cluster architecture?",
  "query_type": "factual",
  "retrieved_chunks": [
    {
      "chunk_id": "chk_fbe65c507c09",
      "document_id": "doc_437f737cf7bf",
      "document_name": "kubernetes_cluster_setup.txt",
      "domain": "cloud_devops",
      "chunk_index": 2,
      "rank": 1,
      "text": "the Kubernetes API and serves as the front end for control plane communications.\n- etcd: Consistent and highly-available key-value store used as Kubernetes backing store for all cluster state data.\n- kube-scheduler: Watches for newly created Pods with no assigned node and selects an optimal node for them to run on.",
      "similarity_score": 0.7339,
      "page_number": null,
      "section": null,
      "metadata": {
        "format": "txt",
        "encoding": "utf-8",
        "chunk_size_target": 400,
        "chunk_overlap_target": 80
      }
    },
    {
      "chunk_id": "chk_e4ad9c54d8ff",
      "document_id": "doc_437f737cf7bf",
      "document_name": "kubernetes_cluster_setup.txt",
      "domain": "cloud_devops",
      "chunk_index": 4,
      "rank": 2,
      "text": "rocesses including node controller, job controller, and endpoint controller.\n\n3. Worker Node Architecture\nWorker node components run on every node, maintaining running pods and providing runtime environments:\n- kubelet: An agent that runs on each node in the cluster, ensuring that containers are running in a Pod according to PodSpecs.",
      "similarity_score": 0.4881,
      "page_number": null,
      "section": null,
      "metadata": {
        "format": "txt",
        "encoding": "utf-8",
        "chunk_size_target": 400,
        "chunk_overlap_target": 80
      }
    }
  ],
  "relevance_scores": [0.7339, 0.4881],
  "source_metadata": [
    {
      "document_id": "doc_437f737cf7bf",
      "document_name": "kubernetes_cluster_setup.txt",
      "chunk_id": "chk_fbe65c507c09",
      "chunk_index": 2,
      "domain": "cloud_devops",
      "page_number": null,
      "section": null,
      "similarity_score": 0.7339,
      "extra_metadata": {
        "format": "txt",
        "encoding": "utf-8",
        "chunk_size_target": 400,
        "chunk_overlap_target": 80
      }
    },
    {
      "document_id": "doc_437f737cf7bf",
      "document_name": "kubernetes_cluster_setup.txt",
      "chunk_id": "chk_e4ad9c54d8ff",
      "chunk_index": 4,
      "domain": "cloud_devops",
      "page_number": null,
      "section": null,
      "similarity_score": 0.4881,
      "extra_metadata": {
        "format": "txt",
        "encoding": "utf-8",
        "chunk_size_target": 400,
        "chunk_overlap_target": 80
      }
    }
  ],
  "num_retrieved_chunks": 2,
  "has_sufficient_context": true,
  "retrieval_status": "retrieved",
  "explanation": null,
  "max_similarity_score": 0.7339,
  "similarity_threshold": 0.35,
  "top_k": 2,
  "total_indexed_chunks": 40,
  "domain_filter": null,
  "classification_confidence": 0.85,
  "message": "Retrieved 2 relevant passage(s) for factual query (top similarity: 0.7339, threshold: 0.35)."
}
```

#### Sample 2: Unavailable / Below-Threshold Query
```json
{
  "original_query": "What are the official rules of test cricket?",
  "query_type": "factual",
  "retrieved_chunks": [],
  "relevance_scores": [],
  "source_metadata": [],
  "num_retrieved_chunks": 0,
  "has_sufficient_context": false,
  "retrieval_status": "unavailable",
  "explanation": "No sufficiently relevant passages were found in the indexed knowledge base. Highest observed cosine similarity score (0.2644) is below the configured minimum relevance threshold (0.35).",
  "max_similarity_score": 0.2644,
  "similarity_threshold": 0.35,
  "top_k": 2,
  "total_indexed_chunks": 40
}
```

### Actual Test Results (Verified Execution)
- **M2.2 Retrieval Agent Suite (`backend/tests/test_retrieval_agent.py`)**: **15 / 15 passed** in `31.47s` (factual, procedural, comparative, unavailable, Cloud & DevOps + Healthcare domains, Top-K ranking, threshold filtering, metadata preservation including `page_number`/`section`, empty corpus, invalid inputs, ambiguous short-circuit, M2.1→M2.2 integration, API handler, and OpenAPI verification).
- **Full Regression Suite (`pytest -q`)**: **84 / 84 passed** in `31.72s` (`0 failed`, `0 skipped`):
  - Milestone 1 tests: **51 / 51 passed**
  - Milestone 2.1 tests: **18 / 18 passed**
  - Milestone 2.2 tests: **15 / 15 passed**

### Known Limitations (M2.2)
- **Per-Chunk Page/Section Granularity in Milestone 1 Extractors**: Milestone 1's PDF/DOCX extractors store document-level `page_count` / `paragraph_count` rather than per-chunk `page_number` or `section` headings in `metadata_json`. The Retrieval Agent extracts and preserves `page_number` and `section` whenever present in chunk metadata (verified via unit test) and returns `null` when absent.
- **Overlapping Chunk Deduplication**: Adjacent sliding-window chunks from the same document can both appear in Top-K when both score above threshold (e.g., `chunk_index` 2 and 4).
- **No Answer Generation or Clarification**: By design, answer synthesis is deferred to **M2.3**, multi-agent orchestration to **M2.4**, and ambiguous clarification handling to **Milestone 3**.

---

## Detailed Implementation & Verification for M2.3 — Response Generation Agent

### M2.3 Implementation Details
- **Core Agent Module**: `backend/app/agents/response_generation.py` (`ResponseGenerationAgent`, `ResponseGeneratorProvider`, `GroundedExtractiveSynthesisProvider`, `ConfidenceLevel`, `GenerationStatus`, `GroundednessStatus`, `SourceCitation`, `ConfidenceIndicator`, `ResponseGenerationRequest`, `ResponseGenerationResponse`).
- **Modular Provider Interface**: Because no paid LLM API or local generative LLM runtime is configured in `requirements.txt`, M2.3 defines an abstract `ResponseGeneratorProvider` interface and ships with `GroundedExtractiveSynthesisProvider` (`grounded_extractive_synthesis_v1`) as the default 100% offline, deterministic, zero-dependency provider. Any local (e.g., Ollama) or hosted LLM adapter can be plugged in via `ResponseGenerationAgent(provider=...)` without changing schemas, prompts, citation checks, or API routes.
- **M2.2 Integration**: Provides `generate_from_retrieval(retrieval_response: RetrievalAgentResponse)` for modular handoff from M2.2 without starting M2.4 orchestration.

### Prompt Design
`ResponseGenerationAgent.build_prompt(query, query_type, chunks)` constructs a structured grounded prompt combining:
1. **`SYSTEM_PROMPT`**: Enforces 5 strict grounding rules — answer only from supplied context, never invent unsupported facts, distinguish supported vs missing information, explicitly report insufficient evidence, and cite only actual retrieved chunks (`[Doc: <name>, Chunk: <index>]`).
2. **`QUERY_TYPE_PROMPTS`**: Category-tailored instructions for `FACTUAL` (concise definitions/metrics), `PROCEDURAL` (ordered step-by-step protocol), `COMPARATIVE` (side-by-side documented contrast with missing-side transparency), and `AMBIGUOUS` (defer to clarification).
3. **Numbered Context Blocks**: Injects each retrieved chunk with its `Doc`, `DocID`, `ChunkID`, `ChunkIndex`, `Score`, and optional `Page`/`Section` metadata.

### Generation Workflow
1. **Input & Type Validation**: Rejects `None`, empty/whitespace, non-string, oversized (`> 1000` chars), or invalid `query_type` inputs with `generation_status = "invalid_input"`.
2. **Ambiguous Boundary Enforcement**: If `query_type == "ambiguous"` or `retrieval_status == "clarification_required"`, returns `generation_status = "clarification_required"` without invoking Milestone 3 logic.
3. **Evidence Sufficiency Gate**: Rejects empty retrieval results, `has_sufficient_context == False`, or chunks below `min_relevance_threshold` (default `0.35`), returning `generation_status = "unavailable"`, `groundedness_status = "insufficient_evidence"`, empty `citations`, `confidence.level = "low"`, and an explicit `unavailable_message`.
4. **Prompt Construction & Provider Invocation**: Renders the grounded prompt and invokes `self.provider.generate(...)` inside a failure guard (`generation_status = "generation_error"` on provider exceptions).
5. **Post-Generation Groundedness & Citation Guardrail**: Verifies that every inline `[Doc: ..., Chunk: ...]` citation refers strictly to an actual retrieved chunk and checks lexical overlap between generated answer tokens and supplied chunk tokens (`min_grounding_overlap = 0.20`). Fabricated citations or hallucinated answers are blocked (`groundedness_status = "unsupported_blocked"`).
6. **Attribution & Confidence Assembly**: Builds verifiable `SourceCitation` records strictly from actual retrieved chunks and computes the application-level `ConfidenceIndicator`.

### Source Attribution Mechanism
Every `SourceCitation` entry is constructed directly from M2.2's `RetrievedPassage` / `SourceMetadata` objects and includes `document_name`, `document_id`, `chunk_id`, `chunk_index`, `page_number` (when available), `section` (when available), `relevance_score`, and `domain`. Deduplication by `chunk_id` and post-generation inline-citation validation guarantee no fabricated citations can be emitted.

### Confidence Indicator Calculation
The application-level confidence indicator (`ConfidenceIndicator`, explicitly tagged `is_calibrated_probability = False`) uses a transparent heuristic weighted formula when sufficient evidence is available:

$$\text{score} = 0.55 \times \text{top\_score} + 0.25 \times \text{mean\_top3\_score} + 0.10 \times \text{evidence\_coverage} + 0.10 \times \text{query\_term\_support}$$

- `evidence_coverage = min(len(supporting_chunks) / 3.0, 1.0)`
- `query_term_support`: fraction of significant query keywords present in supporting chunk text.
- **Tiers**:
  - `HIGH`: `score >= 0.65` and `top_score >= 0.60`
  - `MEDIUM`: `score >= 0.45` (or `top_score >= 0.45`)
  - `LOW`: `score < 0.45` or insufficient/unavailable evidence (clamped to `<= 0.34`, or `0.0` when empty)

### API Details (`POST /api/agents/generate`)
- **Router**: `backend/app/api/response_generation.py`, registered in `backend/app/main.py` under tag `response-generation-agent`.
- **Request Model**: `ResponseGenerationRequest` (`query`, `query_type`, `retrieved_chunks`, `relevance_scores`, `source_metadata`, `has_sufficient_context`, `retrieval_status`, `retrieval_explanation`, `min_relevance_threshold`, `session_id`).
- **Response Model**: `ResponseGenerationResponse` (`original_query`, `query_type`, `generated_answer`, `citations`, `confidence`, `groundedness_status`, `generation_status`, `has_sufficient_evidence`, `unavailable_message`, `provider_name`, `prompt_used`, `session_id`).
- **Error Handling**: HTTP `400 Bad Request` for empty/null queries, HTTP `422` for schema validation errors, HTTP `500` for unexpected server exceptions.

### Verbatim Sample API Outputs

#### Sample 1: Grounded Factual Answer (Cloud & DevOps)
```json
{
  "original_query": "What is the role of etcd in Kubernetes cluster architecture?",
  "query_type": "factual",
  "generated_answer": "Based on the retrieved knowledge base documents:\n- etcd: Consistent and highly-available key-value store used as Kubernetes backing store for all cluster state data. [Doc: kubernetes_cluster_setup.txt, Chunk: 2]\n- the Kubernetes API and serves as the front end for control plane communications. [Doc: kubernetes_cluster_setup.txt, Chunk: 2]\n- kube-scheduler: Watches for newly created Pods with no assigned node and selects an optimal node for them to run on. [Doc: kubernetes_cluster_setup.txt, Chunk: 2]",
  "citations": [
    {
      "document_name": "kubernetes_cluster_setup.txt",
      "document_id": "doc_437f737cf7bf",
      "chunk_id": "chk_fbe65c507c09",
      "chunk_index": 2,
      "page_number": null,
      "section": null,
      "relevance_score": 0.7339,
      "domain": "cloud_devops"
    },
    {
      "document_name": "kubernetes_cluster_setup.txt",
      "document_id": "doc_437f737cf7bf",
      "chunk_id": "chk_e4ad9c54d8ff",
      "chunk_index": 4,
      "page_number": null,
      "section": null,
      "relevance_score": 0.4881,
      "domain": "cloud_devops"
    }
  ],
  "confidence": {
    "level": "high",
    "score": 0.7031,
    "is_calibrated_probability": false,
    "explanation": "High application-level confidence (score=0.7031; heuristic indicator, not a calibrated probability) derived from top similarity (0.7339), mean top-3 similarity (0.6110), 2 supporting chunk(s) (coverage=0.67), and query term support (0.80)."
  },
  "groundedness_status": "grounded",
  "generation_status": "answered",
  "has_sufficient_evidence": true,
  "unavailable_message": null,
  "provider_name": "grounded_extractive_synthesis_v1"
}
```

#### Sample 2: Unavailable / Unsupported Query
```json
{
  "original_query": "What are the official rules of test cricket?",
  "query_type": "factual",
  "generated_answer": "No sufficiently relevant passages were found in the indexed knowledge base. Highest observed cosine similarity score (0.2644) is below the configured minimum relevance threshold (0.35).",
  "citations": [],
  "confidence": {
    "level": "low",
    "score": 0.0,
    "is_calibrated_probability": false,
    "explanation": "Low application-level confidence: upstream retrieval reported insufficient relevant context."
  },
  "groundedness_status": "insufficient_evidence",
  "generation_status": "unavailable",
  "has_sufficient_evidence": false,
  "unavailable_message": "No sufficiently relevant passages were found in the indexed knowledge base. Highest observed cosine similarity score (0.2644) is below the configured minimum relevance threshold (0.35).",
  "provider_name": "grounded_extractive_synthesis_v1"
}
```

### Actual Test Results (Verified Execution)
- **M2.3 Response Generation Suite (`backend/tests/test_response_generation.py`)**: **14 / 14 passed** (factual/procedural/comparative across both domains, unavailable/empty/low-confidence handling, exact citation metadata mapping including `page_number`/`section`, hallucination & fabricated-citation blocking via mock providers, high/medium/low confidence tiers, prompt template check, invalid inputs, provider failure safety, FastAPI handler, and OpenAPI registration).
- **Full Regression Suite (`pytest -q`)**: **98 / 98 passed** in `35.22s` (`0 failed`, `0 skipped`):
  - Milestone 1 tests: **51 / 51 passed**
  - M2.1 tests: **18 / 18 passed**
  - M2.2 tests: **15 / 15 passed**
  - M2.3 tests: **14 / 14 passed**

### Known Limitations (M2.3)
- **No Configured Generative LLM**: Because no external paid LLM API or local LLM weight runtime is installed in this project, the default provider performs deterministic extractive synthesis rather than abstractive paraphrasing. It is strictly grounded and zero-hallucination, though less conversational than an abstractive LLM; a pluggable LLM can be dropped into `ResponseGeneratorProvider` whenever configured.
- **Heuristic Confidence Indicator**: `ConfidenceIndicator.score` is an application-level composite heuristic (`is_calibrated_probability = False`), not a statistically calibrated probability.
- **Lexical Grounding Guardrail**: When an abstractive LLM provider is plugged in, synonym-heavy paraphrasing with low surface token overlap (`< 0.20`) could trigger a conservative groundedness block unless `min_grounding_overlap` is tuned or replaced with an NLI/entailment verifier.
- **Chunk Boundary Fragments**: Sliding-window chunks that start mid-sentence can surface partial leading clauses in extractive mode.

---

## Detailed Implementation & Verification for M2.4 — Orchestration Layer

### M2.4 Architecture & Execution Flow
- **Core Module**: `backend/app/agents/orchestrator.py` (`QueryResolutionOrchestrator`, `OrchestrationRequest`, `OrchestrationResponse`, `OrchestrationError`).
- **API Integration**: `backend/app/api/orchestrator.py` exposing `POST /api/query/resolve` (registered in `backend/app/main.py` under tag `orchestration`).
- **Sequential Pipeline**:
  1. **Validation**: Checks non-empty string, `<= 1000` chars, `1 <= top_k <= 20`, and `-1.0 <= similarity_threshold <= 1.0`.
  2. **M2.1 Query Understanding**: Invokes `QueryUnderstandingAgent.understand_query(...)` using the cached singleton (`get_query_understanding_agent()`).
  3. **Ambiguous Short-Circuit**: If `query_type == "ambiguous"` or `requires_clarification` is `True`, halts immediately before retrieval/generation and returns `clarification_required = True` (`generation_status = "clarification_required"`). Milestone 3 clarification logic is not implemented.
  4. **M2.2 Retrieval**: Direct in-memory handoff via `RetrievalAgent.retrieve_from_understanding(...)`.
  5. **M2.3 Response Generation**: Direct in-memory handoff via `ResponseGenerationAgent.generate_from_retrieval(...)` (also handles `unavailable` / `empty_corpus` consistently).
  6. **Standardized Response**: Zero-copy assembly reusing existing `QueryUnderstandingResult`, `SourceMetadata`, `SourceCitation`, and `ConfidenceIndicator` Pydantic models.

### Complexity & Efficiency Analysis
Let $L$ = query length, $P$ = lexical rule count (constant), $N$ = indexed chunks in SQLite, $d = 384$ (MiniLM embedding dimension), $K = \text{top\_k} \le 20$, and $U$ = sentences across Top-$K$ chunks:
- **Stage 0 (Validation) & Ambiguous Short-Circuit**: $O(1)$ time and $O(1)$ space.
- **Stage 1 (Query Understanding)**: $O(L \cdot P + d)$ time (model & 4 anchor embeddings cached once in memory), $O(d)$ space.
- **Stage 2 (Retrieval)**: $O(N \cdot d + N \log N)$ time for loading $N$ vectors from SQLite, vectorized NumPy dot product, and sorting; $O(N \cdot d)$ space.
- **Stage 3 (Response Generation)**: $O(U \log U + C)$ time (where $C$ is total tokens in Top-$K$ chunks) and $O(C)$ space.
- **Stage 4 (Orchestration Assembly)**: $O(1)$ reference wiring (reuses `retrieval.source_metadata` and `generation.citations` without copying).

### Actual Test Results (Verified Execution)
- **M2.4 Orchestration Suite (`backend/tests/test_orchestrator.py`)**: **12 / 12 passed** in `26.57s` (factual/procedural/comparative across both domains, ambiguous short-circuit spy verification, no-relevant/low-confidence/empty-corpus handling, classification/retrieval/generation failure isolation without stack trace leakage, invalid input validation, end-to-end citation & page/section metadata preservation, singleton reuse, FastAPI HTTP 400, and OpenAPI registration).
- **Complete Regression Suite (`pytest -q`)**: **110 / 110 passed** in `34.11s` (`0 failed`, `0 skipped`):
  - Milestone 1: **51 / 51 passed**
  - M2.1: **18 / 18 passed**
  - M2.2: **15 / 15 passed**
  - M2.3: **14 / 14 passed**
  - M2.4: **12 / 12 passed**

### Post-Implementation Audit & Optimizations Verified
- **Eliminated Duplicate Query Encoding (`embedder.py`)**: Added `@lru_cache(maxsize=256)` via `encode_query()` shared between M2.1 and M1/M2.2 (verified cache hit = 100% on second call within `resolve_query`).
- **Top-K Selection via `np.argpartition` (`search.py`)**: Reduced Top-K selection from $O(N \log N)$ full sort to $O(N + K \log K)$ and eliminated redundant `np.vstack().astype()` buffer copy.
- **M2.1 Case Bug & Pre-Compilation (`query_understanding.py`)**: Fixed case-sensitivity bug on 2-word question phrases (`"Define etcd"`), pre-compiled regexes into a single $O(L)$ entity scan, eliminated duplicate entity extraction, and cached anchor vectors at module level.
- **M2.3 Answer Quality Refinement (`response_generation.py`)**: Added truncated-fragment/heading/table-header filtering, substring deduplication, narrative document ordering for procedural steps, entity-balanced comparative extraction with missing-side disclosure, and unified `_tokenize_terms()`.
- **Shared API Singletons**: Cached singletons across `query_understanding.py`, `retrieval_agent.py`, `response_generation.py`, and `orchestrator.py`.
- **Final Audit Regression Suite (`pytest -q`)**: **112 / 112 passed** in `38.19s` (51 M1 + 19 M2.1 + 15 M2.2 + 15 M2.3 + 12 M2.4).

---

## Milestone 2 Boundaries & Next Steps

* **Current State**: Milestone 2 (M2.1, M2.2, M2.3, M2.4) is audited, optimized, verified (**116 / 116 passing**), and backward compatible with all Milestone 1 endpoints.
* **Important Restriction**: **Milestone 3** (Clarification Agent, Conversation Memory, and Voice Interface) has **not** been started and awaits explicit user review and approval.

---

## Adaptation to RAG Knowledge Assistant ("Nexus AI")

### Overview
In accordance with design and workflow specifications, the Milestone 2 presentation and orchestration layers were adapted to match the **Nexus AI** reference interfaces:
- **Left Sidebar**: Permanent workspace navigation (`Overview`, `Knowledge Base`, `Ask Documents`, `Retrieval Explorer`, `Evaluation`) with active dot indicators and workspace profile badge.
- **Top Bar**: Workspace title, subtitle, and live `• Workspace active` status indicator.
- **Overview Dashboard**: 4 KPI cards (`Documents Processed`, `Knowledge Chunks`, `Queries Executed`, `Embedding Dimensions: 384 all-MiniLM-L6-v2`), dynamic recent documents list with `✓ Reused and indexed` status badges, and AI Workspace callout card.
- **Ask Documents**: Grounded response cards displaying user question, synthesized grounded answer, transparent application-level confidence metric, and separated evidence cards per retrieved chunk.
- **Structured Data / Ticket Cards**: When CSV tabular passages are retrieved, renders clean dark-themed tables with `TICKET ID`, `CATEGORY`, `ISSUE`, `RESOLUTION`, `PRIORITY` (`Medium`/`P2` in amber pills), `STATUS` (`Open`/`P1` in blue/amber pills), chunk ID, relevance scores, and instant clipboard `Copy passage` actions.
- **Removed Prototype & Swagger Labels**: Removed visible Swagger / OpenAPI testing navigation links from the user dashboard and stripped prototype labels while maintaining backend FastAPI `/docs` routes for automated testing.
- **Grounded Safeguards**: Added tests for unsupported question refusal, weak retrieval cutoff, contradictory multi-source preservation, and citation integrity.

### Final Verification
- **Total Test Suite**: **116 / 116 passed** (`23.55s`):
  - Milestone 1 Ingestion, Extraction & Retrieval: **51 / 51 passed**
  - M2.1 Query Understanding Agent: **19 / 19 passed**
  - M2.2 Retrieval Agent: **15 / 15 passed**
  - M2.3 Response Generation Agent: **19 / 19 passed** (including 4 new grounded safeguard tests)
  - M2.4 Orchestration Layer: **12 / 12 passed**

