# Final Project Report — AI-Based Knowledge Retrieval Platform with Query Resolution System

## 1. Problem Statement & Objectives

Organizations maintain operational policies, technical procedures, clinical guidelines, and financial controls across heterogeneous files (`.pdf`, `.docx`, `.txt`, `.csv`). Users querying these documents frequently submit underspecified requests, domain abbreviations, or multi-turn follow-ups, while standard LLM assistants risk hallucinating unsupported facts or obscuring source provenance.

### Project Objectives (Milestones 1–4)
1. **Milestone 1**: Build an offline-capable document ingestion pipeline supporting extraction, cleaning, sliding-window chunking, 384-D vector embedding (`all-MiniLM-L6-v2`), and SQLite storage.
2. **Milestone 2**: Implement evidence-grounded RAG agents — Query Understanding (M2.1), Retrieval (M2.2), Response Generation (M2.3), and Orchestration (M2.4) — enforcing citation verification and safe abstention on weak evidence.
3. **Milestone 3**: Add interactive Clarification (M3.1), Conversation Memory with domain context-switching isolation (M3.2), Web Speech API Voice Input & Text-to-Speech (M3.3), and an expandable Response Transparency Panel (M3.4).
4. **Milestone 4**: Implement Query Analytics & Knowledge Gap Detection (M4.1), run three-domain E2E testing (M4.2), execute empirical retrieval/routing/prompt/voice optimizations (M4.3), and deliver complete technical documentation and final demonstration (M4.4).

---

## 2. System Design & Implementation Summary

- **Backend (`FastAPI` + `SQLite`)**: In-process multi-agent orchestration via `QueryResolutionOrchestrator` reusing singleton embeddings (`all-MiniLM-L6-v2`) and agent instances without internal HTTP overhead.
- **Knowledge Domains Indexed**:
  - `cloud_devops` (`kubernetes_cluster_setup.txt`, `ci_cd_deployment_pipeline.docx`, `network_security_policy.pdf`, `server_incident_metrics.csv`)
  - `healthcare` (`clinical_trial_protocol.txt`, `hospital_patient_triage_guidelines.docx`, `pediatric_vaccination_schedule.pdf`, `vital_signs_reference_ranges.csv`)
  - `finance_compliance` (`expense_reimbursement_policy.txt`, `vendor_onboarding_sop.docx`, `financial_audit_controls.pdf`, `quarterly_budget_variance.csv`)
- **M4.1 Analytics Isolation**: `query_analytics` stores resolution paths, normalized topic themes, confidence scores, top similarity scores, response latencies, and referenced sources separately from permanent KB tables (`documents`, `chunks`, `embeddings`), and clusters repeated unanswered/low-confidence queries via normalized term-overlap matching.
- **Frontend (`frontend/index.html`)**: Clean single-page dashboard providing document upload, question input, Web Speech STT/TTS with spoken-punctuation normalization (`normalizeVoiceTranscript`) and browser fallback notices, inline clarification prompts, session memory viewer, expandable Response Transparency Panel, and filtered Query Analytics & Knowledge Gaps view.

---

## 3. Empirical Testing & Optimization Results

### 3.1 Automated Test Suite Verification (`pytest`)
- **Result**: **`133 passed in 39.76s`** (`.\.venv\Scripts\pytest.exe -v`) covering unit, integration, API, HTTP end-to-end, multi-domain, analytics, clarification, memory, grounding, and UI checks with zero failures or skipped assertions.

### 3.2 Parameter Sweep & Before/After Optimization (`scripts/evaluate_m4_optimization.py`)
Evaluated consistently on 9 representative multi-domain queries (factual, procedural, comparative, abbreviation queries such as `k8s`/`mTLS`/`PO`/`SOX`, ambiguous query `"policy"`, and out-of-scope abstention query) across all 3 knowledge domains (`evaluation/m4_optimization_report.json`):

#### Chunking & Similarity Threshold Sweep
| Chunk Size | Overlap | Total Chunks | Similarity Threshold | Retrieval Hit Rate | Grounded Answer Accuracy | OOD Abstention Accuracy | Avg Top Similarity | Mean Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 300 | 30 | 58 | 0.25 | 1.0 | 1.0 | 0.0 | 0.6260 | 37.48 |
| 300 | 30 | 58 | 0.30 | 1.0 | 1.0 | 1.0 | 0.6260 | 3.81 |
| 300 | 30 | 58 | 0.35 | 1.0 | 1.0 | 1.0 | 0.6260 | 3.75 |
| 400 | 60 | 46 | 0.25 | 1.0 | 1.0 | 0.0 | 0.6618 | 4.30 |
| 400 | 60 | 46 | 0.30 | 1.0 | 1.0 | 1.0 | 0.6618 | 4.08 |
| **400** | **60** | **46** | **0.35** | **1.0** | **1.0** | **1.0** | **0.6618** | **3.82** |
| 500 | 100 | 35 | 0.25 | 1.0 | 1.0 | 0.0 | 0.6484 | 4.19 |
| 500 | 100 | 35 | 0.30 | 1.0 | 1.0 | 1.0 | 0.6484 | 3.88 |
| 500 | 100 | 35 | 0.35 | 1.0 | 1.0 | 1.0 | 0.6484 | 3.83 |

Key sweep insight: Lowering threshold to `0.25` degraded out-of-domain abstention accuracy to `0.0` across all chunk sizes, whereas `chunk_size=400, chunk_overlap=60, similarity_threshold=0.35` achieved peak average top cosine similarity (`0.6618`) alongside `1.0` retrieval hit rate, `1.0` grounded answer accuracy, and `1.0` OOD abstention accuracy.

#### Before vs. After M4.3 Optimization Comparison
| Metric | Before (`chunk=500/100`, `thresh=0.35`, Pre-M4.3) | After (`chunk=400/60`, `thresh=0.35`, M4.3 Optimized) | Delta |
| :--- | :---: | :---: | :---: |
| Routing Accuracy | 1.0000 | 1.0000 | — |
| Clarification Accuracy | 1.0000 | 1.0000 | — |
| Retrieval Hit Rate | 1.0000 | 1.0000 | — |
| Grounded Answer Accuracy | 1.0000 | 1.0000 | — |
| OOD Abstention Accuracy | 1.0000 | 1.0000 | — |
| Avg Top Similarity | 0.6326 | **0.6618** | **+0.0292 (+4.6%)** |
| Avg Confidence Score | 0.6334 | **0.6587** | **+0.0253 (+4.0%)** |
| Mean Query Latency | 4.30 ms | 4.90 ms | +0.60 ms |

### 3.3 Implemented M4.3 Code Optimizations
- **Query Understanding (`query_understanding.py`)**: Expanded 3-domain entity recognition (`finance_compliance`) and domain abbreviation expansion (`k8s`, `mtls`, `po`, `sox`, `rfp`).
- **Retrieval Agent (`retrieval_agent.py`)**: Added near-duplicate chunk filtering via token Jaccard similarity (`threshold=0.85`) preserving diverse top-K passages.
- **Response Synthesis (`response_generation.py`)**: Fixed trailing-period and `snake_case` tokenization in `_tokenize_terms()`, weighted exact token overlap (`0.68`) + dense similarity (`0.32`) + `+0.06` numeric precision bonus in `_collect_candidate_units()`, and tightened strict grounding/numeric prompts.
- **Conversation Memory & Clarification (`conversation_memory.py`, `clarification_agent.py`)**: Bounded memory context summaries (`max_context_chars=600`), stripped inline `[Doc: ...]` noise from summaries, and expanded multi-domain clarification disambiguation options (`policy`, `approval`, `audit`, `budget`).
- **Voice Interaction (`frontend/index.html`)**: Added spoken punctuation normalization (`normalizeVoiceTranscript`), browser compatibility notice (`#voice-compat-banner`), and transient speech error recovery guidance.

### 3.4 Three-Domain Demonstration Verification (`scripts/run_final_demo.py`)
- Ingested 12 multi-format files across 3 domains into 46 indexed chunks (`16` cloud_devops, `17` healthcare, `13` finance_compliance).
- Verified 11 live demonstration queries across factual, procedural, comparative, clarification round-trip, multi-turn follow-up, cross-domain switching, voice transcript resolution, and repeated out-of-scope queries (`cryptocurrency treasury custody`), generating `1` recurring HIGH-severity knowledge gap (`cryptocurrency custody treasury`, count=2).

---

## 4. Limitations & Future Enhancements

1. **Extractive Synthesis**: Answers are assembled deterministically from retrieved evidence units rather than a generative paraphrasing LLM; this eliminates generative hallucination at the cost of occasional extractive phrasing.
2. **Browser-Dependent Web Speech API**: Voice STT/TTS depends on browser engine support (`SpeechRecognition` / `webkitSpeechRecognition`, `speechSynthesis`); automated Python tests verify frontend code integrity, while live microphone testing requires Chrome/Edge.
3. **Future Enhancements**: Optional local quantized LLM synthesis behind strict citation-verification guards, BM25 + dense reciprocal rank fusion for large tabular datasets, and CSV/JSON analytics export.
