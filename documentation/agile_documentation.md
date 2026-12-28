# Agile Software Development Documentation
**Project:** AI-Based Knowledge Retrieval Platform with Query Resolution System (RAG Knowledge Assistant)  
**Methodology:** Iterative Agile Scrum (4 Sprints aligned to Milestones 1–4)  
**License:** MIT License (`Copyright (c) 2025 Vidzai Digital`)

---

## 1. Product Vision & Stakeholders

- **Product Vision:** Deliver an accurate, offline-capable, evidence-grounded multi-agent Retrieval-Augmented Generation (RAG) platform that lets users upload multi-format organizational documents, ask questions by text or voice, resolve ambiguities through interactive clarification and session memory, inspect supporting citations transparently, and uncover knowledge base gaps through continuous query analytics.
- **Target Personas:**
  - **Knowledge Worker / Analyst:** Needs fast, cited answers without hallucination across Cloud/DevOps, Healthcare, and Finance/Compliance documents.
  - **Compliance / Knowledge Manager:** Uses Query Analytics & Knowledge Gap Detection to spot recurring unanswered topics and missing documentation.
  - **Platform Engineer:** Maintains modular agents, deterministic test coverage, and local/cloud deployability.

---

## 2. Agile Framework & Cadence

| Element | Practice Used |
| :--- | :--- |
| **Framework** | Scrum with 4 milestone-aligned Sprints |
| **Artifacts** | Product Backlog, Sprint Backlogs, Increment Checklists, Test Reports, Optimization Benchmarks |
| **Definition of Ready (DoR)** | Clear acceptance criteria, domain sample inputs identified, target API/UI schema agreed |
| **Definition of Done (DoD)** | Code modular & documented, zero M1 regressions, automated `pytest` tests passing (`100%`), UI verified, changes committed to Git |
| **Quality Gates** | Evidence grounding rules (no fabricated chunk IDs/citations), isolated operational storage (memory & analytics separated from KB), reproducible benchmarks |

---

## 3. Product Backlog & Epic Breakdown

| Epic ID | Epic Name | Sprint | Priority | Status |
| :--- | :--- | :---: | :---: | :---: |
| **EP-1** | Knowledge Ingestion & Vector Storage Pipeline | Sprint 1 | P0 (Critical) | Done |
| **EP-2** | Evidence-Grounded Multi-Agent Query Resolution (M2.1–M2.4) | Sprint 2 | P0 (Critical) | Done |
| **EP-3** | Interactive Clarification, Memory, Voice & Transparency (M3.1–M3.4) | Sprint 3 | P1 (High) | Done |
| **EP-4** | Query Analytics, Multi-Domain E2E Testing, Optimization & Delivery (M4.1–M4.4) | Sprint 4 | P1 (High) | Done |

---

## 4. Sprint-by-Sprint Execution & User Stories

### Sprint 1 — Milestone 1: Knowledge Base Ingestion & Vector Store
- **Sprint Goal:** Establish reliable multi-format ingestion, cleaning, chunking, dense vector indexing, and cosine search.
- **User Stories:**
  - **US-1.1:** *As a user, I can upload `.pdf`, `.docx`, `.txt`, and `.csv` files up to 10 MB so organizational knowledge is indexed cleanly.*  
    **Acceptance Criteria:** Validates file extension/size, computes SHA-256 hash to prevent duplicate re-indexing, stores metadata in SQLite `documents`.
  - **US-1.2:** *As the system, I clean and chunk documents using sliding windows and generate 384-D embeddings (`all-MiniLM-L6-v2`) so semantic search runs offline.*  
    **Acceptance Criteria:** Stores chunks and 1536-byte `float32` BLOBs in `chunks` & `embeddings` with foreign-key integrity.
- **Sprint 1 Review & Retrospective:** Passed all unit tests for extractors, cleaner, chunker, embedder, and DB CRUD; kept offline HuggingFace loading fast via cached singleton model loading.

---

### Sprint 2 — Milestone 2: Grounded RAG Agents & Dashboard
- **Sprint Goal:** Build Query Understanding (M2.1), Retrieval (M2.2), Evidence-Grounded Response Generation (M2.3), Orchestration (M2.4), and a clean UI.
- **User Stories:**
  - **US-2.1 (M2.1):** *As a system, I classify queries as `factual`, `procedural`, `comparative`, or `ambiguous` and detect domains/entities.*
  - **US-2.2 (M2.2):** *As a user, I receive top-K semantically ranked chunks filtered by relevance threshold with full document/chunk metadata.*
  - **US-2.3 (M2.3):** *As a user, I receive answers strictly grounded in retrieved chunks with inline `[Doc, Chunk]` citations, heuristic confidence, partial-evidence warnings, and safe abstention when evidence is missing.*
  - **US-2.4 (M2.4 + UI):** *As a user, I can upload documents and ask questions in a distraction-free dashboard (without prototype/Swagger clutter).*
- **Sprint 2 Retrospective:** Early extractive phrasing contained heading fragments; resolved by adding clean-unit filtering and ordered procedural/comparative formatters.

---

### Sprint 3 — Milestone 3: Clarification, Memory, Voice & Transparency
- **Sprint Goal:** Support multi-turn human-in-the-loop disambiguation, voice interaction, and inspectable evidence transparency.
- **User Stories:**
  - **US-3.1 (M3.1):** *As a user, when my query is vague (`"policy"`), incomplete, or unresolved multi-part, the Clarification Agent asks targeted follow-up questions and merges my reply.*
  - **US-3.2 (M3.2):** *As a user, follow-up pronouns (`"How does kubelet work alongside it?"`) resolve from session memory without leaking context across domain switches.*
  - **US-3.3 (M3.3):** *As a user, I can speak queries via Web Speech API STT (`Start`/`Stop`/`Restart`) and listen to answers via TTS (`Read Aloud`/`Pause`/`Resume`/`Stop`).*
  - **US-3.4 (M3.4):** *As a user, I can expand the Response Transparency Panel to inspect clickable citation chips, chunk IDs, relevance scores, and raw source passages.*
- **Sprint 3 Retrospective:** Isolated `conversation_sessions` and `conversation_turns` from permanent KB tables; kept bounded history (`max_context_chars`) to prevent prompt bloat.

---

### Sprint 4 — Milestone 4: Analytics, 3-Domain E2E Testing, Optimization & Handover
- **Sprint Goal:** Add continuous gap detection analytics, validate >= 3 knowledge domains, empirically optimize retrieval/prompts/voice, and deliver complete documentation.
- **User Stories:**
  - **US-4.1 (M4.1):** *As a knowledge manager, I can view filtered query analytics (`domain`, `query_type`, `confidence`, `status`, `date`) and recurring unanswered knowledge gaps in an isolated `query_analytics` store.*
  - **US-4.2 (M4.2):** *As QA, I validate E2E ingestion, QA, clarification, memory, context switching, and gap detection across `cloud_devops`, `healthcare`, and `finance_compliance` (12 docs, 46 chunks).*
  - **US-4.3 (M4.3):** *As an ML engineer, I benchmark chunking/threshold sweeps and optimize abbreviation expansion (`k8s`, `mtls`, `po`, `sox`, `rfp`), Jaccard deduplication, numeric unit weighting, and voice punctuation normalization.*
  - **US-4.4 (M4.4):** *As a stakeholder, I receive Technical Documentation, Final Project Report, Runnable Demo (`run_final_demo.py`), and Executive Presentation (`RAG_Knowledge_Assistant_Presentation.pptx`).*
- **Sprint 4 Review & Defects Resolved:**
  - Fixed trailing-dot/snake_case tokenizer mismatches (`_tokenize_terms`) and adjusted evidence scoring (`0.68 overlap + 0.32 similarity + 0.06 numeric bonus`) so exact tabular rows (`CC-412 Marketing`) rank accurately.
  - Upgraded `QueryAnalyticsAgent` gap clustering to merge paraphrases sharing >= 2 normalized topic stems.
  - Verified **133 / 133** automated tests passing in `39.76s` and `+4.6%` Avg Top Similarity (`0.6326 -> 0.6618`) in M4.3 A/B benchmarking.

---

## 5. Sprint Velocity & Quality Metrics Summary

| Sprint / Milestone | Delivered Capabilities | Automated Test Growth | Key Quality Gate Outcome |
| :--- | :--- | :---: | :--- |
| **Sprint 1 (M1)** | Ingestion, chunking, 384-D SQLite vector store | Foundation tests | 1536-byte BLOB integrity & SHA-256 deduplication |
| **Sprint 2 (M2)** | QUA, Retrieval, Grounded RGA, Orchestrator, Clean UI | Unit + API + Grounding | Zero fabricated citations; safe OOD abstention |
| **Sprint 3 (M3)** | Clarification, Session Memory, Voice STT/TTS, Transparency | +Clarify/Memory/UI E2E | Isolated session memory + WCAG-clear UI evidence |
| **Sprint 4 (M4)** | Analytics, `finance_compliance` domain, M4.3 tuning, Docs/PPT | **133 passed (100%)** | Peak Avg Sim `0.6618`, `4.90 ms` warm latency |

---

## 6. Requirements Traceability Matrix

| Requirement Area | Implementation Files | Verification Tests / Scripts |
| :--- | :--- | :--- |
| Ingestion & Vector Store | `backend/app/ingestion/*`, `backend/app/database/*` | `test_extractors.py`, `test_chunker.py`, `test_embedder.py`, `test_database.py` |
| Grounded RAG Pipeline | `backend/app/agents/query_understanding.py`, `retrieval_agent.py`, `response_generation.py`, `orchestrator.py` | `test_query_understanding.py`, `test_retrieval_agent.py`, `test_response_generation.py`, `test_orchestrator.py` |
| Clarification, Memory, Voice & Transparency | `clarification_agent.py`, `conversation_memory.py`, `frontend/index.html` | `test_clarification_agent.py`, `test_conversation_memory.py`, `test_e2e_workflow_and_ui.py` |
| Analytics, 3-Domain E2E & Optimization | `analytics_agent.py`, `backend/app/api/analytics.py`, `scripts/*` | `test_analytics.py`, `test_e2e_multidomain.py`, `scripts/evaluate_m4_optimization.py`, `scripts/run_final_demo.py` |

---

## 7. Completed Agile Excel Workbooks & Live Deployment

- **Agile Template (Product Backlog, Sprint Backlog, Stand up Meeting, Retrospection):** [documentation/agile_artifacts/Agile_Template_Filled.xls](agile_artifacts/Agile_Template_Filled.xls)
- **Defect Tracker:** [documentation/agile_artifacts/Defect_Tracker_Filled.xlsx](agile_artifacts/Defect_Tracker_Filled.xlsx)
- **Unit Test Plan:** [documentation/agile_artifacts/Unit_Test_Plan_Filled.xlsx](agile_artifacts/Unit_Test_Plan_Filled.xlsx)
- **Live Vercel Production Deployment:** https://rag-knowledge-assistant-azure.vercel.app

