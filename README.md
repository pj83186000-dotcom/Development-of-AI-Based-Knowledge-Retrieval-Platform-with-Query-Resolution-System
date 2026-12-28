# AI-Based Knowledge Retrieval Platform with Query Resolution System (RAG Knowledge Assistant)

An offline-capable, evidence-grounded multi-agent Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **SQLite**, **Sentence-Transformers (`all-MiniLM-L6-v2`)**, and a lightweight single-page dashboard featuring **Web Speech API voice interaction**, an expandable **Response Transparency Panel**, and **Query Analytics & Knowledge Gap Detection**.

---

## Key Capabilities (Milestones 1–4)

- **Multi-Format Knowledge Ingestion (M1):** Extracts, cleans, chunks (`chunk_size=400`, `chunk_overlap=60`), and indexes `.pdf`, `.docx`, `.txt`, and `.csv` documents into 384-D normalized `float32` SQLite embeddings with SHA-256 deduplication.
- **Query Understanding & Routing (M2.1):** Classifies queries (`factual`, `procedural`, `comparative`, `ambiguous`), expands domain abbreviations (`k8s`, `mtls`, `po`, `sox`, `rfp`), and detects domains (`cloud_devops`, `healthcare`, `finance_compliance`).
- **Semantic Retrieval & Deduplication (M2.2):** Cosine-similarity top-K ranking with threshold filtering, full chunk/page/section metadata provenance, and token-Jaccard near-duplicate suppression.
- **Evidence-Grounded Synthesis & Hallucination Guards (M2.3):** Generates answers strictly from retrieved chunks with inline `[Doc: ..., Chunk: ...]` citations, heuristic application-level confidence indicators, partial-evidence alerts, and safe abstention on unsupported queries.
- **Clarification & Conversation Memory (M3.1–M3.2):** Detects ambiguous/underspecified queries with targeted disambiguation options and resolves multi-turn follow-ups while preventing cross-domain bleed.
- **Voice Interaction & Transparency Panel (M3.3–M3.4):** Web Speech API Speech-to-Text (`normalizeVoiceTranscript`, multi-accent `en-US`/`en-GB`/`en-IN`, browser fallback notice) + Text-to-Speech (`Read Aloud`, `Pause`, `Resume`, `Stop`) + clickable citation cards with scores.
- **Query Analytics & Knowledge Gap Detection (M4.1):** Tracks resolution paths, latencies, recurring themes, daily confidence trends, and repeated unanswered/low-confidence queries in isolated SQLite storage (`query_analytics`).

---

## Quick Start (Local / VS Code)

```powershell
# 1. Create / use virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run all 133 automated tests
.\.venv\Scripts\pytest.exe -v

# 3. Start FastAPI server & dashboard (http://127.0.0.1:8000)
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Demo & Empirical Evaluation Scripts
```powershell
.\.venv\Scripts\python.exe scripts/run_final_demo.py
.\.venv\Scripts\python.exe scripts/evaluate_m4_optimization.py
.\.venv\Scripts\python.exe scripts/generate_presentation.py
```

---

## Documentation & Deliverables

- **Agile Documentation (Markdown):** [documentation/agile_documentation.md](documentation/agile_documentation.md)
- **Filled Agile Workbooks:**
  - [documentation/agile_artifacts/Agile_Template_Filled.xls](documentation/agile_artifacts/Agile_Template_Filled.xls) (Product Backlog, Sprint Backlog, Stand up Meeting, Retrospection)
  - [documentation/agile_artifacts/Defect_Tracker_Filled.xlsx](documentation/agile_artifacts/Defect_Tracker_Filled.xlsx)
  - [documentation/agile_artifacts/Unit_Test_Plan_Filled.xlsx](documentation/agile_artifacts/Unit_Test_Plan_Filled.xlsx)
- **Technical Documentation:** [documentation/technical_documentation.md](documentation/technical_documentation.md)
- **Final Project Report:** [documentation/final_project_report.md](documentation/final_project_report.md)
- **Executive Presentation (PPTX):** [documentation/RAG_Knowledge_Assistant_Presentation.pptx](documentation/RAG_Knowledge_Assistant_Presentation.pptx)
- **Optimization Benchmark Data:** [evaluation/m4_optimization_report.json](evaluation/m4_optimization_report.json)

---

## Deployment

- **Live Vercel Production URL:** https://rag-knowledge-assistant-azure.vercel.app
- Includes [Dockerfile.vercel](Dockerfile.vercel) configured for containerized deployment (Vercel Functions Container Runtime / Docker hosts) with CPU PyTorch, pre-cached `all-MiniLM-L6-v2` weights, and automatic serverless `/tmp` SQLite fallback.

---

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE) (`Copyright (c) 2025 Vidzai Digital`).
