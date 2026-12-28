"""Populate the three uploaded Internship Agile Excel templates with real M1-M4 project data.

Reads blank templates from the extracted internship artifact directory (or passes custom
source directory) and writes filled workbooks into documentation/agile_artifacts/:
  1. Agile_Template_Filled.xls (Product Backlog, Sprint Backlog, Stand up Meeting, Retrospection)
  2. Defect_Tracker_Filled.xlsx (Defects + Sheet2 lookup preserved)
  3. Unit_Test_Plan_Filled.xlsx (UT test plan aligned to 133 verified pytest cases)
"""

from datetime import datetime
from pathlib import Path
import shutil
import sys

import openpyxl
from openpyxl.styles import Alignment, Border, Font, Side
import xlrd
from xlutils.copy import copy as xl_copy
import xlwt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = Path(
    r"C:\Users\PRIYANKA\.gemini\antigravity\brain\5b6bd27c-0cd4-47d4-8345-ebec8643793c\scratch\internship_artifacts\Internship_artifacts"
)
OUT_DIR = PROJECT_ROOT / "documentation" / "agile_artifacts"


def _set_xls_cell(sheet, row_idx: int, col_idx: int, value, style=None) -> None:
    if style is not None:
        sheet.write(row_idx, col_idx, value, style)
    else:
        sheet.write(row_idx, col_idx, value)


def fill_agile_workbook(src_path: Path, dst_path: Path) -> None:
    rb = xlrd.open_workbook(str(src_path), formatting_info=True)
    wb = xl_copy(rb)

    # Consistent readable styles for xlwt
    cell_style = xlwt.easyxf(
        "font: name Calibri, height 200; align: wrap on, vert center; "
        "borders: left thin, right thin, top thin, bottom thin;"
    )
    center_style = xlwt.easyxf(
        "font: name Calibri, height 200; align: horiz center, vert center, wrap on; "
        "borders: left thin, right thin, top thin, bottom thin;"
    )
    num_style = xlwt.easyxf(
        "font: name Calibri, height 200; align: horiz center, vert center; "
        "borders: left thin, right thin, top thin, bottom thin;",
        num_format_str="0.##",
    )
    banner_style = xlwt.easyxf(
        "font: name Calibri, bold on, height 220; pattern: pattern solid, fore_colour light_green; "
        "align: horiz left, vert center; borders: left thin, right thin, top thin, bottom thin;"
    )
    sum_style = xlwt.easyxf(
        "font: name Calibri, bold on, height 200; pattern: pattern solid, fore_colour lime; "
        "align: horiz center, vert center; borders: left thin, right thin, top thin, bottom thin;",
        num_format_str="0.##",
    )

    # ---------------- 1. Product Backlog ----------------
    pb = wb.get_sheet(0)
    pb_widths = [15, 14, 10, 56, 14, 15, 14, 14]
    for ci, w in enumerate(pb_widths):
        pb.col(ci).width = w * 256

    product_stories = [
        ("Sprint 1", "Sprint 1", "US-01", "As a user, I can upload PDF, DOCX, TXT, and CSV files (<=10 MB) with format validation and SHA-256 deduplication.", "Must Have", "None", "Priyanka", "Completed"),
        ("Sprint 1", "Sprint 1", "US-02", "As the system, I extract, clean, and chunk uploaded documents using sliding-window chunking with page/section metadata.", "Must Have", "US-01", "Priyanka", "Completed"),
        ("Sprint 1", "Sprint 1", "US-03", "As the system, I generate 384-D all-MiniLM-L6-v2 embeddings and persist documents, chunks, and vectors in SQLite.", "Must Have", "US-02", "Priyanka", "Completed"),
        ("Sprint 1", "Sprint 1", "US-04", "As a user, I can query indexed chunks using cosine similarity ranking with configurable Top-K and threshold filtering.", "Should Have", "US-03", "Priyanka", "Completed"),
        ("Sprint 2", "Sprint 2", "US-05", "As the system, M2.1 Query Understanding Agent classifies factual, procedural, comparative, and ambiguous queries with domain/entity tagging.", "Must Have", "US-04", "Priyanka", "Completed"),
        ("Sprint 2", "Sprint 2", "US-06", "As the system, M2.2 Retrieval Agent retrieves ranked passages preserving source metadata and safely handles empty/weak KB states.", "Must Have", "US-04, US-05", "Priyanka", "Completed"),
        ("Sprint 2", "Sprint 2", "US-07", "As the system, M2.3 Response Generation Agent synthesizes strictly grounded answers with inline [Doc, Chunk] citations, confidence tiers, and abstention.", "Must Have", "US-06", "Priyanka", "Completed"),
        ("Sprint 2", "Sprint 2", "US-08", "As a user, I interact through an in-process M2.4 Orchestrator and a clean RAG Knowledge Assistant web UI without Swagger/prototype clutter.", "Must Have", "US-07", "Priyanka", "Completed"),
        ("Sprint 3", "Sprint 3", "US-09", "As a user, M3.1 Clarification Agent detects vague/incomplete/multi-part queries, asks targeted options, and merges my clarification reply.", "Must Have", "US-08", "Priyanka", "Completed"),
        ("Sprint 3", "Sprint 3", "US-10", "As a user, M3.2 Conversation Memory Agent resolves multi-turn follow-ups and prevents topic bleed across domain switches.", "Must Have", "US-08, US-09", "Priyanka", "Completed"),
        ("Sprint 3", "Sprint 3", "US-11", "As a user, I can dictate questions and listen to answers aloud using integrated Web Speech API STT and TTS controls.", "Should Have", "US-08", "Priyanka", "Completed"),
        ("Sprint 3", "Sprint 3", "US-12", "As a user, I can expand the Response Transparency Panel to inspect clickable citations, chunk IDs, relevance scores, and raw passages.", "Must Have", "US-07, US-08", "Priyanka", "Completed"),
        ("Sprint 4", "Sprint 4", "US-13", "As a knowledge manager, M4.1 Query Analytics & Gap Detection logs usage, confidence trends, and recurring unanswered themes separately from KB tables.", "Must Have", "US-10, US-12", "Priyanka", "Completed"),
        ("Sprint 4", "Sprint 4", "US-14", "As QA, I validate end-to-end workflows across 3 distinct domains (cloud_devops, healthcare, finance_compliance) via 133 automated tests.", "Must Have", "US-13", "Priyanka", "Completed"),
        ("Sprint 4", "Sprint 4", "US-15", "As an engineer, I benchmark chunking/threshold sweeps and optimize abbreviation expansion, deduplication, unit scoring, and voice normalization.", "Should Have", "US-14", "Priyanka", "Completed"),
        ("Sprint 4", "Sprint 4", "US-16", "As a stakeholder, I receive Technical Docs, Agile Docs, Final Report, Demo Script, PPTX, MIT License, and live Vercel cloud deployment.", "Must Have", "US-15", "Priyanka", "Completed"),
    ]
    for idx, row_vals in enumerate(product_stories, start=1):
        for ci, val in enumerate(row_vals):
            st = center_style if ci in (0, 1, 2, 4, 5, 6, 7) else cell_style
            _set_xls_cell(pb, idx, ci, val, st)
        pb.row(idx).height_mismatch = True
        pb.row(idx).height = 540

    # ---------------- 2. Sprint Backlog ----------------
    sb = wb.get_sheet(1)
    sb_widths = [10, 10, 44, 15, 16, 12, 16, 12, 16] + [7] * 14
    for ci, w in enumerate(sb_widths):
        sb.col(ci).width = w * 256

    # Re-apply exact Row 3 SUM formulas for I3..W3 (columns 8..22)
    col_letters = ["I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W"]
    for offset, col_let in enumerate(col_letters):
        sb.write(2, 8 + offset, xlwt.Formula(f"SUM({col_let}5:{col_let}802)"), sum_style)

    # Tasks (effort 0.5-12 hrs per template rule, remaining effort burndown per sprint day 1..14)
    sprint_rows = [
        ("BANNER", "SPRINT  1  BACKLOG  —  Milestone 1: Document Ingestion & Vector Indexing (13-Nov-26 to 26-Nov-26)"),
        ("US-01", "T-1.1", "Implement format/size validators, SHA-256 hash check, and /api/documents/upload endpoint", "13-Nov-26", "15-Nov-26", "Priyanka", "Development", "Completed", 8, [6, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-02", "T-1.2", "Build extractors (PDF, DOCX, TXT, CSV), cleaner, and sliding-window chunker", "16-Nov-26", "19-Nov-26", "Priyanka", "Development", "Completed", 10, [10, 10, 10, 8, 5, 2, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-03", "T-1.3", "Build 384-D SentenceTransformer singleton embedder and SQLite schema/repository", "20-Nov-26", "23-Nov-26", "Priyanka", "Development", "Completed", 10, [10, 10, 10, 10, 10, 10, 10, 7, 4, 1, 0, 0, 0, 0]),
        ("US-04", "T-1.4", "Implement cosine vector search and unit tests for ingestion & database CRUD", "24-Nov-26", "26-Nov-26", "Priyanka", "Testing", "Completed", 8, [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 5, 2, 0]),

        ("BANNER", "SPRINT  2  BACKLOG  —  Milestone 2: Multi-Agent Grounded RAG & Clean UI (27-Nov-26 to 02-Dec-26)"),
        ("US-05", "T-2.1", "Develop M2.1 Query Understanding Agent with intent/domain/entity classification", "27-Nov-26", "28-Nov-26", "Priyanka", "Development", "Completed", 8, [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-06", "T-2.2", "Develop M2.2 Retrieval Agent with Top-K, threshold & source metadata preservation", "28-Nov-26", "29-Nov-26", "Priyanka", "Development", "Completed", 8, [8, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-07", "T-2.3", "Implement M2.3 Response Generation Agent, grounding verification & abstention", "29-Nov-26", "01-Dec-26", "Priyanka", "Development", "Completed", 12, [12, 12, 8, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-08", "T-2.4", "Build M2.4 Orchestrator, clean dashboard UI (remove Swagger/prototype) & M2 pytest suite", "01-Dec-26", "02-Dec-26", "Priyanka", "Testing", "Completed", 10, [10, 10, 10, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0]),

        ("BANNER", "SPRINT  3  BACKLOG  —  Milestone 3: Clarification, Memory, Voice & Transparency (03-Dec-26 to 12-Dec-26)"),
        ("US-09", "T-3.1", "Implement M3.1 Clarification Agent & multi-part disambiguation gate", "03-Dec-26", "05-Dec-26", "Priyanka", "Development", "Completed", 10, [7, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-10", "T-3.2", "Implement M3.2 Conversation Memory Agent with SQLite session store & context switching", "05-Dec-26", "08-Dec-26", "Priyanka", "Development", "Completed", 10, [10, 10, 7, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-11", "T-3.3", "Integrate Web Speech API STT & TTS playback controls and error messages", "08-Dec-26", "10-Dec-26", "Priyanka", "UI/UX", "Completed", 8, [8, 8, 8, 8, 8, 5, 2, 0, 0, 0, 0, 0, 0, 0]),
        ("US-12", "T-3.4", "Build expandable Response Transparency Panel + M3 pytest & UI regression verification", "10-Dec-26", "12-Dec-26", "Priyanka", "Testing", "Completed", 8, [8, 8, 8, 8, 8, 8, 8, 5, 2, 0, 0, 0, 0, 0]),

        ("BANNER", "SPRINT  4  BACKLOG  —  Milestone 4: Analytics, Optimization, Docs & Deployment (13-Dec-26 to 28-Dec-26)"),
        ("US-13", "T-4.1", "Implement M4.1 QueryAnalyticsAgent, query_analytics schema, API routes & dashboard panel", "13-Dec-26", "16-Dec-26", "Priyanka", "Development", "Completed", 12, [9, 6, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-14", "T-4.2", "Create finance_compliance corpus & run 3-domain E2E + analytics pytest suites (133 tests)", "16-Dec-26", "18-Dec-26", "Priyanka", "Testing", "Completed", 10, [10, 10, 10, 7, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-15", "T-4.3", "Execute chunking/threshold sweep & apply retrieval, tokenizer, prompt & voice optimizations", "18-Dec-26", "19-Dec-26", "Priyanka", "Optimization", "Completed", 10, [10, 10, 10, 10, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("US-16", "T-4.4", "Deliver Technical Docs, Final Report, Demo Script, PPTX, MIT License, Agile Docs & Vercel Deploy", "19-Dec-26", "28-Dec-26", "Priyanka", "Documentation", "Completed", 12, [12, 12, 12, 12, 12, 12, 10, 8, 6, 4, 3, 2, 1, 0]),
    ]

    for idx, item in enumerate(sprint_rows):
        row_num = 3 + idx  # starts on Excel row 4 (index 3), matching template's SPRINT 1 BACKLOG row
        if item[0] == "BANNER":
            # Row 4 (index 3) already has A4:W4 merged in the template; subsequent banners need merge
            if row_num != 3:
                sb.merge(row_num, row_num, 0, 22)
            _set_xls_cell(sb, row_num, 0, item[1], banner_style)
            sb.row(row_num).height_mismatch = True
            sb.row(row_num).height = 380
        else:
            us_id, task_id, desc, s_date, e_date, member, activity, status, est, daily_rem = item
            vals = [us_id, task_id, desc, s_date, e_date, member, activity, status, est] + daily_rem
            for ci, v in enumerate(vals):
                if ci >= 8:
                    st = num_style
                elif ci in (0, 1, 3, 4, 5, 6, 7):
                    st = center_style
                else:
                    st = cell_style
                _set_xls_cell(sb, row_num, ci, v, st)
            sb.row(row_num).height_mismatch = True
            sb.row(row_num).height = 460

    # ---------------- 3. Stand up Meeting ----------------
    sm = wb.get_sheet(2)
    sm_widths = [12, 12, 52, 58]
    for ci, w in enumerate(sm_widths):
        sm.col(ci).width = w * 256

    standup_logs = [
        ("Sprint 1", "Day 4", "HuggingFace downloads timed out or failed in offline unit test runs.", "Added HF_HUB_OFFLINE=1 defaults and local_files_only=True fallback in SentenceTransformer loader."),
        ("Sprint 2", "Day 5", "Dashboard showed legacy Milestone 1 prototype card and Swagger /docs navigation.", "Removed Swagger /docs route and refactored frontend/index.html to clean upload & Q&A layout."),
        ("Sprint 2", "Day 9", "Browser served cached HTML after dashboard updates.", "Added Cache-Control: no-store headers on GET / endpoint and verified via HTTP E2E test."),
        ("Sprint 3", "Day 6", "Multi-turn follow-ups risked carrying prior domain context after user domain switch.", "Scoped session memory resolution by inferred/explicit domain and validated cross-domain isolation."),
        ("Sprint 4", "Day 3", "Sentence trailing periods and snake_case CSV headers reduced lexical overlap on budget variance rows.", "Updated _tokenize_terms() to strip trailing dots and split underscore tokens + reweighted unit score."),
        ("Sprint 4", "Day 5", "Paraphrased unanswered out-of-scope queries fragmented into separate single-count gap rows.", "Added filler-term filtering and >=2 shared-term clustering inside QueryAnalyticsAgent."),
        ("Sprint 4", "Day 10", "Vercel Git linking required GitHub login connection and serverless FS is read-only under /app/data.", "Added /tmp/knowledge_base.db fallback in connection.py and deployed container via Dockerfile.vercel."),
    ]
    for idx, row_vals in enumerate(standup_logs, start=1):
        for ci, val in enumerate(row_vals):
            st = center_style if ci in (0, 1) else cell_style
            _set_xls_cell(sm, idx, ci, val, st)
        sm.row(idx).height_mismatch = True
        sm.row(idx).height = 540

    # ---------------- 4. Retrospection ----------------
    rt = wb.get_sheet(3)
    rt_widths = [8, 12, 16, 16, 16, 36, 34, 36, 38]
    for ci, w in enumerate(rt_widths):
        rt.col(ci).width = w * 256

    retros = [
        (1, "Sprint 1", "13-Nov-26", "26-Nov-26", "Priyanka", "Reuse singleton embedding model across modules from Sprint start.", "Duplicate ingestion/embedding scripts in multiple folders.", "Strict SQLite foreign-key constraints and 1536-byte BLOB checks.", "Added get_embedding_model() singleton & database/chunker/cleaner pytest coverage."),
        (2, "Sprint 2", "27-Nov-26", "02-Dec-26", "Priyanka", "Enforce citation-to-chunk verification in every RGA response test.", "Expose Swagger/debug UI elements on the end-user dashboard.", "Modular in-process agent handoffs avoiding internal HTTP calls.", "Delivered M2.1-M2.4 pipeline and verified abstention & partial-evidence tests."),
        (3, "Sprint 3", "03-Dec-26", "12-Dec-26", "Priyanka", "Test cross-domain switching inside single conversation sessions early.", "Pass unbounded conversation history into downstream prompts.", "Separate session memory storage cleanly from permanent KB tables.", "Capped memory summary context to 600 chars & delivered Voice + Transparency Panel."),
        (4, "Sprint 4", "13-Dec-26", "28-Dec-26", "Priyanka", "Run automated empirical sweeps before finalizing default chunk/threshold values.", "Guess similarity thresholds without benchmarking OOD abstention.", "Keep full 133-test regression gate green after every optimization edit.", "Completed M4.1-M4.4, 133 passing tests, Agile/Technical docs, PPTX & live Vercel deploy."),
    ]
    for idx, row_vals in enumerate(retros, start=1):
        for ci, val in enumerate(row_vals):
            st = center_style if ci in (0, 1, 2, 3, 4) else cell_style
            _set_xls_cell(rt, idx, ci, val, st)
        rt.row(idx).height_mismatch = True
        rt.row(idx).height = 680

    wb.save(str(dst_path))


def _style_xlsx_cell(cell, center: bool = False) -> None:
    thin = Side(style="thin", color="D1D5DB")
    cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
    cell.font = Font(name="Calibri", size=10)
    cell.alignment = Alignment(
        horizontal="center" if center else "left",
        vertical="center",
        wrap_text=True,
    )


def fill_defect_tracker(src_path: Path, dst_path: Path) -> None:
    wb = openpyxl.load_workbook(str(src_path))
    ws = wb["Defects"]
    widths = [8, 14, 15, 42, 16, 14, 16, 44, 16, 16, 30]
    for ci, w in enumerate(widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(ci)
        ws.column_dimensions[col_letter].width = w

    defects = [
        (1, "Priyanka", "27-Nov-2026", "Extractive synthesis included section headings and incomplete sliding-window sentence fragments.", "Sprint 2", "Priyanka", "Logical", "Added _is_clean_evidence_unit() filtering and unit-level deduplication in response_generation.py.", "27-Nov-2026", "Closed", "Verified by test_answer_quality_filters_fragments_orders_steps_and_balances_comparisons"),
        (2, "Priyanka", "27-Nov-2026", "Swagger /docs endpoint and Milestone 1 prototype card remained visible in user dashboard.", "Sprint 2", "Priyanka", "User Interface", "Disabled FastAPI docs_url/redoc_url and removed legacy prototype/semantic-search UI cards.", "27-Nov-2026", "Closed", "Verified by test_dashboard_html_meets_m3_voice_and_transparency_ui_requirements"),
        (3, "Priyanka", "27-Nov-2026", "Browser cached stale dashboard HTML after frontend updates were deployed locally.", "Sprint 2", "Priyanka", "Standards", "Added Cache-Control: no-store, no-cache headers on GET / HTML response in main.py.", "27-Nov-2026", "Closed", "Verified HTTP Cache-Control header check"),
        (4, "Priyanka", "14-Dec-2026", "Stray pasted URL string on line 90 of backend/app/main.py caused syntax risk.", "Sprint 4", "Priyanka", "Maintainability", "Restored clean return JSONResponse(root()) fallback in main.py.", "14-Dec-2026", "Closed", "Verified via full pytest import and root tests"),
        (5, "Priyanka", "14-Dec-2026", "Lower similarity threshold (0.25) allowed false matches on out-of-scope queries in 3-domain sweep.", "Sprint 4", "Priyanka", "Logical", "Benchmarked 9 parameter combinations; tuned optimal default threshold to 0.35 with chunk_size=400.", "14-Dec-2026", "Closed", "100% OOD abstention accuracy in m4_optimization_report.json"),
        (6, "Priyanka", "14-Dec-2026", "_tokenize_terms() preserved trailing dots ('escalated.') and unsplit snake_case CSV column keys ('cost_center').", "Sprint 4", "Priyanka", "Logical", "Updated _tokenize_terms() to strip trailing dots, split underscores, and raise token overlap weight to 0.68.", "14-Dec-2026", "Closed", "Fixed CC-412 Marketing row retrieval in test_e2e_multidomain.py"),
        (7, "Priyanka", "14-Dec-2026", "Paraphrased unanswered queries ('cryptocurrency treasury custody') did not cluster into one recurring gap.", "Sprint 4", "Priyanka", "Logical", "Added _THEME_FILLERS removal, plural normalization & >=2 shared-term clustering in analytics_agent.py.", "14-Dec-2026", "Closed", "Verified by test_analytics.py and run_final_demo.py"),
        (8, "Priyanka", "28-Dec-2026", "Default data/knowledge_base.db path and forced HF_HUB_OFFLINE prevented cloud container startup.", "Sprint 4", "Priyanka", "Standards", "Added /tmp serverless SQLite fallback in connection.py and pre-cached model in Dockerfile.vercel.", "28-Dec-2026", "Closed", "Live Vercel health & DB endpoints verified HTTP 200"),
    ]

    for r_idx, row_vals in enumerate(defects, start=2):
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            _style_xlsx_cell(cell, center=c_idx in (1, 2, 3, 5, 6, 7, 9, 10))
        ws.row_dimensions[r_idx].height = 42

    wb.save(str(dst_path))


def fill_unit_test_plan(src_path: Path, dst_path: Path) -> None:
    wb = openpyxl.load_workbook(str(src_path))
    ws = wb["UT"]
    widths = [9, 36, 44, 40, 38, 38]
    for ci, w in enumerate(widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(ci)
        ws.column_dimensions[col_letter].width = w

    test_cases = [
        (1, "test_api_upload_valid_document", "POST /api/documents/upload with valid .txt/.pdf/.docx/.csv file.", "Valid format, size <= 10 MB, chunking and embedding generation.", "HTTP 201 with document_id, chunk_count >= 1, and processed status.", "PASSED (verified in backend/tests/test_api.py)"),
        (2, "test_api_upload_unsupported_format_rejected", "POST /api/documents/upload with disallowed .exe/.zip file.", "Extension validator blocks unsupported binary formats.", "HTTP 400 validation error without DB write.", "PASSED (verified in backend/tests/test_api.py)"),
        (3, "test_embedding_dimensions_and_blob", "Call generate_embeddings() on Chunk objects using all-MiniLM-L6-v2.", "Output vector length == 384 and serialized BLOB == 1536 bytes.", "384-D normalized float32 numpy vector & 1536B BLOB.", "PASSED (verified in backend/tests/test_embedder.py)"),
        (4, "test_foreign_key_and_cascading_deletion", "Delete parent document row in SQLite and query chunks/embeddings.", "PRAGMA foreign_keys = ON cascades delete cleanly.", "Zero orphaned chunks or embedding rows remain.", "PASSED (verified in backend/tests/test_database.py)"),
        (5, "test_dual_domain_query_classification", "Run QueryUnderstandingAgent across factual, procedural, comparative & ambiguous sets.", "Correct QueryType, RoutingTarget, entities & domain detection.", ">= 90% classification accuracy and valid schema fields.", "PASSED (verified in test_query_understanding.py)"),
        (6, "test_abbreviation_expansion_routing", "Query using domain acronyms (k8s, mTLS, PO, SOX, RFP).", "Expand abbreviations cleanly while preserving LRU cache on plain queries.", "Correct domain detection and boosted retrieval scores.", "PASSED (verified in test_e2e_multidomain.py & M4.3 benchmark)"),
        (7, "test_retrieval_topk_threshold_and_metadata", "Run RetrievalAgent with custom top_k and similarity_threshold.", "Descending cosine score order; preserves chunk_id, doc_id, page/section.", "Strictly ordered passages >= threshold with complete metadata.", "PASSED (verified in backend/tests/test_retrieval_agent.py)"),
        (8, "test_groundedness_and_citation_integrity", "Run ResponseGenerationAgent on supported & multi-chunk contexts.", "Every inline [Doc, Chunk] citation maps to a real retrieved chunk.", "Grounded status with exact chunk metadata & no fabricated IDs.", "PASSED (verified in backend/tests/test_response_generation.py)"),
        (9, "test_unsupported_and_weak_retrieval_abstention", "Submit out-of-scope query ('Mars colony launch date' / 'cryptocurrency custody').", "Top similarity below threshold triggers safe abstention.", "generation_status=unavailable, insufficient_evidence, empty citations.", "PASSED (verified in test_response_generation.py & test_e2e_multidomain.py)"),
        (10, "test_partial_evidence_compound_question", "Submit compound query with 1 supported and 1 unsupported clause.", "Agent answers supported portion and names missing part explicitly.", "Answer cites supported chunk + non-empty missing_information_note.", "PASSED (verified in test_e2e_workflow_and_ui.py)"),
        (11, "test_clarification_round_trip", "POST /api/query/resolve with ambiguous 'policy', then reply with specifics.", "Clarification Gate pauses first turn, merges reply on second turn.", "Turn 1 sets clarification_required=True; Turn 2 answers groundedly.", "PASSED (verified in test_clarification_agent.py & test_e2e_multidomain.py)"),
        (12, "test_conversation_memory_and_domain_switch", "Ask Kubernetes question, follow-up pronoun ('it'), then switch to healthcare/finance.", "Follow-up resolves via memory; later domain switch avoids context bleed.", "memory_context_used=True on follow-up; 100% target domain citations after switch.", "PASSED (verified in test_conversation_memory.py & test_e2e_multidomain.py)"),
        (13, "test_analytics_tracking_and_gap_clustering", "Resolve answered, clarified & repeated unanswered queries; call /api/analytics/summary.", "Paraphrased unanswered queries merge into recurring HIGH-severity gap.", "Exact event counts, latency stats & recurring gap detected; KB untouched on clear.", "PASSED (verified in backend/tests/test_analytics.py)"),
        (14, "test_analytics_filters_and_date_range", "Call GET /api/analytics/summary with domain, query_type, confidence_level & date filters.", "SQL filtering isolates matching analytics subsets accurately.", "Filtered totals and groupings match expected records.", "PASSED (verified in backend/tests/test_analytics.py)"),
        (15, "test_three_domain_e2e_workflow", "Ingest all 12 docs (cloud_devops, healthcare, finance_compliance) & query across all 3.", "Factual, procedural, comparative, clarification, memory & gap flow.", "All assertions pass across all 3 domains in single HTTP session.", "PASSED (verified in backend/tests/test_e2e_multidomain.py)"),
        (16, "test_dashboard_ui_voice_transparency_analytics", "GET / with Accept: text/html and inspect rendered HTML/JS.", "Clean UI (no Swagger/Prototype), STT/TTS + normalization, Transparency & Analytics panels.", "HTTP 200 with all M3/M4 UI controls & zero forbidden clutter.", "PASSED (verified in test_e2e_workflow_and_ui.py & test_e2e_multidomain.py)"),
        (17, "full_regression_suite_execution", "Run entire pytest suite: .\\.venv\\Scripts\\pytest.exe -v", "All 133 tests across M1-M4 execute offline with zero skips/failures.", "133 passed, 0 failed, 0 skipped.", "PASSED (133 passed in 47.48s)"),
    ]

    for r_idx, row_vals in enumerate(test_cases, start=2):
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            _style_xlsx_cell(cell, center=(c_idx == 1))
        ws.row_dimensions[r_idx].height = 42

    wb.save(str(dst_path))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agile_dst = OUT_DIR / "Agile_Template_Filled.xls"
    defect_dst = OUT_DIR / "Defect_Tracker_Filled.xlsx"
    ut_dst = OUT_DIR / "Unit_Test_Plan_Filled.xlsx"

    fill_agile_workbook(TEMPLATE_DIR / "Agile_Template_v0.1.xls", agile_dst)
    fill_defect_tracker(TEMPLATE_DIR / "Defect_Tracker Template_v0.1.xlsx", defect_dst)
    fill_unit_test_plan(TEMPLATE_DIR / "Unit_Test_Plan_v0.1.xlsx", ut_dst)

    print("Generated filled Agile artifacts:")
    for p in (agile_dst, defect_dst, ut_dst):
        print(f" - {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
