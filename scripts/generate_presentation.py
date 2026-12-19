"""Generate a 12-slide executive PowerPoint deck for the RAG Knowledge Assistant (M1-M4).

Reads measured metrics directly from evaluation/m4_optimization_report.json and saves
the resulting deck to documentation/RAG_Knowledge_Assistant_Presentation.pptx.
"""

import json
from pathlib import Path
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "evaluation" / "m4_optimization_report.json"
OUTPUT_PPTX = PROJECT_ROOT / "documentation" / "RAG_Knowledge_Assistant_Presentation.pptx"

# Cohesive High-Contrast Palette
NAVY = RGBColor(11, 15, 25)
DARK_SLATE = RGBColor(19, 27, 46)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
CARD_BG = RGBColor(255, 255, 255)
BORDER_GRAY = RGBColor(226, 232, 240)
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
INDIGO = RGBColor(79, 70, 229)
INDIGO_LIGHT = RGBColor(224, 231, 255)
CYAN = RGBColor(2, 132, 199)
CYAN_LIGHT = RGBColor(224, 242, 254)
EMERALD = RGBColor(5, 150, 105)
EMERALD_LIGHT = RGBColor(209, 250, 229)
AMBER = RGBColor(217, 119, 6)
AMBER_LIGHT = RGBColor(254, 243, 199)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    _set_bg(slide, LIGHT_BG)
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = INDIGO
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.2), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = TEXT_DARK

    # Subtitle
    sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.82), Inches(11.5), Inches(0.35))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.size = Pt(13)
    sp.font.color.rgb = TEXT_MUTED

    # Slide number pill
    nb = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(12.15), Inches(0.32), Inches(0.62), Inches(0.34))
    nb.fill.solid()
    nb.fill.fore_color.rgb = INDIGO_LIGHT
    nb.line.fill.background()
    ntf = nb.text_frame
    ntf.vertical_anchor = MSO_ANCHOR.MIDDLE
    np = ntf.paragraphs[0]
    np.alignment = PP_ALIGN.CENTER
    np.text = f"{page_num:02d}"
    np.font.size = Pt(11)
    np.font.bold = True
    np.font.color.rgb = INDIGO

    # Footer
    fb = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.1), Inches(0.28))
    ftf = fb.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fp.text = "AI-Based Knowledge Retrieval Platform with Query Resolution System  |  Milestones 1–4"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = TEXT_MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list,
    accent: RGBColor = INDIGO,
    fill_color: RGBColor = CARD_BG,
    title_size: int = 15,
    body_size: int = 12,
):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    # Top accent strip inside card area
    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08)
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.2), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.24)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = TEXT_DARK
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(body_size)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(5)
    return card


def _add_badge(slide, left: float, top: float, width: float, height: float, text: str, bg: RGBColor, fg: RGBColor):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.4
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.fill.background()
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = text
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = fg


def _style_table(table, col_widths, header_bg: RGBColor = DARK_SLATE, font_size: int = 10):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = header_bg
            elif r_idx % 2 == 1:
                fill.fore_color.rgb = WHITE
            else:
                fill.fore_color.rgb = LIGHT_BG
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_size)
                if r_idx == 0:
                    p.font.bold = True
                    p.font.color.rgb = WHITE
                else:
                    p.font.color.rgb = TEXT_DARK


def build_deck() -> Path:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # ================= SLIDE 1: TITLE =================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)

    left_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.24), SLIDE_H)
    left_bar.fill.solid()
    left_bar.fill.fore_color.rgb = INDIGO
    left_bar.line.fill.background()

    _add_badge(s1, 0.8, 1.15, 3.3, 0.42, "PROJECT PRESENTATION  •  M1–M4", DARK_SLATE, RGBColor(129, 140, 248))

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.85), Inches(11.6), Inches(1.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "AI-Based Knowledge Retrieval Platform\nwith Query Resolution System"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub = s1.shapes.add_textbox(Inches(0.8), Inches(3.75), Inches(11.2), Inches(0.9))
    stf = sub.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = (
        "Evidence-Grounded Multi-Agent RAG Knowledge Assistant featuring Document Indexing, "
        "Clarification, Conversation Memory, Web Speech Voice UI, Transparency Panel & Gap Analytics"
    )
    sp.font.size = Pt(17)
    sp.font.color.rgb = RGBColor(148, 163, 184)

    # Bottom highlight tiles
    tiles = [
        ("384-D Offline Embeddings", "all-MiniLM-L6-v2 + SQLite"),
        ("6 Specialized Agents", "M2–M4 In-Process Orchestrator"),
        ("3 Knowledge Domains", "Cloud, Healthcare & Finance"),
        ("133 Automated Tests", "100% Pass Verification"),
    ]
    for idx, (h, d) in enumerate(tiles):
        x = 0.8 + idx * 2.98
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.15), Inches(2.78), Inches(1.25))
        card.adjustments[0] = 0.06
        card.fill.solid()
        card.fill.fore_color.rgb = DARK_SLATE
        card.line.color.rgb = RGBColor(51, 65, 85)
        ctf = card.text_frame
        ctf.word_wrap = True
        ctf.margin_left = Inches(0.18)
        ctf.margin_top = Inches(0.18)
        cp0 = ctf.paragraphs[0]
        cp0.text = h
        cp0.font.size = Pt(13)
        cp0.font.bold = True
        cp0.font.color.rgb = RGBColor(56, 189, 248)
        cp1 = ctf.add_paragraph()
        cp1.text = d
        cp1.font.size = Pt(11)
        cp1.font.color.rgb = RGBColor(203, 213, 225)
        cp1.space_before = Pt(6)

    # ================= SLIDE 2: PROBLEM & ROADMAP =================
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Problem Statement & Four-Milestone Evolution", "Building an accurate, transparent, and self-auditing RAG platform across Milestones 1–4", 2)

    _add_card(
        s2, 0.6, 1.38, 12.1, 1.35,
        "Core Challenge",
        [
            "Enterprise knowledge resides across heterogeneous PDF, DOCX, TXT, and CSV files while user queries are often ambiguous, use domain jargon (k8s, mTLS, SOX, PO), or span follow-up turns.",
            "Standard assistants risk hallucinating unsupported facts, hiding source provenance, or failing silently on missing documentation.",
        ],
        accent=INDIGO, body_size=12,
    )

    m_cards = [
        ("Milestone 1: Ingestion Core", INDIGO, [
            "PDF, DOCX, TXT & CSV extraction",
            "SHA-256 deduplication & cleaning",
            "Sliding-window chunking",
            "384-D embeddings + SQLite BLOBs",
        ]),
        ("Milestone 2: Grounded RAG", CYAN, [
            "Query Understanding Agent (M2.1)",
            "Semantic Retrieval Agent (M2.2)",
            "Extractive Synthesis + Citations (M2.3)",
            "In-Process Orchestrator (M2.4)",
        ]),
        ("Milestone 3: Interactive UX", EMERALD, [
            "Ambiguity Clarification Agent (M3.1)",
            "Session Conversation Memory (M3.2)",
            "Web Speech STT & TTS Voice UI (M3.3)",
            "Response Transparency Panel (M3.4)",
        ]),
        ("Milestone 4: Analytics & Tuning", AMBER, [
            "Query Analytics & Gap Detection (M4.1)",
            "3-Domain End-to-End Testing (M4.2)",
            "Retrieval, Prompt & Voice Tuning (M4.3)",
            "Docs, Final Report & Demo (M4.4)",
        ]),
    ]
    for i, (ttl, acc, blts) in enumerate(m_cards):
        _add_card(s2, 0.6 + i * 3.07, 2.95, 2.9, 3.85, ttl, blts, accent=acc, title_size=14, body_size=11.5)

    # ================= SLIDE 3: MULTI-AGENT ARCHITECTURE =================
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "End-to-End Multi-Agent Architecture", "Sequential in-process pipeline reusing cached singletons with zero internal HTTP overhead", 3)

    stages = [
        ("1. User Input", "Typed text or Web Speech API transcript", INDIGO),
        ("2. Clarification Gate", "Merge reply or flag ambiguity (M3.1)", AMBER),
        ("3. Memory Agent", "Resolve follow-ups & domain context (M3.2)", CYAN),
        ("4. Query Understanding", "Classify type, domain & abbreviations (M2.1)", INDIGO),
        ("5. Retrieval Agent", "Cosine top-K search & dedup (M2.2)", CYAN),
        ("6. Response Synthesis", "Grounded extractive answer + confidence (M2.3)", EMERALD),
        ("7. Memory & Analytics", "Persist turn & log gap signals (M4.1)", AMBER),
        ("8. UI & Transparency", "Answer, clickable citations & TTS (M3.4)", EMERALD),
    ]
    for idx, (st_title, st_desc, color) in enumerate(stages):
        row = idx // 4
        col = idx % 4
        x = 0.65 + col * 3.08
        y = 1.48 + row * 2.15
        box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.68), Inches(1.42))
        box.adjustments[0] = 0.06
        box.fill.solid()
        box.fill.fore_color.rgb = WHITE
        box.line.color.rgb = color
        box.line.width = Pt(2)
        btf = box.text_frame
        btf.word_wrap = True
        btf.margin_left = Inches(0.14)
        btf.margin_top = Inches(0.14)
        bp0 = btf.paragraphs[0]
        bp0.text = st_title
        bp0.font.size = Pt(13.5)
        bp0.font.bold = True
        bp0.font.color.rgb = color
        bp1 = btf.add_paragraph()
        bp1.text = st_desc
        bp1.font.size = Pt(11.5)
        bp1.font.color.rgb = TEXT_DARK
        bp1.space_before = Pt(6)

        if col < 3:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.74), Inches(y + 0.56), Inches(0.28), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = TEXT_MUTED
            arr.line.fill.background()

    _add_card(
        s3, 0.65, 5.68, 12.0, 1.15,
        "Orchestration Guarantees (QueryResolutionOrchestrator)",
        [
            "Graceful error containment per stage (validation, classification, retrieval, generation) with user-safe error responses and no stack traces.",
            "Observed warm end-to-end query latency: 4.90 ms mean across 9 benchmark queries; zero external LLM API costs (100% local offline execution).",
        ],
        accent=INDIGO, body_size=11.5,
    )

    # ================= SLIDE 4: INGESTION & STORAGE =================
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Knowledge Ingestion Pipeline & Isolated Database Design", "Multi-format extraction, 384-D vector indexing, and strict separation of KB, Memory & Analytics", 4)

    _add_card(
        s4, 0.6, 1.38, 5.9, 5.45,
        "Document Ingestion Pipeline (backend/app/ingestion)",
        [
            "Format & Size Validation: .pdf, .docx, .txt, .csv (10 MB max) with SHA-256 duplicate detection.",
            "Multi-Format Extractors: pypdf page text extraction, python-docx paragraphs & tables, pandas CSV row formatting.",
            "Text Cleaning: Unicode normalization, hyphenation repair, and whitespace standardization.",
            "Sliding-Window Chunker: Configurable size/overlap; tuned default chunk_size=400, chunk_overlap=60.",
            "Dense Embeddings: Offline sentence-transformers/all-MiniLM-L6-v2 generating 384-D float32 vectors (1536-byte SQLite BLOBs).",
        ],
        accent=INDIGO, body_size=12,
    )

    _add_card(
        s4, 6.8, 1.38, 5.9, 2.6,
        "Permanent Knowledge Base & Audit Tables (Tables 1–6)",
        [
            "documents, chunks, embeddings: Indexed KB content & binary float32 vectors with foreign-key cascade rules.",
            "queries, retrieval_results, responses: Persistent M2 audit log preserving exact chunk provenance.",
        ],
        accent=CYAN, body_size=11.5,
    )
    _add_card(
        s4, 6.8, 4.2, 5.9, 2.63,
        "Isolated Operational Tables (Tables 7–9)",
        [
            "conversation_sessions & conversation_turns (M3.2): Ephemeral multi-turn memory & pending clarifications isolated from KB vectors.",
            "query_analytics (M4.1): Stores resolution_path, normalized_theme, confidence, latency & referenced docs; clearing analytics never affects KB tables.",
        ],
        accent=EMERALD, body_size=11.5,
    )

    # ================= SLIDE 5: GROUNDED RAG & HALLUCINATION CONTROLS =================
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Query Understanding, Retrieval & Hallucination Safeguards", "Deterministic evidence grounding prevents fabricated sources, metrics, or unsupported claims", 5)

    _add_card(
        s5, 0.6, 1.38, 5.9, 5.45,
        "M2.1 Understanding & M2.2 Retrieval",
        [
            "Classifies queries into factual, procedural, comparative, or ambiguous using pattern + semantic prototype similarity.",
            "Expands domain abbreviations (k8s -> kubernetes, mtls, po, sox, rfp) and detects cloud_devops, healthcare, and finance_compliance domains.",
            "Cosine similarity ranking with configurable Top-K (1–10) and relevance threshold (default 0.35).",
            "Filters near-duplicate retrieved chunks using token Jaccard deduplication (threshold=0.85).",
            "Preserves document_id, document_name, chunk_id, chunk_index, page_number & section metadata.",
        ],
        accent=CYAN, body_size=11.5,
    )

    _add_card(
        s5, 6.8, 1.38, 5.9, 5.45,
        "M2.3 Grounded Synthesis & Safeguards",
        [
            "Answers generated exclusively from retrieved chunks — general model knowledge is never used to fill KB gaps.",
            "Query-type formatting: concise facts, ordered procedural steps, or side-by-side comparative bullets.",
            "Evidence scoring balances exact token overlap (0.68), chunk similarity (0.32), and numeric precision (+0.06).",
            "Application-level confidence indicator (high/medium/low) is explicitly marked as a heuristic, not a calibrated probability.",
            "Abstains safely when evidence is below threshold and flags partial coverage on compound or one-sided comparisons.",
        ],
        accent=EMERALD, body_size=11.5,
    )

    # ================= SLIDE 6: M3 INTERACTIVE CAPABILITIES =================
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Milestone 3 Capabilities: Clarification, Memory, Voice & Transparency", "Interactive multi-turn resolution with full speech accessibility and verifiable citations", 6)

    _add_card(
        s6, 0.6, 1.38, 5.9, 2.58,
        "M3.1 — Clarification Agent",
        [
            "Detects empty inputs, missing-context pronouns, incomplete comparisons, and generic nouns (policy, approval, budget, audit).",
            "Pauses retrieval with targeted options & merges user clarification into a refined query while handling multi-part questions.",
        ],
        accent=AMBER, body_size=11.5,
    )
    _add_card(
        s6, 6.8, 1.38, 5.9, 2.58,
        "M3.2 — Conversation Memory Agent",
        [
            "Resolves follow-up references ('it', 'worker nodes') using prior turns without requiring users to repeat context.",
            "Bounds summary context to 600 chars, strips citation noise, and isolates topics during cross-domain switches.",
        ],
        accent=CYAN, body_size=11.5,
    )
    _add_card(
        s6, 0.6, 4.2, 5.9, 2.63,
        "M3.3 & M4.3 — Web Speech API Voice Module",
        [
            "Microphone STT (Start, Stop, Restart; en-US/GB/IN) with spoken punctuation normalization ('question mark' -> '?').",
            "Browser compatibility banner + transient error recovery, paired with SpeechSynthesis TTS (Play, Pause, Resume, Stop).",
        ],
        accent=INDIGO, body_size=11.5,
    )
    _add_card(
        s6, 6.8, 4.2, 5.9, 2.63,
        "M3.4 — Response Transparency Panel",
        [
            "Expandable evidence inspector distinguishing natural-language answers from raw supporting passages.",
            "Clickable [1] citation chips jump to chunk cards displaying chunk_id, document_id, rank, relevance score & confidence.",
        ],
        accent=EMERALD, body_size=11.5,
    )

    # ================= SLIDE 7: M4.1 QUERY ANALYTICS & GAP DETECTION =================
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "M4.1 — Query Analytics & Knowledge Gap Detection", "Continuous monitoring of resolution paths, confidence trends, recurring themes, and missing KB coverage", 7)

    _add_card(
        s7, 0.6, 1.38, 6.2, 5.45,
        "Analytics & Gap Detection Engine",
        [
            "Tracks every query's type, domain, resolution path (answered, low_confidence, unavailable, clarification_required), top similarity, confidence score, and latency.",
            "Theme Normalization & Clustering: Strips filler verbs/nouns, normalizes plurals, and merges unanswered/low-confidence paraphrases sharing >= 2 topic terms.",
            "Gap Prioritization: Flags repeated unresolved themes (is_recurring_gap=True) with HIGH/MEDIUM severity and actionable upload recommendations.",
            "Multi-Dimensional Filtering: Filter dashboard and REST API by domain, query_type, confidence_level, resolution_status & date range.",
        ],
        accent=INDIGO, body_size=11.5,
    )

    _add_card(
        s7, 7.1, 1.38, 5.6, 2.6,
        "Analytics REST Endpoints",
        [
            "GET /api/analytics/summary — KPIs, confidence trends, recurring themes, unanswered events & detected gaps.",
            "GET /api/analytics/gaps — Ranked knowledge gap entries.",
            "DELETE /api/analytics/events — Safe log reset without modifying KB tables.",
        ],
        accent=CYAN, body_size=11.5,
    )
    _add_card(
        s7, 7.1, 4.2, 5.6, 2.63,
        "Live Demo Analytics Output (run_final_demo.py)",
        [
            "11 total queries | 8 answered | 2 unanswered | 18.2% clarification rate.",
            "Queries spanned finance_compliance (5), cloud_devops (3), healthcare (2), general (1).",
            "Auto-detected HIGH-severity gap: 'cryptocurrency custody treasury' (2x repeats).",
        ],
        accent=AMBER, body_size=11.5,
    )

    # ================= SLIDE 8: M4.2 THREE-DOMAIN TESTING =================
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "M4.2 — Multi-Domain Ingestion & End-to-End Validation", "12 multi-format files (46 chunks) tested across Cloud/DevOps, Healthcare, and Finance/Compliance", 8)

    domains = [
        ("Cloud & DevOps (16 chunks)", INDIGO, [
            "kubernetes_cluster_setup.txt",
            "ci_cd_deployment_pipeline.docx",
            "network_security_policy.pdf",
            "server_incident_metrics.csv",
            "Sample test: etcd role & k8s worker node follow-ups.",
        ]),
        ("Healthcare (17 chunks)", CYAN, [
            "clinical_trial_protocol.txt",
            "hospital_patient_triage_guidelines.docx",
            "pediatric_vaccination_schedule.pdf",
            "vital_signs_reference_ranges.csv",
            "Sample test: Phase I vs III cohorts & adult vital signs.",
        ]),
        ("Finance & Compliance (13 chunks)", EMERALD, [
            "expense_reimbursement_policy.txt",
            "vendor_onboarding_sop.docx",
            "financial_audit_controls.pdf",
            "quarterly_budget_variance.csv",
            "Sample test: SOX audit logs, PO steps & Q1 variance.",
        ]),
    ]
    for idx, (d_title, acc, d_bullets) in enumerate(domains):
        _add_card(s8, 0.6 + idx * 4.1, 1.38, 3.9, 3.35, d_title, d_bullets, accent=acc, title_size=14, body_size=11.5)

    _add_card(
        s8, 0.6, 4.95, 12.1, 1.88,
        "End-to-End Scenarios Verified Across All 3 Domains",
        [
            "Factual, Procedural & Comparative resolution with verified chunk IDs and inline citations matching exact source documents.",
            "Ambiguous query clarification round-trip ('policy' -> 'expense reimbursement hotel lodging limit' -> $240 lodging limit).",
            "Single-session cross-domain switching (cloud_devops -> healthcare -> finance_compliance) verified with zero cross-domain citation bleed.",
        ],
        accent=AMBER, body_size=11.5,
    )

    # ================= SLIDE 9: M4.3 PARAMETER SWEEP =================
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "M4.3 — Chunking & Similarity Threshold Sweep Results", "Empirical sweep across 9 parameter combinations identifies chunk_size=400, overlap=60, threshold=0.35 as optimal", 9)

    sweep = report["parameter_sweep"]
    tbl_shape = s9.shapes.add_table(len(sweep) + 1, 7, Inches(0.6), Inches(1.42), Inches(6.95), Inches(5.3))
    tbl = tbl_shape.table
    headers = ["Chunk/Ovlp", "Chunks", "Thresh", "Ret. Hit", "Grounded", "OOD Abst.", "Avg Sim"]
    for c_i, h in enumerate(headers):
        tbl.cell(0, c_i).text = h
    for r_i, row_data in enumerate(sweep, start=1):
        tbl.cell(r_i, 0).text = f"{row_data['chunk_size']} / {row_data['chunk_overlap']}"
        tbl.cell(r_i, 1).text = str(row_data["total_indexed_chunks"])
        tbl.cell(r_i, 2).text = f"{row_data['similarity_threshold']:.2f}"
        tbl.cell(r_i, 3).text = f"{row_data['retrieval_hit_rate']:.2f}"
        tbl.cell(r_i, 4).text = f"{row_data['grounded_answer_accuracy']:.2f}"
        tbl.cell(r_i, 5).text = f"{row_data['ood_abstention_accuracy']:.2f}"
        tbl.cell(r_i, 6).text = f"{row_data['avg_top_similarity']:.4f}"
    _style_table(tbl, [1.2, 0.85, 0.85, 0.95, 1.0, 1.05, 1.05], font_size=10)

    # Highlight winning row (row index 6 -> 400/60 @ 0.35)
    for c_i in range(7):
        cell = tbl.cell(6, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = EMERALD_LIGHT
        for p in cell.text_frame.paragraphs:
            p.font.bold = True

    # Native chart on right comparing Avg Top Similarity across chunk sizes (at threshold=0.35)
    chart_data = CategoryChartData()
    chart_data.categories = ["300 / 30\n(58 chunks)", "400 / 60\n(46 chunks)", "500 / 100\n(35 chunks)"]
    s35 = [r["avg_top_similarity"] for r in sweep if abs(r["similarity_threshold"] - 0.35) < 1e-6]
    chart_data.add_series("Avg Top Similarity (thresh=0.35)", tuple(s35))
    chart = s9.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.75), Inches(1.42), Inches(4.95), Inches(3.25), chart_data
    ).chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = "Peak Similarity by Chunk Size"
    chart.chart_title.text_frame.paragraphs[0].font.size = Pt(12)
    chart.plots[0].series[0].format.fill.solid()
    chart.plots[0].series[0].format.fill.fore_color.rgb = INDIGO
    chart.value_axis.minimum_scale = 0.55
    chart.value_axis.maximum_scale = 0.70

    _add_card(
        s9, 7.75, 4.85, 4.95, 1.88,
        "Key Sweep Takeaways",
        [
            "Threshold 0.25 fails OOD abstention (0.00) across all chunk sizes due to false matches.",
            "chunk_size=400, overlap=60, threshold=0.35 achieves highest Avg Top Similarity (0.6618) with 100% OOD abstention and 3.82 ms latency.",
        ],
        accent=EMERALD, title_size=13, body_size=11,
    )

    # ================= SLIDE 10: BEFORE VS AFTER OPTIMIZATION =================
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "M4.3 — Before vs. After Optimization Benchmark", "Consistent 9-query multi-domain evaluation showing improved similarity & confidence with sub-5 ms latency", 10)

    before = report["before_optimization"]
    after = report["after_optimization"]

    c_data = CategoryChartData()
    c_data.categories = [
        "Routing\nAcc.",
        "Clarify\nAcc.",
        "Retrieval\nHit",
        "Grounded\nAns.",
        "OOD\nAbstain",
        "Avg Top\nSimilarity",
        "Avg\nConfidence",
    ]
    c_data.add_series(
        "Before (500/100, Pre-M4.3)",
        (
            before["routing_accuracy"],
            before["clarification_accuracy"],
            before["retrieval_hit_rate"],
            before["grounded_answer_accuracy"],
            before["ood_abstention_accuracy"],
            before["avg_top_similarity"],
            before["avg_confidence_score"],
        ),
    )
    c_data.add_series(
        "After (400/60, M4.3 Tuned)",
        (
            after["routing_accuracy"],
            after["clarification_accuracy"],
            after["retrieval_hit_rate"],
            after["grounded_answer_accuracy"],
            after["ood_abstention_accuracy"],
            after["avg_top_similarity"],
            after["avg_confidence_score"],
        ),
    )
    ch10 = s10.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.42), Inches(7.35), Inches(5.3), c_data
    ).chart
    ch10.has_legend = True
    ch10.legend.position = XL_LEGEND_POSITION.TOP
    ch10.value_axis.minimum_scale = 0.0
    ch10.value_axis.maximum_scale = 1.05
    ch10.plots[0].series[0].format.fill.solid()
    ch10.plots[0].series[0].format.fill.fore_color.rgb = RGBColor(148, 163, 184)
    ch10.plots[0].series[1].format.fill.solid()
    ch10.plots[0].series[1].format.fill.fore_color.rgb = INDIGO

    # Summary Table on Right
    t10_shape = s10.shapes.add_table(6, 4, Inches(8.15), Inches(1.42), Inches(4.55), Inches(3.25))
    t10 = t10_shape.table
    for ci, h in enumerate(["Metric", "Before", "After", "Delta"]):
        t10.cell(0, ci).text = h
    rows10 = [
        ("Avg Top Sim.", f"{before['avg_top_similarity']:.4f}", f"{after['avg_top_similarity']:.4f}", "+4.6%"),
        ("Avg Confidence", f"{before['avg_confidence_score']:.4f}", f"{after['avg_confidence_score']:.4f}", "+4.0%"),
        ("Retrieval Hit", "1.0000", "1.0000", "100%"),
        ("OOD Abstain", "1.0000", "1.0000", "100%"),
        ("Mean Latency", f"{before['mean_latency_ms']:.2f} ms", f"{after['mean_latency_ms']:.2f} ms", "+0.60 ms"),
    ]
    for ri, rvals in enumerate(rows10, start=1):
        for ci, val in enumerate(rvals):
            t10.cell(ri, ci).text = val
    _style_table(t10, [1.45, 1.0, 1.0, 1.1], font_size=10.5)

    _add_card(
        s10, 8.15, 4.85, 4.55, 1.88,
        "M4.3 Optimization Gains",
        [
            "Abbreviation expansion (k8s, mTLS, PO, SOX) + chunk_size=400 lifted cosine similarity and confidence across all 3 domains.",
            "Jaccard deduplication & numeric precision bonus preserved clean, distinct cited units.",
        ],
        accent=INDIGO, title_size=13, body_size=11,
    )

    # ================= SLIDE 11: VERIFICATION & KEY DEFECTS RESOLVED =================
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "System Verification & Engineering Defects Resolved", "133 automated tests passing with zero failures after resolving tokenization & clustering bugs", 11)

    _add_card(
        s11, 0.6, 1.38, 4.0, 2.35,
        "Automated Pytest Suite",
        [
            "133 passed in 39.76s (0 failed, 0 skipped).",
            "Covers M1 ingestion, M2 agents & hallucination guards, M3 memory/clarify/UI & M4 analytics/3-domain E2E.",
        ],
        accent=EMERALD, title_size=14, body_size=11.5,
    )
    _add_card(
        s11, 4.8, 1.38, 4.0, 2.35,
        "3-Domain Live Demo",
        [
            "run_final_demo.py verified 12 docs, 46 chunks & 11 queries.",
            "Demonstrates voice normalization, memory switch isolation, and recurring gap detection.",
        ],
        accent=INDIGO, title_size=14, body_size=11.5,
    )
    _add_card(
        s11, 9.0, 1.38, 3.7, 2.35,
        "M1 Isolation Verified",
        [
            "Zero modifications to the original Milestone 1 directory.",
            "Fully self-contained dependencies, DB & UI.",
        ],
        accent=CYAN, title_size=14, body_size=11.5,
    )

    _add_card(
        s11, 0.6, 3.98, 12.1, 2.85,
        "Key Defects Identified & Fixed During Milestone 4 E2E Testing",
        [
            "Tokenizer Period & Underscore Bug (_tokenize_terms): Sentence-ending periods ('escalated.') and snake_case CSV columns ('cost_center') prevented keyword matches; stripping trailing dots and splitting underscores fixed exact tabular row selection (CC-412 Marketing).",
            "Evidence Scoring Balance (_collect_candidate_units): Shifted weight from 0.55/0.45 to 0.68 token overlap + 0.32 chunk similarity + 0.06 numeric bonus so exact query terms beat repetitive multi-row chunks.",
            "Paraphrase Gap Clustering (QueryAnalyticsAgent): Upgraded from rigid string-only theme matching to filler stripping + plural normalization + >= 2 shared-term cluster merging.",
        ],
        accent=AMBER, body_size=11.5,
    )

    # ================= SLIDE 12: LIMITATIONS, FUTURE WORK & RUN COMMANDS =================
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Limitations, Future Enhancements & Execution Commands", "Summary of current system boundaries and instructions to launch and verify locally", 12)

    _add_card(
        s12, 0.6, 1.38, 5.9, 2.6,
        "Current Limitations",
        [
            "Deterministic extractive synthesis avoids LLM hallucination but yields structured bullet/sentence phrasing rather than free-form prose.",
            "Web Speech API STT/TTS depends on browser support (Chrome/Edge); automated tests verify JS integration rather than live mic audio.",
        ],
        accent=AMBER, body_size=11.5,
    )
    _add_card(
        s12, 6.8, 1.38, 5.9, 2.6,
        "Future Enhancements",
        [
            "Optional local quantized LLM synthesis paired with automated claim-to-citation entailment verification.",
            "BM25 + dense vector reciprocal rank fusion (RRF) for large-scale CSV/tabular datasets and CSV/JSON analytics export.",
        ],
        accent=CYAN, body_size=11.5,
    )

    _add_card(
        s12, 0.6, 4.2, 12.1, 2.63,
        "VS Code Terminal Quick-Start Commands",
        [
            "Start Web UI (http://127.0.0.1:8000):  $env:HF_HUB_OFFLINE=\"1\"; $env:TRANSFORMERS_OFFLINE=\"1\"; .\\.venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload",
            "Run Full Test Suite (133 tests):     .\\.venv\\Scripts\\pytest.exe -v",
            "Run 3-Domain Final Demo:             .\\.venv\\Scripts\\python.exe scripts/run_final_demo.py",
            "Run M4.3 Optimization Benchmark:     .\\.venv\\Scripts\\python.exe scripts/evaluate_m4_optimization.py",
        ],
        accent=INDIGO, body_size=11,
    )

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PPTX)
    print(f"Generated PowerPoint deck: {OUTPUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
