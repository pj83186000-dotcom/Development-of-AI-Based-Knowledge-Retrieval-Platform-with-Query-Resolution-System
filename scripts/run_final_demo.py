"""Milestone 4.4 End-to-End Multi-Domain Final Demonstration Script.

Demonstrates:
1. Multi-format document ingestion across 3 domains (cloud_devops, healthcare, finance_compliance)
2. Grounded factual, procedural, and comparative QA with Transparency metadata
3. Ambiguous query detection & Clarification Agent interactive resolution
4. Multi-turn Conversation Memory & cross-domain context switching
5. Voice transcript normalization + pipeline resolution
6. Query Analytics & recurring Knowledge Gap Detection from unanswered/low-confidence queries
"""

from pathlib import Path
import re
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.agents.orchestrator import QueryResolutionOrchestrator
from backend.app.database.connection import init_db
from backend.app.ingestion.pipeline import IngestionPipeline


SAMPLE_ROOT = PROJECT_ROOT / "sample_documents"
DOMAIN_FILES = {
    "cloud_devops": [
        "kubernetes_cluster_setup.txt",
        "ci_cd_deployment_pipeline.docx",
        "network_security_policy.pdf",
        "server_incident_metrics.csv",
    ],
    "healthcare": [
        "clinical_trial_protocol.txt",
        "hospital_patient_triage_guidelines.docx",
        "pediatric_vaccination_schedule.pdf",
        "vital_signs_reference_ranges.csv",
    ],
    "finance_compliance": [
        "expense_reimbursement_policy.txt",
        "vendor_onboarding_sop.docx",
        "financial_audit_controls.pdf",
        "quarterly_budget_variance.csv",
    ],
}


def normalize_voice_transcript(raw_text: str) -> str:
    """Mirror frontend M4.3 spoken-punctuation normalization for voice queries."""
    text = re.sub(r"\s+", " ", raw_text or "")
    text = re.sub(r"\bquestion mark\b", "?", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:period|full stop)\b", ".", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcomma\b", ",", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([?.!,])", r"\1", text).strip()
    return (text[0].upper() + text[1:]) if text else ""


def _print_result(title: str, res) -> None:
    print(f"\n--- {title} ---")
    print(f"Query          : {res.original_query}")
    if res.resolved_query and res.resolved_query != res.original_query:
        print(f"Resolved Query : {res.resolved_query}")
    qtype = res.query_classification.query_type.value if res.query_classification else "n/a"
    print(f"Classification : {qtype} | Memory Used: {res.memory_context_used} | Latency: {res.response_time_ms} ms")
    if res.clarification_required:
        print(f"Clarification  : {res.clarification_question}")
        if res.suggested_options:
            print(f"Options        : {res.suggested_options}")
        return
    if not res.has_sufficient_evidence:
        print(f"Status         : {res.generation_status.value} ({res.groundedness_status.value})")
        print(f"Message        : {res.unavailable_message}")
    else:
        conf = f"{res.confidence.level.value.upper()} ({res.confidence.score:.4f})" if res.confidence else "N/A"
        print(f"Confidence     : {conf}")
        print(f"Answer         : {res.generated_answer}")
        print("Transparency Citations:")
        for idx, c in enumerate(res.citations, start=1):
            print(
                f"  [{idx}] {c.document_name} (domain={c.domain}, chunk_id={c.chunk_id}, "
                f"chunk_index={c.chunk_index}, relevance={c.relevance_score:.4f})"
            )


def run_demo() -> None:
    print("=" * 72)
    print("RAG KNOWLEDGE ASSISTANT - MILESTONE 4 MULTI-DOMAIN DEMONSTRATION")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_file = str(Path(tmp_dir) / "final_demo.sqlite")
        init_db(db_file)

        # 1. Ingestion across 3 domains
        pipeline = IngestionPipeline(db_path=db_file)
        total_chunks = 0
        for dom, files in DOMAIN_FILES.items():
            dom_chunks = 0
            for fname in files:
                res = pipeline.process_file(
                    filename=fname,
                    file_bytes=(SAMPLE_ROOT / dom / fname).read_bytes(),
                    domain=dom,
                    chunk_size=400,
                    chunk_overlap=60,
                )
                dom_chunks += res.chunk_count
            total_chunks += dom_chunks
            print(f"[INGEST] Domain '{dom}': {len(files)} documents -> {dom_chunks} chunks indexed")
        print(f"[INGEST] Total indexed chunks across 3 domains: {total_chunks}")

        orch = QueryResolutionOrchestrator(db_path=db_file)

        # 2. Grounded QA across domains (Factual, Procedural, Comparative)
        _print_result(
            "1. Factual Query (Cloud & DevOps + Abbreviation k8s)",
            orch.resolve_query("What is etcd in k8s cluster architecture?", top_k=3, similarity_threshold=0.28),
        )
        _print_result(
            "2. Procedural Query (Finance & Compliance)",
            orch.resolve_query(
                "What is the step-by-step vendor onboarding workflow before issuing a PO?",
                top_k=3,
                similarity_threshold=0.28,
            ),
        )
        _print_result(
            "3. Comparative Query (Healthcare Clinical Trials)",
            orch.resolve_query(
                "Compare Phase I and Phase III clinical trial cohort sizes.",
                top_k=3,
                similarity_threshold=0.25,
            ),
        )

        # 3. Clarification Flow
        clarify_sess = "demo_clarify_session"
        _print_result(
            "4a. Ambiguous Query -> Clarification Gate",
            orch.resolve_query("policy", session_id=clarify_sess),
        )
        _print_result(
            "4b. Clarification Reply -> Grounded Resolution",
            orch.resolve_query(
                "policy",
                clarification_response="expense reimbursement hotel lodging limit",
                session_id=clarify_sess,
                similarity_threshold=0.25,
            ),
        )

        # 4. Multi-Turn Memory & Cross-Domain Switching
        mem_sess = "demo_multiturn_session"
        _print_result(
            "5a. Multi-Turn Turn 1 (Cloud & DevOps)",
            orch.resolve_query(
                "What is etcd in Kubernetes cluster setup?",
                domain="cloud_devops",
                session_id=mem_sess,
                similarity_threshold=0.28,
            ),
        )
        _print_result(
            "5b. Multi-Turn Turn 2 (Follow-up pronoun resolved via Memory)",
            orch.resolve_query(
                "How does kubelet work alongside it on worker nodes?",
                session_id=mem_sess,
                similarity_threshold=0.25,
            ),
        )
        _print_result(
            "5c. Cross-Domain Switch -> Healthcare",
            orch.resolve_query(
                "What are the vital signs adult normal thresholds?",
                domain="healthcare",
                session_id=mem_sess,
                similarity_threshold=0.25,
            ),
        )

        # 5. Simulated Voice Query Normalization -> Resolution
        spoken_raw = "what is the domestic daily meal per diem cap question mark"
        normalized_voice = normalize_voice_transcript(spoken_raw)
        print(f"\n[VOICE STT] Raw transcript: '{spoken_raw}' -> Normalized: '{normalized_voice}'")
        _print_result(
            "6. Voice-Transcribed Query Resolution",
            orch.resolve_query(normalized_voice, domain="finance_compliance", similarity_threshold=0.28),
        )

        # 6. Repeated Unanswered Queries -> Knowledge Gap Detection
        _print_result(
            "7a. Unanswered Out-of-Scope Query #1",
            orch.resolve_query(
                "What is the cryptocurrency treasury custody policy?",
                domain="finance_compliance",
                similarity_threshold=0.45,
            ),
        )
        _print_result(
            "7b. Unanswered Out-of-Scope Query #2 (Triggers Gap Pattern)",
            orch.resolve_query(
                "Check cryptocurrency cold-wallet treasury custody guidelines",
                domain="finance_compliance",
                similarity_threshold=0.45,
            ),
        )

        report = orch.aa.get_analytics_report(min_gap_repeats=2)
        print("\n" + "=" * 72)
        print("M4.1 QUERY ANALYTICS & KNOWLEDGE GAP DETECTION SUMMARY")
        print("=" * 72)
        print(
            f"Total Queries: {report.total_queries} | Answered: {report.answered_queries} | "
            f"Unanswered: {report.unanswered_queries} | Clarification Rate: {report.clarification_rate:.1%}"
        )
        print(
            f"Avg Confidence: {report.avg_confidence_score:.4f} | "
            f"Avg Top Similarity: {report.avg_top_similarity:.4f} | "
            f"Avg Latency: {report.avg_response_time_ms:.2f} ms"
        )
        print(f"Queries by Domain     : {report.by_domain}")
        print(f"Queries by Type       : {report.by_query_type}")
        print(f"Top Referenced Docs   : {report.top_referenced_documents[:3]}")
        print("Detected Knowledge Gaps:")
        for g in report.knowledge_gaps:
            print(
                f"  - Theme='{g.theme}' | Count={g.occurrence_count} | Recurring={g.is_recurring_gap} "
                f"| Severity={g.gap_severity.upper()} | Action: {g.recommended_action}"
            )


if __name__ == "__main__":
    run_demo()
