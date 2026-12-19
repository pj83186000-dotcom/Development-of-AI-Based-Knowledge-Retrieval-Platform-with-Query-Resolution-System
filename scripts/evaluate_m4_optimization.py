"""Milestone 4.3 Empirical Optimization & Before/After Benchmark Script.

Evaluates chunk size / overlap strategies, similarity thresholds, M4.3 query
abbreviation & routing optimization, retrieval deduplication, and numeric-precision
response synthesis across all 3 knowledge domains using consistent datasets.
Outputs observed metrics to evaluation/m4_optimization_report.json.
"""

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.agents.orchestrator import QueryResolutionOrchestrator
from backend.app.agents.query_understanding import QueryType, QueryUnderstandingAgent
from backend.app.database.connection import init_db
from backend.app.ingestion.pipeline import IngestionPipeline


SAMPLE_ROOT = PROJECT_ROOT / "sample_documents"
REPORT_PATH = PROJECT_ROOT / "evaluation" / "m4_optimization_report.json"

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

# Consistent evaluation dataset spanning 3 domains, abbreviations, procedural, comparative, clarification & OOD
EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "query": "What is etcd in k8s cluster architecture?",
        "expected_type": "factual",
        "expected_domain": "cloud_devops",
        "expected_doc": "kubernetes_cluster_setup.txt",
        "expected_keywords": ["key-value store"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "How does mTLS protect service-to-service traffic?",
        "expected_type": "factual",
        "expected_domain": "cloud_devops",
        "expected_doc": "network_security_policy.pdf",
        "expected_keywords": ["tls", "certificate", "zero-trust", "encrypted"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "How many participants are enrolled in Phase I clinical trials?",
        "expected_type": "factual",
        "expected_domain": "healthcare",
        "expected_doc": "clinical_trial_protocol.txt",
        "expected_keywords": ["20 to 80"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "What is the domestic daily meal per diem cap?",
        "expected_type": "factual",
        "expected_domain": "finance_compliance",
        "expected_doc": "expense_reimbursement_policy.txt",
        "expected_keywords": ["$75"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "What is the step-by-step vendor onboarding workflow before issuing a PO?",
        "expected_type": "procedural",
        "expected_domain": "finance_compliance",
        "expected_doc": "vendor_onboarding_sop.docx",
        "expected_keywords": ["w-9", "sanctions", "purchase order"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "Compare Standard Micro-Purchase and Enterprise RFP Contract procurement tiers.",
        "expected_type": "comparative",
        "expected_domain": "finance_compliance",
        "expected_doc": "vendor_onboarding_sop.docx",
        "expected_keywords": ["micro-purchase", "enterprise rfp"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "What does SOX require for financial audit logs?",
        "expected_type": "factual",
        "expected_domain": "finance_compliance",
        "expected_doc": "financial_audit_controls.pdf",
        "expected_keywords": ["immutably", "seven years", "sox", "audit"],
        "expect_clarification": False,
        "expect_answered": True,
    },
    {
        "query": "policy",
        "expected_type": "ambiguous",
        "expected_domain": "general",
        "expected_doc": None,
        "expected_keywords": [],
        "expect_clarification": True,
        "expect_answered": False,
    },
    {
        "query": "What is the corporate jet fuel hedging policy for Mars flights?",
        "expected_type": "factual",
        "expected_domain": "finance_compliance",
        "expected_doc": None,
        "expected_keywords": [],
        "expect_clarification": False,
        "expect_answered": False,
    },
]


def _ingest_corpus(db_path: str, chunk_size: int, chunk_overlap: int) -> int:
    pipeline = IngestionPipeline(db_path=db_path)
    total_chunks = 0
    for dom, fnames in DOMAIN_FILES.items():
        for fname in fnames:
            fpath = SAMPLE_ROOT / dom / fname
            res = pipeline.process_file(
                filename=fname,
                file_bytes=fpath.read_bytes(),
                domain=dom,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            total_chunks += res.chunk_count
    return total_chunks


def _run_eval_pass(
    db_path: str,
    threshold: float,
    expand_abbrev: bool,
    dedup_passages: bool,
) -> Dict[str, Any]:
    orch = QueryResolutionOrchestrator(db_path=db_path)

    # Toggle M4.3 features cleanly for empirical A/B measurement without mutating module state permanently
    orig_expand = QueryUnderstandingAgent._expand_query_abbreviations
    orig_dedup = orch.ra._is_near_duplicate
    try:
        if not expand_abbrev:
            QueryUnderstandingAgent._expand_query_abbreviations = staticmethod(lambda q: q)
        if not dedup_passages:
            orch.ra._is_near_duplicate = staticmethod(lambda a, b, threshold=0.85: False)

        routing_hits = 0
        clarification_hits = 0
        answerable_total = 0
        retrieval_hits = 0
        grounded_hits = 0
        ood_total = 0
        ood_abstain_hits = 0
        sim_scores: List[float] = []
        conf_scores: List[float] = []
        latencies: List[float] = []
        case_details: List[Dict[str, Any]] = []

        for item in EVAL_DATASET:
            t0 = time.perf_counter()
            res = orch.resolve_query(
                query=item["query"],
                top_k=3,
                similarity_threshold=threshold,
                use_memory=False,
                log_to_db=False,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(elapsed_ms)

            actual_type = res.query_classification.query_type.value if res.query_classification else "unknown"
            if actual_type == item["expected_type"]:
                routing_hits += 1
            if res.clarification_required == item["expect_clarification"]:
                clarification_hits += 1

            top_sim = max((c.similarity_score for c in res.retrieved_chunks), default=0.0)
            conf_val = res.confidence.score if res.confidence else 0.0

            if item["expect_answered"]:
                answerable_total += 1
                sim_scores.append(top_sim)
                conf_scores.append(conf_val)
                if any(c.document_name == item["expected_doc"] for c in res.retrieved_chunks):
                    retrieval_hits += 1
                ans_lower = (res.generated_answer or "").lower()
                if res.has_sufficient_evidence and any(kw in ans_lower for kw in item["expected_keywords"]):
                    grounded_hits += 1
            elif not item["expect_clarification"]:
                ood_total += 1
                if not res.has_sufficient_evidence:
                    ood_abstain_hits += 1

            case_details.append(
                {
                    "query": item["query"],
                    "actual_type": actual_type,
                    "clarification_required": res.clarification_required,
                    "has_sufficient_evidence": res.has_sufficient_evidence,
                    "top_similarity": round(top_sim, 4),
                    "confidence_score": round(conf_val, 4),
                    "latency_ms": elapsed_ms,
                }
            )

        n = len(EVAL_DATASET)
        return {
            "routing_accuracy": round(routing_hits / n, 4),
            "clarification_accuracy": round(clarification_hits / n, 4),
            "retrieval_hit_rate": round(retrieval_hits / max(1, answerable_total), 4),
            "grounded_answer_accuracy": round(grounded_hits / max(1, answerable_total), 4),
            "ood_abstention_accuracy": round(ood_abstain_hits / max(1, ood_total), 4),
            "avg_top_similarity": round(sum(sim_scores) / max(1, len(sim_scores)), 4),
            "avg_confidence_score": round(sum(conf_scores) / max(1, len(conf_scores)), 4),
            "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
            "cases": case_details,
        }
    finally:
        QueryUnderstandingAgent._expand_query_abbreviations = orig_expand
        orch.ra._is_near_duplicate = orig_dedup


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        # 1. Chunking & threshold sweep
        sweep_results = []
        for c_size, c_overlap in [(300, 30), (400, 60), (500, 100)]:
            db_file = str(tmp_root / f"sweep_{c_size}_{c_overlap}.sqlite")
            init_db(db_file)
            total_chunks = _ingest_corpus(db_file, chunk_size=c_size, chunk_overlap=c_overlap)
            for thresh in [0.25, 0.30, 0.35]:
                metrics = _run_eval_pass(
                    db_path=db_file,
                    threshold=thresh,
                    expand_abbrev=True,
                    dedup_passages=True,
                )
                sweep_results.append(
                    {
                        "chunk_size": c_size,
                        "chunk_overlap": c_overlap,
                        "total_indexed_chunks": total_chunks,
                        "similarity_threshold": thresh,
                        "retrieval_hit_rate": metrics["retrieval_hit_rate"],
                        "grounded_answer_accuracy": metrics["grounded_answer_accuracy"],
                        "ood_abstention_accuracy": metrics["ood_abstention_accuracy"],
                        "avg_top_similarity": metrics["avg_top_similarity"],
                        "mean_latency_ms": metrics["mean_latency_ms"],
                    }
                )

        # 2. Baseline (pre-M4.3) vs Optimized (M4.3) A/B comparison
        base_db = str(tmp_root / "baseline.sqlite")
        init_db(base_db)
        _ingest_corpus(base_db, chunk_size=500, chunk_overlap=100)
        baseline = _run_eval_pass(
            db_path=base_db,
            threshold=0.35,
            expand_abbrev=False,
            dedup_passages=False,
        )

        opt_db = str(tmp_root / "optimized.sqlite")
        init_db(opt_db)
        _ingest_corpus(opt_db, chunk_size=400, chunk_overlap=60)
        optimized = _run_eval_pass(
            db_path=opt_db,
            threshold=0.35,
            expand_abbrev=True,
            dedup_passages=True,
        )

        report = {
            "dataset_size": len(EVAL_DATASET),
            "domains_evaluated": list(DOMAIN_FILES.keys()),
            "parameter_sweep": sweep_results,
            "before_optimization": {
                "config": {"chunk_size": 500, "chunk_overlap": 100, "similarity_threshold": 0.35, "m4_optimizations": False},
                **{k: v for k, v in baseline.items() if k != "cases"},
            },
            "after_optimization": {
                "config": {"chunk_size": 400, "chunk_overlap": 60, "similarity_threshold": 0.35, "m4_optimizations": True},
                **{k: v for k, v in optimized.items() if k != "cases"},
            },
            "after_case_details": optimized["cases"],
        }

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved M4.3 optimization report to {REPORT_PATH}")
        print("BEFORE:", json.dumps(report["before_optimization"], indent=2))
        print("AFTER :", json.dumps(report["after_optimization"], indent=2))


if __name__ == "__main__":
    main()
