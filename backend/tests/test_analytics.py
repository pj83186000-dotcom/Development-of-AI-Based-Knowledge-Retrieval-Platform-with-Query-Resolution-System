"""Milestone 4.1 tests for Query Analytics and Knowledge Gap Detection."""

from fastapi.testclient import TestClient

from backend.app.agents.analytics_agent import QueryAnalyticsAgent
from backend.app.agents.orchestrator import QueryResolutionOrchestrator
from backend.app.database.connection import get_connection, init_db
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.main import app


def _seed_cloud_doc(db_path: str) -> str:
    content = (
        "Kubernetes Control Plane Operations.\n"
        "etcd is the consistent key-value backing store for all Kubernetes cluster state.\n"
        "kube-apiserver exposes the Kubernetes API and validates resource definitions.\n"
        "To upgrade a cluster node, run kubectl drain with ignore-daemonsets, upgrade kubelet, and uncordon the node."
    ).encode("utf-8")
    res = IngestionPipeline(db_path=db_path).process_file(
        filename="k8s_ops.txt",
        file_bytes=content,
        domain="cloud_devops",
        chunk_size=260,
        chunk_overlap=40,
    )
    return res.document_id


def test_analytics_tracks_actual_orchestrator_interactions_and_gaps(tmp_path):
    """Compare recorded analytics events against actual orchestrator query outcomes and gaps."""
    db_file = str(tmp_path / "analytics_unit.sqlite")
    init_db(db_file)
    doc_id = _seed_cloud_doc(db_file)

    orch = QueryResolutionOrchestrator(db_path=db_file)

    # 1. Answered factual query
    r1 = orch.resolve_query(
        query="What is etcd used for in Kubernetes?",
        domain="cloud_devops",
        top_k=3,
        similarity_threshold=0.30,
        log_to_db=True,
    )
    assert r1.has_sufficient_evidence is True
    assert r1.response_time_ms is not None and r1.response_time_ms >= 0.0

    # 2. Clarification required query
    r2 = orch.resolve_query(
        query="policy",
        top_k=3,
        similarity_threshold=0.30,
        session_id="sess_ana_clarify",
        log_to_db=True,
    )
    assert r2.clarification_required is True

    # 3. Repeated unanswered knowledge gap queries (missing topic: quantum GPU pricing)
    missing_q1 = "What is the GPU billing rate for quantum clusters?"
    missing_q2 = "Show the quantum cluster GPU billing pricing"
    r3 = orch.resolve_query(
        query=missing_q1,
        domain="cloud_devops",
        top_k=3,
        similarity_threshold=0.45,
        log_to_db=True,
    )
    r4 = orch.resolve_query(
        query=missing_q2,
        domain="cloud_devops",
        top_k=3,
        similarity_threshold=0.45,
        log_to_db=True,
    )
    assert r3.has_sufficient_evidence is False
    assert r4.has_sufficient_evidence is False

    report = orch.aa.get_analytics_report(min_gap_repeats=2)
    assert report.total_queries == 4
    assert report.answered_queries == 1
    assert report.clarification_queries == 1
    assert report.unanswered_queries == 2
    assert report.clarification_rate == 0.25
    assert report.by_domain["cloud_devops"] >= 3
    assert report.by_resolution_status["answered"] == 1
    assert report.by_resolution_status["unavailable"] == 2
    assert report.by_resolution_status["clarification_required"] == 1
    assert report.avg_response_time_ms >= 0.0
    assert any(d["document_name"] == "k8s_ops.txt" for d in report.top_referenced_documents)

    # Recurring knowledge gap must point to the missing quantum GPU billing queries
    recurring_gaps = [g for g in report.knowledge_gaps if g.is_recurring_gap]
    assert len(recurring_gaps) >= 1
    top_gap = recurring_gaps[0]
    assert top_gap.occurrence_count == 2
    assert top_gap.gap_severity == "high"
    assert any("quantum" in q.lower() for q in top_gap.sample_queries)

    # Filtering by domain & resolution_status
    filtered = orch.aa.get_analytics_report(
        domain="cloud_devops",
        resolution_status="unavailable",
        min_gap_repeats=2,
    )
    assert filtered.total_queries == 2
    assert filtered.answered_queries == 0
    assert filtered.unanswered_queries == 2

    # Clearing analytics must preserve permanent knowledge base tables
    deleted = orch.aa.clear_events()
    assert deleted == 4
    conn = get_connection(db_file)
    try:
        doc_count = conn.execute("SELECT COUNT(*) FROM documents WHERE id = ?", (doc_id,)).fetchone()[0]
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc_id,)).fetchone()[0]
    finally:
        conn.close()
    assert doc_count == 1
    assert chunk_count >= 1


def test_analytics_filtering_grouping_and_http_endpoints(tmp_path, monkeypatch):
    """Verify domain, query_type, confidence_level, resolution_status, and date filters over HTTP."""
    db_file = str(tmp_path / "analytics_http.sqlite")
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", db_file)
    init_db(db_file)

    agent = QueryAnalyticsAgent(db_path=db_file)
    agent.clear_events()

    agent.record_query_event(
        query_text="What is the meal limit for international travel?",
        resolved_query="What is the meal limit for international travel?",
        query_type="factual",
        domain="finance_compliance",
        resolution_path="answered",
        clarification_required=False,
        clarification_resolved=False,
        has_sufficient_evidence=True,
        confidence_level="high",
        confidence_score=0.88,
        top_similarity_score=0.81,
        num_retrieved_chunks=2,
        response_time_ms=42.5,
        referenced_documents=[{"document_id": "doc_fin_1", "document_name": "expense_policy.txt"}],
        referenced_chunks=["chk_fin_1"],
        topic_tags=["meal", "limit", "travel"],
    )
    agent.record_query_event(
        query_text="How do I configure blockchain payroll settlement?",
        resolved_query="How do I configure blockchain payroll settlement?",
        query_type="procedural",
        domain="finance_compliance",
        resolution_path="unavailable",
        clarification_required=False,
        clarification_resolved=False,
        has_sufficient_evidence=False,
        confidence_level="unavailable",
        confidence_score=0.0,
        top_similarity_score=0.11,
        num_retrieved_chunks=0,
        response_time_ms=19.2,
        topic_tags=["blockchain", "payroll", "settlement"],
    )
    agent.record_query_event(
        query_text="Compare HIPAA and FHIR privacy controls",
        resolved_query="Compare HIPAA and FHIR privacy controls",
        query_type="comparative",
        domain="healthcare",
        resolution_path="low_confidence",
        clarification_required=False,
        clarification_resolved=False,
        has_sufficient_evidence=True,
        confidence_level="low",
        confidence_score=0.31,
        top_similarity_score=0.36,
        num_retrieved_chunks=1,
        response_time_ms=33.0,
        topic_tags=["hipaa", "fhir", "privacy"],
    )

    with TestClient(app) as client:
        summary_all = client.get("/api/analytics/summary?min_gap_repeats=1")
        assert summary_all.status_code == 200
        body = summary_all.json()
        assert body["total_queries"] == 3
        assert body["by_domain"]["finance_compliance"] == 2
        assert body["by_domain"]["healthcare"] == 1
        assert body["by_query_type"]["factual"] == 1
        assert body["by_query_type"]["procedural"] == 1
        assert body["by_query_type"]["comparative"] == 1
        assert len(body["confidence_trend"]) >= 1

        # Filter by confidence_level=low
        low_res = client.get("/api/analytics/summary?confidence_level=low&min_gap_repeats=1")
        assert low_res.status_code == 200
        assert low_res.json()["total_queries"] == 1
        assert low_res.json()["by_domain"]["healthcare"] == 1

        # Future date filter excludes today's events
        future_res = client.get("/api/analytics/summary?start_date=2099-01-01")
        assert future_res.status_code == 200
        assert future_res.json()["total_queries"] == 0

        # Gaps endpoint
        gaps_res = client.get("/api/analytics/gaps?min_gap_repeats=1")
        assert gaps_res.status_code == 200
        assert len(gaps_res.json()) == 2

        # Delete analytics events
        del_res = client.delete("/api/analytics/events")
        assert del_res.status_code == 200
        assert del_res.json()["deleted_events"] == 3
