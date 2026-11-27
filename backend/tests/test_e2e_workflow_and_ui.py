"""End-to-end HTTP workflow, partial-evidence, multi-chunk, and UI compliance tests for Milestone 2."""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.agents.query_understanding import QueryType
from backend.app.agents.response_generation import (
    GenerationStatus,
    GroundednessStatus,
    ResponseGenerationAgent,
)
from backend.app.agents.retrieval_agent import RetrievedPassage
from backend.app.database.connection import init_db
from backend.app.main import app


def test_end_to_end_http_upload_status_and_resolve(tmp_path, monkeypatch):
    """Verify full HTTP workflow: upload document -> check status -> list -> ask -> verify citations & chunks."""
    db_file = tmp_path / "e2e_m2.sqlite"
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", str(db_file))
    init_db(str(db_file))

    doc_content = (
        "Enterprise Backup Policy.\n"
        "Daily incremental backups run at 02:00 UTC and are retained for 30 days.\n"
        "Weekly full backups run every Sunday at 03:00 UTC and are stored in encrypted S3 buckets.\n"
        "To restore a database snapshot, first verify the SHA-256 checksum, then run the restore-db CLI tool, "
        "and finally validate row counts against the audit log."
    ).encode("utf-8")

    with TestClient(app) as client:
        # 1. Upload document
        upload_res = client.post(
            "/api/documents/upload?domain=general&chunk_size=220&chunk_overlap=40",
            files={"file": ("backup_policy.txt", doc_content, "text/plain")},
        )
        assert upload_res.status_code == 201
        upload_json = upload_res.json()
        assert upload_json["success"] is True
        doc_id = upload_json["document_id"]
        assert upload_json["chunk_count"] >= 2

        # 2. Verify indexing status endpoint
        status_res = client.get(f"/api/documents/status/{doc_id}")
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "processed"
        assert status_res.json()["chunk_count"] == upload_json["chunk_count"]

        # 3. Verify document listing
        list_res = client.get("/api/documents/list")
        assert list_res.status_code == 200
        assert any(d["id"] == doc_id for d in list_res.json())

        # 4. Ask supported factual question
        ask_res = client.post(
            "/api/query/resolve",
            json={"query": "When do weekly full backups run and where are they stored?", "top_k": 3, "similarity_threshold": 0.30},
        )
        assert ask_res.status_code == 200
        ask_json = ask_res.json()
        assert ask_json["generation_status"] == "answered"
        assert ask_json["groundedness_status"] == "grounded"
        assert ask_json["has_sufficient_evidence"] is True
        assert ask_json["query_classification"]["query_type"] == "factual"
        assert "03:00 UTC" in ask_json["generated_answer"] or "Sunday" in ask_json["generated_answer"]
        assert len(ask_json["citations"]) >= 1
        assert ask_json["citations"][0]["document_name"] == "backup_policy.txt"
        assert ask_json["citations"][0]["chunk_id"].startswith("chk_")
        assert ask_json["confidence"]["is_calibrated_probability"] is False

        # 5. Ask multi-chunk question (top_k=2 across chunks)
        proc_res = client.post(
            "/api/query/resolve",
            json={"query": "How do I restore a database snapshot and what is the daily retention?", "top_k": 3, "similarity_threshold": 0.25},
        )
        assert proc_res.status_code == 200
        proc_json = proc_res.json()
        assert proc_json["generation_status"] == "answered"
        assert len(proc_json["retrieved_chunks"]) >= 2
        assert len({c["chunk_id"] for c in proc_json["citations"]}) >= 2

        # 6. Ask unsupported question -> must abstain cleanly
        ood_res = client.post(
            "/api/query/resolve",
            json={"query": "What is the recipe for baking chocolate soufflé?", "top_k": 3, "similarity_threshold": 0.35},
        )
        assert ood_res.status_code == 200
        ood_json = ood_res.json()
        assert ood_json["generation_status"] == "unavailable"
        assert ood_json["groundedness_status"] == "insufficient_evidence"
        assert ood_json["has_sufficient_evidence"] is False
        assert ood_json["citations"] == []

        # 7. Ask ambiguous question -> must stop and request clarification
        amb_res = client.post(
            "/api/query/resolve",
            json={"query": "backups", "top_k": 3, "similarity_threshold": 0.35},
        )
        assert amb_res.status_code == 200
        amb_json = amb_res.json()
        assert amb_json["clarification_required"] is True
        assert amb_json["generation_status"] == "clarification_required"
        assert amb_json["clarification_message"]
        assert amb_json["retrieved_sources"] == []

        # 8. Swagger /docs and legacy semantic search route /api/query/retrieve are disabled
        assert client.get("/docs").status_code == 404
        assert client.post("/api/query/retrieve", json={"query": "backups"}).status_code == 404


def test_partial_evidence_compound_question_identifies_missing_part():
    """Verify compound questions supported only in part answer the supported part and note what is missing."""
    agent = ResponseGenerationAgent()
    chunk = RetrievedPassage(
        chunk_id="chk_part_01",
        document_id="doc_part_01",
        document_name="kubernetes_cluster_setup.txt",
        domain="cloud_devops",
        chunk_index=2,
        rank=1,
        text="etcd is a consistent and highly-available key-value store used as Kubernetes backing store for all cluster state data.",
        similarity_score=0.78,
    )

    res = agent.generate_response(
        query="What is the role of etcd in Kubernetes cluster architecture and what is the Mars colony launch date?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
        relevance_scores=[0.78],
    )
    assert res.generation_status == GenerationStatus.ANSWERED
    assert res.groundedness_status == GroundednessStatus.GROUNDED
    assert "etcd" in res.generated_answer.lower()
    assert res.missing_information_note is not None
    assert "mars colony launch date" in res.missing_information_note.lower()
    assert "only part of your question" in res.missing_information_note.lower()


def test_dashboard_html_meets_ui_requirements():
    """Verify simple UI serves cleanly and excludes Swagger, Semantic Search, and Prototype wording."""
    with TestClient(app) as client:
        res = client.get("/", headers={"accept": "text/html"})
    assert res.status_code == 200
    assert "no-store" in res.headers.get("cache-control", "")
    html = res.text
    assert "RAG Knowledge Assistant" in html
    assert "Milestone 1" not in html
    assert "Prototype" not in html
    assert "Semantic Search" not in html
    assert "/docs" not in html
    assert "Swagger" not in html
    assert "query-input" in html
    assert "file-input" in html
    assert "chunk_id" in html
    assert "similarity_score" in html
    assert "query_classification" in html
