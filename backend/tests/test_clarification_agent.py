"""Unit and integration tests for Milestone 3.1 Clarification Agent."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.agents.clarification_agent import (
    AmbiguityReason,
    ClarificationAgent,
)
from backend.app.agents.orchestrator import QueryResolutionOrchestrator
from backend.app.agents.query_understanding import QueryUnderstandingAgent
from backend.app.agents.response_generation import GenerationStatus
from backend.app.agents.retrieval_agent import RetrievalAgent
from backend.app.database.connection import init_db
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.main import app

SAMPLE_DIR = Path("sample_documents")


@pytest.fixture(scope="module")
def kb_db(tmp_path_factory) -> str:
    temp_dir = tmp_path_factory.mktemp("m31_clarify_db")
    db_file = temp_dir / "m31_kb.sqlite"
    init_db(str(db_file))
    pipe = IngestionPipeline(db_path=str(db_file))
    for folder, fn in (
        ("cloud_devops", "kubernetes_cluster_setup.txt"),
        ("cloud_devops", "network_security_policy.pdf"),
        ("healthcare", "hospital_patient_triage_guidelines.docx"),
        ("healthcare", "pediatric_vaccination_schedule.pdf"),
    ):
        with open(SAMPLE_DIR / folder / fn, "rb") as f:
            pipe.process_file(fn, f.read(), domain=folder)
    return str(db_file)


def test_detects_ambiguous_incomplete_and_multi_interpretation_queries():
    ca = ClarificationAgent(QueryUnderstandingAgent(use_embeddings=False))

    # 1. Unclear terminology / isolated fragment
    a_term = ca.analyze_query("kubernetes")
    assert a_term.requires_clarification is True
    assert a_term.ambiguity_reason == AmbiguityReason.UNCLEAR_TERMINOLOGY
    assert "kubernetes" in a_term.clarification_question.lower()

    # 2. Incomplete comparison request
    a_inc = ca.analyze_query("Compare Kubernetes")
    assert a_inc.requires_clarification is True
    assert a_inc.ambiguity_reason == AmbiguityReason.INCOMPLETE_REQUEST
    assert "missing" in a_inc.clarification_question.lower()

    # 3. Generic multi-interpretation query across domains
    a_multi = ca.analyze_query("Explain the policy", available_domains=["cloud_devops", "healthcare"])
    assert a_multi.requires_clarification is True
    assert a_multi.ambiguity_reason == AmbiguityReason.MULTIPLE_INTERPRETATIONS
    assert len(a_multi.suggested_options) >= 2

    # 4. Missing context / dangling pronoun
    a_pron = ca.analyze_query("How do I administer it?")
    assert a_pron.requires_clarification is True
    assert a_pron.ambiguity_reason == AmbiguityReason.MISSING_CONTEXT


def test_multipart_query_detection_and_resolution_splitting():
    ca = ClarificationAgent(QueryUnderstandingAgent(use_embeddings=False))

    # Clear multi-part query -> can resolve together
    clear_mp = ca.analyze_query(
        "What is the role of etcd in Kubernetes cluster architecture? And how does mutual TLS secure traffic?"
    )
    assert clear_mp.is_multipart is True
    assert clear_mp.can_resolve_together is True
    assert clear_mp.requires_clarification is False
    assert len(clear_mp.sub_queries) == 2

    # Multi-part with one unclear requirement -> requires clarification
    unclear_mp = ca.analyze_query("What is etcd in Kubernetes? And dosage?")
    assert unclear_mp.is_multipart is True
    assert unclear_mp.can_resolve_together is False
    assert unclear_mp.requires_clarification is True
    assert unclear_mp.ambiguity_reason == AmbiguityReason.UNRESOLVED_MULTIPART
    assert "dosage" in unclear_mp.clarification_question.lower()


def test_combine_clarification_refines_query_and_rejects_empty_reply():
    ca = ClarificationAgent(QueryUnderstandingAgent(use_embeddings=False))

    # Pronoun replacement
    res1 = ca.combine_clarification(
        original_query="How do I administer it?",
        clarification_response="pediatric resuscitation",
        ambiguity_reason=AmbiguityReason.MISSING_CONTEXT,
    )
    assert res1.still_requires_clarification is False
    assert "pediatric resuscitation" in res1.refined_query.lower()

    # Isolated fragment refinement
    res2 = ca.combine_clarification(
        original_query="dosage",
        clarification_response="Hepatitis B vaccine at birth",
        ambiguity_reason=AmbiguityReason.UNCLEAR_TERMINOLOGY,
    )
    assert res2.still_requires_clarification is False
    assert "hepatitis b" in res2.refined_query.lower()

    # Empty clarification reply keeps requiring clarification
    res_empty = ca.combine_clarification(
        original_query="cluster update?",
        clarification_response="???",
        ambiguity_reason=AmbiguityReason.UNCLEAR_TERMINOLOGY,
    )
    assert res_empty.still_requires_clarification is True
    assert res_empty.follow_up_question


def test_orchestrator_clarification_round_trip_and_clear_multipart(kb_db: str):
    orch = QueryResolutionOrchestrator(
        query_understanding_agent=QueryUnderstandingAgent(use_embeddings=True),
        retrieval_agent=RetrievalAgent(db_path=kb_db),
        db_path=kb_db,
    )
    sess = "sess_m31_roundtrip"

    # Turn 1: Ambiguous query -> pauses with targeted follow-up
    r1 = orch.resolve_query("etcd", session_id=sess, log_to_db=False)
    assert r1.clarification_required is True
    assert r1.generation_status == GenerationStatus.CLARIFICATION_REQUIRED
    assert r1.clarification_question

    # Turn 2: User supplies clarification reply (without repeating original query)
    r2 = orch.resolve_query(
        "etcd",
        clarification_response="role in Kubernetes cluster architecture",
        session_id=sess,
        log_to_db=False,
    )
    assert r2.clarification_required is False
    assert r2.generation_status == GenerationStatus.ANSWERED
    assert r2.has_sufficient_evidence is True
    assert "etcd" in r2.generated_answer.lower()
    assert any(c.document_name == "kubernetes_cluster_setup.txt" for c in r2.citations)

    # Clear multi-part query resolved together across two documents
    r_mp = orch.resolve_query(
        "What is the role of etcd in Kubernetes cluster architecture? And what encryption protocol is required for zero trust network security policy?",
        session_id="sess_m31_multipart",
        log_to_db=False,
    )
    assert r_mp.clarification_required is False
    assert r_mp.is_multipart is True
    assert r_mp.generation_status == GenerationStatus.ANSWERED
    doc_names = {c.document_name for c in r_mp.citations}
    assert "kubernetes_cluster_setup.txt" in doc_names
    assert "network_security_policy.pdf" in doc_names


def test_clarify_api_endpoint_and_openapi(kb_db: str, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", kb_db)
    with TestClient(app) as client:
        res1 = client.post(
            "/api/agents/clarify",
            json={"query": "Compare Kubernetes", "session_id": "sess_api_clarify"},
        )
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["requires_clarification"] is True
        assert body1["ambiguity_reason"] == "incomplete_request"

        res2 = client.post(
            "/api/agents/clarify",
            json={
                "query": "Compare Kubernetes",
                "clarification_response": "Docker containers",
                "session_id": "sess_api_clarify",
            },
        )
        assert res2.status_code == 200
        body2 = res2.json()
        assert body2["requires_clarification"] is False
        assert "docker" in body2["refined_query"].lower()

    assert "/api/agents/clarify" in app.openapi()["paths"]
