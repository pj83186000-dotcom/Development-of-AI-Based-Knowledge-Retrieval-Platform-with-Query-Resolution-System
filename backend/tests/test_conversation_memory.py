"""Unit and integration tests for Milestone 3.2 Conversation Memory Agent."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.agents.conversation_memory import ConversationMemoryAgent, ReferencedDocument
from backend.app.agents.orchestrator import QueryResolutionOrchestrator
from backend.app.agents.query_understanding import QueryUnderstandingAgent
from backend.app.agents.response_generation import GenerationStatus
from backend.app.agents.retrieval_agent import RetrievalAgent
from backend.app.database.connection import get_connection, init_db
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.main import app

SAMPLE_DIR = Path("sample_documents")


@pytest.fixture(scope="module")
def kb_db(tmp_path_factory) -> str:
    temp_dir = tmp_path_factory.mktemp("m32_memory_db")
    db_file = temp_dir / "m32_kb.sqlite"
    init_db(str(db_file))
    pipe = IngestionPipeline(db_path=str(db_file))
    for folder, fn in (
        ("cloud_devops", "kubernetes_cluster_setup.txt"),
        ("cloud_devops", "network_security_policy.pdf"),
        ("healthcare", "vital_signs_reference_ranges.csv"),
        ("healthcare", "hospital_patient_triage_guidelines.docx"),
    ):
        with open(SAMPLE_DIR / folder / fn, "rb") as f:
            pipe.process_file(fn, f.read(), domain=folder)
    return str(db_file)


def test_memory_separation_from_permanent_kb(kb_db: str):
    """Verify conversation turns are stored independently and clearing memory never deletes KB data."""
    conn = get_connection(kb_db)
    try:
        doc_count_before = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count_before = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        emb_count_before = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    finally:
        conn.close()

    cma = ConversationMemoryAgent(db_path=kb_db)
    sess = "sess_isolation_test"
    cma.record_turn(
        session_id=sess,
        user_query="What is etcd?",
        resolved_query="What is etcd?",
        assistant_response="etcd is Kubernetes key-value store.",
        query_type="factual",
        domain="cloud_devops",
        entities=["etcd", "kubernetes"],
        referenced_documents=[
            ReferencedDocument(document_id="doc_1", document_name="kubernetes_cluster_setup.txt", chunk_ids=["chk_1"])
        ],
        has_sufficient_evidence=True,
    )
    assert len(cma.get_session_turns(sess)) == 1
    cma.clear_session(sess)
    assert len(cma.get_session_turns(sess)) == 0

    conn = get_connection(kb_db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == doc_count_before
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == chunk_count_before
        assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == emb_count_before
    finally:
        conn.close()


def test_followup_resolution_topic_switch_and_bloat_cap(kb_db: str):
    """Verify follow-up rewriting, domain topic switching, and history window/char caps."""
    cma = ConversationMemoryAgent(db_path=kb_db, max_context_turns=2, max_context_chars=250)
    sess = "sess_followup_switch"

    # Record 3 Cloud/DevOps turns
    for i, q in enumerate(
        [
            "What is the role of etcd in Kubernetes cluster architecture?",
            "What does kubelet do on worker nodes?",
            "What does kube-proxy do on worker nodes?",
        ],
        start=1,
    ):
        cma.record_turn(
            session_id=sess,
            user_query=q,
            resolved_query=q,
            assistant_response=f"Grounded answer {i} about Kubernetes components and worker nodes.",
            query_type="factual",
            domain="cloud_devops",
            entities=["kubernetes", "kube-proxy" if i == 3 else "etcd"],
            has_sufficient_evidence=True,
        )

    # 1. Pronoun follow-up reuses recent relevant Cloud turn & stays bounded
    ctx_follow = cma.resolve_context(sess, "How does it maintain network rules?")
    assert ctx_follow.context_used is True
    assert ctx_follow.is_followup is True
    assert ctx_follow.missing_prior_context is False
    assert "kubernetes" in ctx_follow.resolved_query.lower() or "kube-proxy" in ctx_follow.resolved_query.lower()
    assert len(ctx_follow.relevant_turns) <= 2
    assert len(ctx_follow.context_summary or "") <= 260

    # 2. Topic switch to Healthcare drops irrelevant Cloud history
    ctx_switch = cma.resolve_context(sess, "What is the normal resting heart rate range for neonates?")
    assert ctx_switch.topic_switched is True
    assert ctx_switch.context_used is False
    assert ctx_switch.relevant_turns == []
    assert ctx_switch.context_summary is None


def test_missing_or_insufficient_prior_context_handled_safely(kb_db: str):
    """Verify follow-up queries with no prior context or unsupported prior turns ask for clarification."""
    cma = ConversationMemoryAgent(db_path=kb_db)

    # 1. Brand new empty session
    ctx_empty = cma.resolve_context("sess_brand_new", "How do I configure it?")
    assert ctx_empty.missing_prior_context is True
    assert ctx_empty.context_used is False

    # 2. Prior turn had insufficient evidence and no established entities
    sess_unavail = "sess_unavail_prior"
    cma.record_turn(
        session_id=sess_unavail,
        user_query="What is the recipe for sourdough bread?",
        resolved_query="What is the recipe for sourdough bread?",
        assistant_response="Insufficient evidence.",
        query_type="factual",
        entities=[],
        has_sufficient_evidence=False,
    )
    ctx_insuff = cma.resolve_context(sess_unavail, "Why did it fail?")
    assert ctx_insuff.missing_prior_context is True


def test_multiturn_orchestration_followup_and_context_switching(kb_db: str):
    """End-to-end multi-turn orchestrator test: follow-up without restating topic, then domain switch."""
    orch = QueryResolutionOrchestrator(
        query_understanding_agent=QueryUnderstandingAgent(use_embeddings=True),
        retrieval_agent=RetrievalAgent(db_path=kb_db),
        db_path=kb_db,
    )
    sess = "sess_m32_e2e"

    # Turn 1: Establish Kubernetes / kubelet topic
    r1 = orch.resolve_query(
        "What is the role of etcd in Kubernetes cluster architecture?",
        session_id=sess,
        log_to_db=False,
    )
    assert r1.generation_status == GenerationStatus.ANSWERED
    assert "etcd" in r1.generated_answer.lower()

    # Turn 2: Follow-up using pronoun without repeating 'etcd' or 'Kubernetes'
    r2 = orch.resolve_query(
        "How does Kubernetes use it for cluster state?",
        session_id=sess,
        log_to_db=False,
    )
    assert r2.memory_context_used is True
    assert r2.memory_turns_used >= 1
    assert r2.generation_status == GenerationStatus.ANSWERED
    assert "etcd" in r2.resolved_query.lower()

    # Turn 3: Switch domain to Healthcare -> should not pollute with Kubernetes context
    r3 = orch.resolve_query(
        "Compare normal resting heart rate ranges for neonates versus adults.",
        session_id=sess,
        log_to_db=False,
    )
    assert r3.memory_context_used is False
    assert r3.generation_status == GenerationStatus.ANSWERED
    assert any(c.document_name == "vital_signs_reference_ranges.csv" for c in r3.citations)


def test_memory_session_api_endpoints(kb_db: str, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", kb_db)
    sess = "sess_api_mem_check"
    with TestClient(app) as client:
        r_ask = client.post(
            "/api/query/resolve",
            json={
                "query": "What is the role of etcd in Kubernetes cluster architecture?",
                "session_id": sess,
                "log_to_db": False,
            },
        )
        assert r_ask.status_code == 200

        r_get = client.get(f"/api/memory/session/{sess}")
        assert r_get.status_code == 200
        snap = r_get.json()
        assert snap["session_id"] == sess
        assert snap["turn_count"] >= 1
        assert len(snap["turns"]) >= 1

        r_del = client.delete(f"/api/memory/session/{sess}")
        assert r_del.status_code == 200
        assert r_del.json()["status"] == "cleared"

        r_get2 = client.get(f"/api/memory/session/{sess}")
        assert r_get2.status_code == 200
        assert r_get2.json()["turn_count"] == 0
