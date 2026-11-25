"""Unit and integration tests for Milestone 2.2 Retrieval Agent (RA).

Validates against actual indexed sample documents across Cloud & DevOps and Healthcare:
1. Factual, Procedural, Comparative, and Unavailable-information queries.
2. Both Cloud & DevOps and Healthcare domains (unfiltered and domain-filtered).
3. Top-K ranking order and count enforcement.
4. Configurable minimum relevance threshold filtering.
5. Source metadata preservation (document_id, document_name, chunk_id, page_number/section, similarity_score).
6. Empty-corpus and below-threshold empty-result handling with clear explanations.
7. Invalid input handling (empty, whitespace, None, non-string, oversized, invalid config).
8. Ambiguous query handoff safety (marked clarification_required without Milestone 3 logic).
9. End-to-end M2.1 QueryUnderstandingAgent -> M2.2 RetrievalAgent integration.
10. FastAPI Retrieval Agent API handler and OpenAPI registration.
"""

import json
from pathlib import Path
import pytest
from fastapi import HTTPException

from backend.app.agents.query_understanding import (
    QueryType,
    QueryUnderstandingAgent,
    RoutingTarget,
)
from backend.app.agents.retrieval_agent import (
    RetrievalAgent,
    RetrievalAgentRequest,
    RetrievalAgentResponse,
    RetrievalStatus,
)
from backend.app.api.retrieval_agent import handle_agent_retrieval
from backend.app.database.connection import get_connection, init_db
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.main import app

SAMPLE_DIR = Path("sample_documents")


@pytest.fixture(scope="module")
def indexed_kb_db(tmp_path_factory) -> str:
    """Ingest all 8 canonical sample documents (Cloud/DevOps + Healthcare) into an isolated SQLite DB."""
    temp_dir = tmp_path_factory.mktemp("m22_retrieval_agent_db")
    db_file = temp_dir / "m22_knowledge_base.sqlite"
    init_db(str(db_file))

    pipeline = IngestionPipeline(db_path=str(db_file))

    cloud_files = [
        "kubernetes_cluster_setup.txt",
        "ci_cd_deployment_pipeline.docx",
        "server_incident_metrics.csv",
        "network_security_policy.pdf",
    ]
    for fn in cloud_files:
        with open(SAMPLE_DIR / "cloud_devops" / fn, "rb") as f:
            pipeline.process_file(fn, f.read(), domain="cloud_devops")

    health_files = [
        "clinical_trial_protocol.txt",
        "hospital_patient_triage_guidelines.docx",
        "vital_signs_reference_ranges.csv",
        "pediatric_vaccination_schedule.pdf",
    ]
    for fn in health_files:
        with open(SAMPLE_DIR / "healthcare" / fn, "rb") as f:
            pipeline.process_file(fn, f.read(), domain="healthcare")

    return str(db_file)


@pytest.fixture(scope="module")
def retrieval_agent(indexed_kb_db: str) -> RetrievalAgent:
    """RetrievalAgent bound to the indexed sample document database."""
    return RetrievalAgent(db_path=indexed_kb_db)


@pytest.fixture(scope="module")
def qua_agent() -> QueryUnderstandingAgent:
    """M2.1 QueryUnderstandingAgent instance for M2.1 -> M2.2 integration tests."""
    return QueryUnderstandingAgent(use_embeddings=True)


# =====================================================================
# 1. Query Category Tests Across Both Domains
# =====================================================================

def test_factual_queries_both_domains(retrieval_agent: RetrievalAgent):
    """Verify factual queries retrieve grounded passages in Cloud & DevOps and Healthcare."""
    cloud_res = retrieval_agent.retrieve(
        query="What is the role of etcd in Kubernetes cluster architecture?",
        query_type=QueryType.FACTUAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert isinstance(cloud_res, RetrievalAgentResponse)
    assert cloud_res.original_query == "What is the role of etcd in Kubernetes cluster architecture?"
    assert cloud_res.query_type == QueryType.FACTUAL
    assert cloud_res.retrieval_status == RetrievalStatus.RETRIEVED
    assert cloud_res.has_sufficient_context is True
    assert cloud_res.explanation is None
    assert cloud_res.num_retrieved_chunks >= 1
    assert cloud_res.retrieved_chunks[0].document_name == "kubernetes_cluster_setup.txt"
    assert cloud_res.retrieved_chunks[0].domain == "cloud_devops"
    assert "etcd" in cloud_res.retrieved_chunks[0].text.lower()

    health_res = retrieval_agent.retrieve(
        query="How many healthy volunteers participate in Phase 1 clinical trial safety evaluations?",
        query_type=QueryType.FACTUAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert health_res.retrieval_status == RetrievalStatus.RETRIEVED
    assert health_res.has_sufficient_context is True
    assert health_res.num_retrieved_chunks >= 1
    assert health_res.retrieved_chunks[0].document_name == "clinical_trial_protocol.txt"
    assert health_res.retrieved_chunks[0].domain == "healthcare"


def test_procedural_queries_both_domains(retrieval_agent: RetrievalAgent):
    """Verify procedural queries retrieve workflow passages across both domains."""
    cloud_res = retrieval_agent.retrieve(
        query="What automated action occurs when a container image fails security vulnerability scan?",
        query_type=QueryType.PROCEDURAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert cloud_res.query_type == QueryType.PROCEDURAL
    assert cloud_res.retrieval_status == RetrievalStatus.RETRIEVED
    assert cloud_res.has_sufficient_context is True
    assert cloud_res.retrieved_chunks[0].document_name == "ci_cd_deployment_pipeline.docx"

    health_res = retrieval_agent.retrieve(
        query="What is the initial evaluation timeframe for ESI Level 2 Emergent triage patients?",
        query_type=QueryType.PROCEDURAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert health_res.query_type == QueryType.PROCEDURAL
    assert health_res.retrieval_status == RetrievalStatus.RETRIEVED
    assert health_res.has_sufficient_context is True
    assert health_res.retrieved_chunks[0].document_name == "hospital_patient_triage_guidelines.docx"


def test_comparative_queries_both_domains(retrieval_agent: RetrievalAgent):
    """Verify comparative queries retrieve grounded comparative passages across both domains."""
    cloud_res = retrieval_agent.retrieve(
        query="Compare the responsibilities of kubelet versus kube-proxy in Kubernetes worker nodes.",
        query_type=QueryType.COMPARATIVE,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert cloud_res.query_type == QueryType.COMPARATIVE
    assert cloud_res.retrieval_status == RetrievalStatus.RETRIEVED
    assert cloud_res.has_sufficient_context is True
    assert cloud_res.retrieved_chunks[0].document_name == "kubernetes_cluster_setup.txt"

    health_res = retrieval_agent.retrieve(
        query="Compare normal resting heart rate ranges for neonates versus adults.",
        query_type=QueryType.COMPARATIVE,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert health_res.query_type == QueryType.COMPARATIVE
    assert health_res.retrieval_status == RetrievalStatus.RETRIEVED
    assert health_res.has_sufficient_context is True
    assert health_res.retrieved_chunks[0].document_name == "vital_signs_reference_ranges.csv"


def test_unavailable_information_queries(retrieval_agent: RetrievalAgent):
    """Verify out-of-domain queries below threshold return unavailable status and explanation."""
    res = retrieval_agent.retrieve(
        query="What are the official rules and field positions of professional test cricket?",
        query_type=QueryType.FACTUAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert res.retrieval_status == RetrievalStatus.UNAVAILABLE
    assert res.has_sufficient_context is False
    assert res.num_retrieved_chunks == 0
    assert res.retrieved_chunks == []
    assert res.relevance_scores == []
    assert res.source_metadata == []
    assert res.max_similarity_score < 0.35
    assert res.explanation is not None and "below the configured minimum relevance threshold" in res.explanation


# =====================================================================
# 2. Top-K Ranking, Threshold Filtering & Domain Filtering Tests
# =====================================================================

def test_top_k_ranking_and_strict_ordering(retrieval_agent: RetrievalAgent):
    """Verify Top-K limit is respected and results are strictly ordered by descending score."""
    res_k1 = retrieval_agent.retrieve(
        query="Kubernetes cluster networking and etcd control plane",
        query_type=QueryType.FACTUAL,
        top_k=1,
        similarity_threshold=0.10,
    )
    assert res_k1.num_retrieved_chunks == 1
    assert len(res_k1.retrieved_chunks) == 1
    assert len(res_k1.relevance_scores) == 1
    assert len(res_k1.source_metadata) == 1
    assert res_k1.retrieved_chunks[0].rank == 1

    res_k4 = retrieval_agent.retrieve(
        query="Kubernetes cluster networking and etcd control plane",
        query_type=QueryType.FACTUAL,
        top_k=4,
        similarity_threshold=0.10,
    )
    assert 1 < res_k4.num_retrieved_chunks <= 4
    assert res_k4.num_retrieved_chunks == len(res_k4.retrieved_chunks)
    assert res_k4.relevance_scores == [c.similarity_score for c in res_k4.retrieved_chunks]
    assert res_k4.relevance_scores == sorted(res_k4.relevance_scores, reverse=True)
    assert [c.rank for c in res_k4.retrieved_chunks] == list(range(1, res_k4.num_retrieved_chunks + 1))


def test_relevance_threshold_filtering(retrieval_agent: RetrievalAgent):
    """Verify configurable minimum relevance threshold filters out low-scoring chunks."""
    # Permissive threshold returns results
    res_low = retrieval_agent.retrieve(
        query="What encryption protocol is required for zero trust network security policy?",
        query_type=QueryType.FACTUAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert res_low.has_sufficient_context is True
    assert all(score >= 0.35 for score in res_low.relevance_scores)

    # Very high threshold rejects all chunks cleanly
    res_strict = retrieval_agent.retrieve(
        query="What encryption protocol is required for zero trust network security policy?",
        query_type=QueryType.FACTUAL,
        top_k=5,
        similarity_threshold=0.98,
    )
    assert res_strict.has_sufficient_context is False
    assert res_strict.retrieval_status == RetrievalStatus.UNAVAILABLE
    assert res_strict.num_retrieved_chunks == 0
    assert res_strict.explanation is not None
    assert "0.98" in res_strict.explanation


def test_domain_filtering(retrieval_agent: RetrievalAgent):
    """Verify explicit domain filtering isolates Cloud/DevOps and Healthcare documents."""
    cloud_only = retrieval_agent.retrieve(
        query="security policy and monitoring thresholds",
        query_type=QueryType.FACTUAL,
        domain="cloud_devops",
        top_k=5,
        similarity_threshold=0.20,
    )
    assert cloud_only.domain_filter == "cloud_devops"
    assert cloud_only.num_retrieved_chunks >= 1
    assert all(m.domain == "cloud_devops" for m in cloud_only.source_metadata)

    health_only = retrieval_agent.retrieve(
        query="vital signs and pediatric safety guidelines",
        query_type=QueryType.FACTUAL,
        domain="healthcare",
        top_k=5,
        similarity_threshold=0.20,
    )
    assert health_only.domain_filter == "healthcare"
    assert health_only.num_retrieved_chunks >= 1
    assert all(m.domain == "healthcare" for m in health_only.source_metadata)


# =====================================================================
# 3. Metadata Preservation Tests
# =====================================================================

def test_metadata_preservation_including_page_and_section(tmp_path):
    """Verify document ID, document name, chunk ID, page number, section, and similarity score are preserved."""
    db_file = tmp_path / "metadata_test.sqlite"
    init_db(str(db_file))

    pipe = IngestionPipeline(db_path=str(db_file))
    with open(SAMPLE_DIR / "cloud_devops" / "network_security_policy.pdf", "rb") as f:
        ingest_res = pipe.process_file("network_security_policy.pdf", f.read(), domain="cloud_devops")

    # Enrich stored chunk metadata_json with explicit page_number and section to test extraction
    conn = get_connection(str(db_file))
    try:
        rows = conn.execute("SELECT id, metadata_json FROM chunks WHERE document_id = ?", (ingest_res.document_id,)).fetchall()
        for r in rows:
            meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
            meta["page_number"] = 2
            meta["section"] = "Zero Trust Transport Security"
            conn.execute("UPDATE chunks SET metadata_json = ? WHERE id = ?", (json.dumps(meta), r["id"]))
        conn.commit()
    finally:
        conn.close()

    agent = RetrievalAgent(db_path=str(db_file))
    res = agent.retrieve(
        query="What encryption protocol is required under zero trust network security policy?",
        query_type=QueryType.FACTUAL,
        top_k=3,
        similarity_threshold=0.30,
    )

    assert res.has_sufficient_context is True
    assert res.num_retrieved_chunks >= 1

    meta_entry = res.source_metadata[0]
    passage = res.retrieved_chunks[0]

    assert meta_entry.document_id == ingest_res.document_id
    assert meta_entry.document_name == "network_security_policy.pdf"
    assert meta_entry.chunk_id.startswith("chk_")
    assert meta_entry.page_number == 2
    assert meta_entry.section == "Zero Trust Transport Security"
    assert meta_entry.similarity_score == passage.similarity_score
    assert meta_entry.extra_metadata.get("format") == "pdf"
    assert passage.page_number == 2
    assert passage.section == "Zero Trust Transport Security"


# =====================================================================
# 4. Empty Corpus, Ambiguous Routing & Invalid Input Tests
# =====================================================================

def test_empty_corpus_handling(tmp_path):
    """Verify retrieval against an empty SQLite database returns empty_corpus safely."""
    empty_db = tmp_path / "empty_m22.sqlite"
    init_db(str(empty_db))
    agent = RetrievalAgent(db_path=str(empty_db))

    res = agent.retrieve(
        query="What is the role of etcd in Kubernetes?",
        query_type=QueryType.FACTUAL,
        top_k=5,
        similarity_threshold=0.35,
    )
    assert res.retrieval_status == RetrievalStatus.EMPTY_CORPUS
    assert res.has_sufficient_context is False
    assert res.num_retrieved_chunks == 0
    assert res.total_indexed_chunks == 0
    assert res.explanation is not None and "no indexed documents" in res.explanation.lower()


def test_invalid_inputs_handled_safely(retrieval_agent: RetrievalAgent):
    """Verify empty, whitespace, non-string, oversized, and out-of-range inputs degrade cleanly."""
    for bad_q in ["", "   ", None, 12345, ["etcd"]]:
        res = retrieval_agent.retrieve(query=bad_q, query_type=QueryType.FACTUAL)
        assert res.retrieval_status == RetrievalStatus.INVALID_QUERY
        assert res.has_sufficient_context is False
        assert res.num_retrieved_chunks == 0
        assert res.explanation is not None

    # Oversized query
    res_long = retrieval_agent.retrieve(query="kubernetes " * 120, query_type=QueryType.FACTUAL)
    assert res_long.retrieval_status == RetrievalStatus.INVALID_QUERY
    assert "exceeds maximum allowed length" in res_long.explanation.lower()

    # Invalid query_type
    res_bad_type = retrieval_agent.retrieve(query="What is etcd?", query_type="unknown_type")
    assert res_bad_type.retrieval_status == RetrievalStatus.INVALID_QUERY
    assert "invalid query_type" in res_bad_type.explanation.lower()

    # Invalid top_k
    res_bad_k = retrieval_agent.retrieve(query="What is etcd?", top_k=0)
    assert res_bad_k.retrieval_status == RetrievalStatus.INVALID_QUERY
    assert "invalid top_k" in res_bad_k.explanation.lower()

    # Invalid similarity_threshold
    res_bad_thresh = retrieval_agent.retrieve(query="What is etcd?", similarity_threshold=1.5)
    assert res_bad_thresh.retrieval_status == RetrievalStatus.INVALID_QUERY
    assert "invalid similarity_threshold" in res_bad_thresh.explanation.lower()


def test_ambiguous_query_short_circuits_retrieval(retrieval_agent: RetrievalAgent):
    """Verify ambiguous queries are not retrieved and are marked clarification_required."""
    res = retrieval_agent.retrieve(
        query="cluster update?",
        query_type=QueryType.AMBIGUOUS,
        routing_target=RoutingTarget.CLARIFICATION_SYSTEM,
    )
    assert res.retrieval_status == RetrievalStatus.CLARIFICATION_REQUIRED
    assert res.has_sufficient_context is False
    assert res.num_retrieved_chunks == 0
    assert res.explanation is not None and "clarification" in res.explanation.lower()


# =====================================================================
# 5. M2.1 -> M2.2 Integration Tests
# =====================================================================

def test_integration_with_m21_query_understanding(
    qua_agent: QueryUnderstandingAgent,
    retrieval_agent: RetrievalAgent,
):
    """Verify seamless handoff from M2.1 QueryUnderstandingResult to M2.2 RetrievalAgent."""
    # Factual (Cloud)
    u_fact = qua_agent.understand_query("What is the role of etcd in Kubernetes cluster architecture?")
    r_fact = retrieval_agent.retrieve_from_understanding(u_fact, top_k=3, similarity_threshold=0.35)
    assert u_fact.query_type == QueryType.FACTUAL
    assert r_fact.query_type == QueryType.FACTUAL
    assert r_fact.classification_confidence == u_fact.confidence_score
    assert r_fact.retrieval_status == RetrievalStatus.RETRIEVED
    assert r_fact.retrieved_chunks[0].document_name == "kubernetes_cluster_setup.txt"

    # Procedural (Healthcare)
    u_proc = qua_agent.understand_query(
        "What is the step-by-step triage protocol for an ESI Level 2 emergent patient?"
    )
    r_proc = retrieval_agent.retrieve_from_understanding(u_proc, top_k=3, similarity_threshold=0.35)
    assert u_proc.query_type == QueryType.PROCEDURAL
    assert r_proc.query_type == QueryType.PROCEDURAL
    assert r_proc.retrieval_status == RetrievalStatus.RETRIEVED
    assert r_proc.retrieved_chunks[0].document_name == "hospital_patient_triage_guidelines.docx"

    # Comparative (Healthcare)
    u_comp = qua_agent.understand_query(
        "Compare normal resting heart rate ranges for neonates versus adults."
    )
    r_comp = retrieval_agent.retrieve_from_understanding(u_comp, top_k=3, similarity_threshold=0.35)
    assert u_comp.query_type == QueryType.COMPARATIVE
    assert r_comp.query_type == QueryType.COMPARATIVE
    assert r_comp.retrieval_status == RetrievalStatus.RETRIEVED
    assert r_comp.retrieved_chunks[0].document_name == "vital_signs_reference_ranges.csv"

    # Ambiguous (Cloud) -> Safely deferred to Milestone 3 clarification
    u_amb = qua_agent.understand_query("cluster update?")
    r_amb = retrieval_agent.retrieve_from_understanding(u_amb, top_k=3, similarity_threshold=0.35)
    assert u_amb.query_type == QueryType.AMBIGUOUS
    assert r_amb.retrieval_status == RetrievalStatus.CLARIFICATION_REQUIRED
    assert r_amb.has_sufficient_context is False
    assert r_amb.num_retrieved_chunks == 0


# =====================================================================
# 6. FastAPI Endpoint Handler & OpenAPI Registration Tests
# =====================================================================

def test_api_handler_valid_and_unavailable(indexed_kb_db: str, monkeypatch):
    """Verify POST /api/agents/retrieve handler returns structured responses."""
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", indexed_kb_db)

    req_valid = RetrievalAgentRequest(
        query="What is the role of etcd in Kubernetes cluster architecture?",
        query_type=QueryType.FACTUAL,
        top_k=3,
        similarity_threshold=0.35,
    )
    res_valid = handle_agent_retrieval(req_valid)
    assert res_valid.retrieval_status == RetrievalStatus.RETRIEVED
    assert res_valid.has_sufficient_context is True
    assert res_valid.num_retrieved_chunks >= 1
    assert res_valid.retrieved_chunks[0].document_name == "kubernetes_cluster_setup.txt"

    req_unavail = RetrievalAgentRequest(
        query="How do you bake sourdough bread with a cast iron Dutch oven?",
        query_type=QueryType.PROCEDURAL,
        top_k=3,
        similarity_threshold=0.35,
    )
    res_unavail = handle_agent_retrieval(req_unavail)
    assert res_unavail.retrieval_status == RetrievalStatus.UNAVAILABLE
    assert res_unavail.has_sufficient_context is False
    assert res_unavail.num_retrieved_chunks == 0
    assert res_unavail.explanation is not None


def test_api_handler_rejects_empty_query(indexed_kb_db: str, monkeypatch):
    """Verify POST /api/agents/retrieve raises HTTP 400 on empty/whitespace query."""
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", indexed_kb_db)

    req_empty = RetrievalAgentRequest(query="   ", query_type=QueryType.FACTUAL)
    with pytest.raises(HTTPException) as exc_info:
        handle_agent_retrieval(req_empty)
    assert exc_info.value.status_code == 400


def test_openapi_registers_retrieval_agent_endpoint():
    """Verify /api/agents/retrieve is exposed in FastAPI OpenAPI schema."""
    schema = app.openapi()
    assert "/api/agents/retrieve" in schema["paths"]
    assert "post" in schema["paths"]["/api/agents/retrieve"]
