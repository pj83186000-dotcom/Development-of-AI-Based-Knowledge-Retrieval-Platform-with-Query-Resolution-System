"""Focused end-to-end and failure tests for Milestone 2.4 Orchestration Layer.

Covers:
1. Factual, Procedural, and Comparative end-to-end flows across Cloud & DevOps and Healthcare.
2. Ambiguous query short-circuiting (verifies Retrieval & Generation are not called).
3. No relevant retrieval results (out-of-domain & empty corpus) and low-confidence retrieval.
4. Classification failure, Retrieval failure, and Generation failure without leaking stack traces.
5. Invalid input handling (orchestrator direct calls and FastAPI HTTP 400).
6. Standardized response structure and end-to-end citation/metadata preservation.
7. Singleton instance reuse and FastAPI/Swagger OpenAPI endpoint registration.
"""

import json
from pathlib import Path
from typing import List
import pytest
from fastapi import HTTPException

from backend.app.agents.orchestrator import (
    OrchestrationRequest,
    OrchestrationResponse,
    QueryResolutionOrchestrator,
)
from backend.app.agents.query_understanding import QueryType, QueryUnderstandingAgent
from backend.app.agents.response_generation import (
    ConfidenceLevel,
    GenerationStatus,
    GroundednessStatus,
    ResponseGenerationAgent,
    ResponseGeneratorProvider,
)
from backend.app.agents.retrieval_agent import (
    RetrievalAgent,
    RetrievalStatus,
    RetrievedPassage,
)
from backend.app.api.orchestrator import get_orchestrator, handle_query_resolution
from backend.app.api.query_understanding import get_query_understanding_agent
from backend.app.api.response_generation import get_response_generation_agent
from backend.app.api.retrieval_agent import get_retrieval_agent
from backend.app.database.connection import get_connection, init_db
from backend.app.ingestion.embedder import encode_query
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.main import app

SAMPLE_DIR = Path("sample_documents")


@pytest.fixture(scope="module")
def indexed_kb_db(tmp_path_factory) -> str:
    """Ingest all 8 canonical sample documents once for M2.4 tests."""
    temp_dir = tmp_path_factory.mktemp("m24_orchestrator_db")
    db_file = temp_dir / "m24_knowledge_base.sqlite"
    init_db(str(db_file))

    pipe = IngestionPipeline(db_path=str(db_file))
    for fn in (
        "kubernetes_cluster_setup.txt",
        "ci_cd_deployment_pipeline.docx",
        "server_incident_metrics.csv",
        "network_security_policy.pdf",
    ):
        with open(SAMPLE_DIR / "cloud_devops" / fn, "rb") as f:
            pipe.process_file(fn, f.read(), domain="cloud_devops")

    for fn in (
        "clinical_trial_protocol.txt",
        "hospital_patient_triage_guidelines.docx",
        "vital_signs_reference_ranges.csv",
        "pediatric_vaccination_schedule.pdf",
    ):
        with open(SAMPLE_DIR / "healthcare" / fn, "rb") as f:
            pipe.process_file(fn, f.read(), domain="healthcare")

    return str(db_file)


@pytest.fixture(scope="module")
def orchestrator(indexed_kb_db: str) -> QueryResolutionOrchestrator:
    """Shared orchestrator instance reusing the cached QUA singleton."""
    return QueryResolutionOrchestrator(
        query_understanding_agent=get_query_understanding_agent(),
        retrieval_agent=RetrievalAgent(db_path=indexed_kb_db),
        response_generation_agent=ResponseGenerationAgent(),
    )


class _FailingProvider(ResponseGeneratorProvider):
    @property
    def provider_name(self) -> str:
        return "mock_failing_provider"

    def generate(self, prompt: str, query: str, query_type: QueryType, chunks: List[RetrievedPassage]) -> str:
        raise RuntimeError("SECRET_INTERNAL_TRACE_DETAIL")


# =====================================================================
# 1. End-to-End Factual, Procedural, Comparative (Both Domains)
# =====================================================================

@pytest.mark.parametrize(
    "query,expected_type,expected_doc,expected_domain",
    [
        (
            "What is the role of etcd in Kubernetes cluster architecture?",
            QueryType.FACTUAL,
            "kubernetes_cluster_setup.txt",
            "cloud_devops",
        ),
        (
            "How many healthy volunteers participate in Phase 1 clinical trial safety evaluations?",
            QueryType.FACTUAL,
            "clinical_trial_protocol.txt",
            "healthcare",
        ),
        (
            "What automated action occurs when a container image fails security vulnerability scan?",
            QueryType.PROCEDURAL,
            "ci_cd_deployment_pipeline.docx",
            "cloud_devops",
        ),
        (
            "What is the step-by-step triage protocol for an ESI Level 2 emergent patient?",
            QueryType.PROCEDURAL,
            "hospital_patient_triage_guidelines.docx",
            "healthcare",
        ),
        (
            "Compare the responsibilities of kubelet versus kube-proxy in Kubernetes worker nodes.",
            QueryType.COMPARATIVE,
            "kubernetes_cluster_setup.txt",
            "cloud_devops",
        ),
        (
            "Compare normal resting heart rate ranges for neonates versus adults.",
            QueryType.COMPARATIVE,
            "vital_signs_reference_ranges.csv",
            "healthcare",
        ),
    ],
)
def test_end_to_end_queries_both_domains(
    orchestrator: QueryResolutionOrchestrator,
    query: str,
    expected_type: QueryType,
    expected_doc: str,
    expected_domain: str,
):
    """Verify full M2.1 -> M2.2 -> M2.3 flow across all 3 non-ambiguous types and both domains."""
    res = orchestrator.resolve_query(query, top_k=3, similarity_threshold=0.35, log_to_db=False)

    assert isinstance(res, OrchestrationResponse)
    assert res.original_query == query
    assert res.query_classification is not None
    assert res.query_classification.query_type == expected_type
    assert res.clarification_required is False
    assert res.retrieval_status == RetrievalStatus.RETRIEVED
    assert res.num_retrieved_sources >= 1
    assert res.generation_status == GenerationStatus.ANSWERED
    assert res.groundedness_status == GroundednessStatus.GROUNDED
    assert res.has_sufficient_evidence is True
    assert res.generated_answer is not None and len(res.generated_answer) > 20
    assert res.confidence is not None and res.confidence.is_calibrated_probability is False
    assert res.error is None
    assert any(c.document_name == expected_doc and c.domain == expected_domain for c in res.citations)
    assert any(s.document_name == expected_doc for s in res.retrieved_sources)


# =====================================================================
# 2. Ambiguous Short-Circuit, Empty/No-Match & Low-Confidence Retrieval
# =====================================================================

def test_ambiguous_query_stops_pipeline_before_retrieval(monkeypatch):
    """Verify ambiguous queries return clarification_required without calling Retrieval or Generation."""
    called = {"retrieval": False, "generation": False}
    ra = RetrievalAgent()
    rga = ResponseGenerationAgent()

    def _fail_if_called_ra(*args, **kwargs):
        called["retrieval"] = True
        raise AssertionError("Retrieval should not be called for ambiguous queries")

    def _fail_if_called_rga(*args, **kwargs):
        called["generation"] = True
        raise AssertionError("Generation should not be called for ambiguous queries")

    monkeypatch.setattr(ra, "retrieve_from_understanding", _fail_if_called_ra)
    monkeypatch.setattr(rga, "generate_from_retrieval", _fail_if_called_rga)

    orch = QueryResolutionOrchestrator(
        query_understanding_agent=get_query_understanding_agent(),
        retrieval_agent=ra,
        response_generation_agent=rga,
    )
    res = orch.resolve_query("cluster update?", log_to_db=False)

    assert res.clarification_required is True
    assert res.generation_status == GenerationStatus.CLARIFICATION_REQUIRED
    assert res.retrieval_status == RetrievalStatus.CLARIFICATION_REQUIRED
    assert res.groundedness_status == GroundednessStatus.NOT_APPLICABLE
    assert res.has_sufficient_evidence is False
    assert res.generated_answer is None
    assert res.citations == []
    assert res.error is None
    assert called["retrieval"] is False
    assert called["generation"] is False


def test_no_relevant_retrieval_and_low_confidence(orchestrator: QueryResolutionOrchestrator, tmp_path):
    """Verify out-of-domain, low-confidence, and empty-corpus flows return safe unavailable responses."""
    # 1. Out-of-domain query
    res_ood = orchestrator.resolve_query(
        "What are the official rules and field positions of professional test cricket?",
        top_k=3,
        similarity_threshold=0.35,
        log_to_db=False,
    )
    assert res_ood.clarification_required is False
    assert res_ood.retrieval_status == RetrievalStatus.UNAVAILABLE
    assert res_ood.generation_status == GenerationStatus.UNAVAILABLE
    assert res_ood.groundedness_status == GroundednessStatus.INSUFFICIENT_EVIDENCE
    assert res_ood.has_sufficient_evidence is False
    assert res_ood.citations == []
    assert res_ood.confidence is not None and res_ood.confidence.level == ConfidenceLevel.LOW
    assert res_ood.error is None

    # 2. Low-confidence retrieval via strict threshold
    res_low = orchestrator.resolve_query(
        "What is the role of etcd in Kubernetes cluster architecture?",
        top_k=3,
        similarity_threshold=0.98,
        log_to_db=False,
    )
    assert res_low.retrieval_status == RetrievalStatus.UNAVAILABLE
    assert res_low.generation_status == GenerationStatus.UNAVAILABLE
    assert res_low.has_sufficient_evidence is False
    assert res_low.confidence is not None and res_low.confidence.level == ConfidenceLevel.LOW

    # 3. Empty corpus
    empty_db = tmp_path / "empty_m24.sqlite"
    init_db(str(empty_db))
    empty_orch = QueryResolutionOrchestrator(
        query_understanding_agent=get_query_understanding_agent(),
        retrieval_agent=RetrievalAgent(db_path=str(empty_db)),
    )
    res_empty = empty_orch.resolve_query("What is etcd in Kubernetes?", log_to_db=False)
    assert res_empty.retrieval_status == RetrievalStatus.EMPTY_CORPUS
    assert res_empty.generation_status == GenerationStatus.UNAVAILABLE
    assert res_empty.has_sufficient_evidence is False
    assert res_empty.error is None


# =====================================================================
# 3. Stage Failure Handling (No Stack Trace Leakage)
# =====================================================================

def test_classification_retrieval_and_generation_failures(indexed_kb_db: str, monkeypatch):
    """Verify stage failures return structured OrchestrationError without exposing internals."""
    # 1. Classification exception
    qua_bad = QueryUnderstandingAgent(use_embeddings=False)
    monkeypatch.setattr(
        qua_bad,
        "understand_query",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("SECRET_QUA_STACK")),
    )
    orch_q = QueryResolutionOrchestrator(
        query_understanding_agent=qua_bad,
        retrieval_agent=RetrievalAgent(db_path=indexed_kb_db),
    )
    res_q = orch_q.resolve_query("What is etcd?", log_to_db=False)
    assert res_q.error is not None
    assert res_q.error.stage == "query_understanding"
    assert res_q.error.code == "classification_failed"
    assert "SECRET_QUA_STACK" not in res_q.error.message

    # 2. Retrieval exception
    ra_bad = RetrievalAgent(db_path=indexed_kb_db)
    monkeypatch.setattr(
        ra_bad,
        "retrieve_from_understanding",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("SECRET_DB_TRACE")),
    )
    orch_r = QueryResolutionOrchestrator(
        query_understanding_agent=get_query_understanding_agent(),
        retrieval_agent=ra_bad,
    )
    res_r = orch_r.resolve_query("What is the role of etcd in Kubernetes?", log_to_db=False)
    assert res_r.error is not None
    assert res_r.error.stage == "retrieval"
    assert res_r.error.code == "retrieval_failed"
    assert "SECRET_DB_TRACE" not in res_r.error.message
    assert res_r.query_classification is not None

    # 3. Generation provider failure (returns GENERATION_ERROR from M2.3)
    orch_g = QueryResolutionOrchestrator(
        query_understanding_agent=get_query_understanding_agent(),
        retrieval_agent=RetrievalAgent(db_path=indexed_kb_db),
        response_generation_agent=ResponseGenerationAgent(provider=_FailingProvider()),
    )
    res_g = orch_g.resolve_query("What is the role of etcd in Kubernetes?", log_to_db=False)
    assert res_g.error is not None
    assert res_g.error.stage == "response_generation"
    assert res_g.error.code == "generation_failed"
    assert "SECRET_INTERNAL_TRACE_DETAIL" not in res_g.error.message
    assert res_g.num_retrieved_sources >= 1


# =====================================================================
# 4. Invalid Inputs, Citation/Metadata Preservation & API Integration
# =====================================================================

def test_invalid_inputs_handled_safely(orchestrator: QueryResolutionOrchestrator):
    """Verify invalid queries and parameter bounds return structured validation errors."""
    for bad_q in ["", "   ", None, 42]:
        res = orchestrator.resolve_query(bad_q, log_to_db=False)
        assert res.generation_status == GenerationStatus.INVALID_INPUT
        assert res.error is not None and res.error.stage == "validation"

    assert orchestrator.resolve_query("etcd " * 250, log_to_db=False).error.code == "invalid_input"
    assert orchestrator.resolve_query("What is etcd?", top_k=0, log_to_db=False).error.code == "invalid_input"
    assert orchestrator.resolve_query("What is etcd?", similarity_threshold=2.0, log_to_db=False).error.code == "invalid_input"


def test_citation_and_metadata_preservation_end_to_end(tmp_path):
    """Verify document ID, chunk ID, page number, section, and score survive full pipeline."""
    db_file = tmp_path / "meta_m24.sqlite"
    init_db(str(db_file))
    pipe = IngestionPipeline(db_path=str(db_file))
    with open(SAMPLE_DIR / "cloud_devops" / "network_security_policy.pdf", "rb") as f:
        ing = pipe.process_file("network_security_policy.pdf", f.read(), domain="cloud_devops")

    conn = get_connection(str(db_file))
    try:
        for row in conn.execute("SELECT id, metadata_json FROM chunks WHERE document_id = ?", (ing.document_id,)):
            meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            meta["page_number"] = 4
            meta["section"] = "Zero Trust Encryption Standards"
            conn.execute("UPDATE chunks SET metadata_json = ? WHERE id = ?", (json.dumps(meta), row["id"]))
        conn.commit()
    finally:
        conn.close()

    orch = QueryResolutionOrchestrator(
        query_understanding_agent=get_query_understanding_agent(),
        retrieval_agent=RetrievalAgent(db_path=str(db_file)),
    )
    res = orch.resolve_query(
        "What encryption protocol is required for zero trust network security policy?",
        top_k=2,
        similarity_threshold=0.30,
        log_to_db=False,
    )
    assert res.generation_status == GenerationStatus.ANSWERED
    assert res.retrieved_sources[0].document_id == ing.document_id
    assert res.retrieved_sources[0].page_number == 4
    assert res.retrieved_sources[0].section == "Zero Trust Encryption Standards"
    assert res.citations[0].document_id == ing.document_id
    assert res.citations[0].chunk_id == res.retrieved_sources[0].chunk_id
    assert res.citations[0].page_number == 4
    assert res.citations[0].section == "Zero Trust Encryption Standards"
    assert res.citations[0].relevance_score == res.retrieved_sources[0].similarity_score


def test_api_handler_singleton_and_openapi(indexed_kb_db: str, monkeypatch):
    """Verify POST /api/query/resolve handler, singleton reuse, HTTP 400, and Swagger schema."""
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", indexed_kb_db)

    # Singleton reuse check across all three agents (avoids reloading MiniLM or anchor vectors)
    assert get_orchestrator() is get_orchestrator()
    assert get_orchestrator().qua is get_query_understanding_agent()
    assert get_orchestrator().ra is get_retrieval_agent()
    assert get_orchestrator().rga is get_response_generation_agent()

    # Verify shared query-embedding LRU cache avoids duplicate encoding between M2.1 and M2.2
    encode_query.cache_clear()
    req = OrchestrationRequest(
        query="What is the role of etcd in Kubernetes cluster architecture?",
        top_k=3,
        similarity_threshold=0.35,
        log_to_db=False,
    )
    res = handle_query_resolution(req)
    cache_stats = encode_query.cache_info()
    assert cache_stats.misses == 1
    assert cache_stats.hits >= 1
    assert res.generation_status == GenerationStatus.ANSWERED
    assert res.has_sufficient_evidence is True
    assert res.error is None

    # Empty query -> HTTP 400
    with pytest.raises(HTTPException) as exc_info:
        handle_query_resolution(OrchestrationRequest(query="   "))
    assert exc_info.value.status_code == 400

    # OpenAPI / Swagger registration check
    schema = app.openapi()
    assert "/api/query/resolve" in schema["paths"]
    assert "post" in schema["paths"]["/api/query/resolve"]
