"""Unit and integration tests for Milestone 2.3 Response Generation Agent (RGA).

Validates against actual indexed sample documents (Cloud & DevOps and Healthcare)
plus deterministic mock providers where appropriate:
1. Factual, Procedural, and Comparative grounded answers across both domains.
2. Unsupported/unavailable queries and empty retrieval results.
3. Low-confidence retrieval results below minimum evidence threshold.
4. Source attribution correctness (document_name, document_id, chunk_id, page/section, relevance_score).
5. Groundedness & unsupported-claim / fabricated-citation prevention (via deterministic mock providers).
6. Transparent application-level confidence indicator (high, medium, low tiers; non-calibrated flag).
7. Prompt design verification.
8. Invalid inputs, ambiguous query boundary, and provider failure fallback.
9. FastAPI endpoint handler and OpenAPI registration.
"""

from pathlib import Path
from typing import List
import pytest
from fastapi import HTTPException

from backend.app.agents.query_understanding import QueryType, QueryUnderstandingAgent
from backend.app.agents.retrieval_agent import (
    RetrievalAgent,
    RetrievalStatus,
    RetrievedPassage,
    SourceMetadata,
)
from backend.app.agents.response_generation import (
    ConfidenceLevel,
    GenerationStatus,
    GroundednessStatus,
    ResponseGenerationAgent,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
    ResponseGeneratorProvider,
)
from backend.app.api.response_generation import handle_response_generation
from backend.app.database.connection import init_db
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.main import app

SAMPLE_DIR = Path("sample_documents")


@pytest.fixture(scope="module")
def indexed_kb_db(tmp_path_factory) -> str:
    """Ingest all 8 canonical Cloud/DevOps and Healthcare sample documents into an isolated SQLite DB."""
    temp_dir = tmp_path_factory.mktemp("m23_response_gen_db")
    db_file = temp_dir / "m23_knowledge_base.sqlite"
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
    return RetrievalAgent(db_path=indexed_kb_db)


@pytest.fixture(scope="module")
def qua_agent() -> QueryUnderstandingAgent:
    return QueryUnderstandingAgent(use_embeddings=True)


@pytest.fixture(scope="module")
def rga_agent() -> ResponseGenerationAgent:
    return ResponseGenerationAgent()


# --- Deterministic Mock Providers for Groundedness / Failure Tests ---

class MockHallucinatingProvider(ResponseGeneratorProvider):
    """Simulates a misbehaving LLM inventing completely unsupported external facts."""

    @property
    def provider_name(self) -> str:
        return "mock_hallucinating_llm"

    def generate(self, prompt: str, query: str, query_type: QueryType, chunks: List[RetrievedPassage]) -> str:
        return (
            "Mars colonization telescopes require quantum propulsion fuel mixtures invented in 2099 "
            "using violet titanium crystals."
        )


class MockFabricatedCitationProvider(ResponseGeneratorProvider):
    """Simulates an LLM outputting a citation that does not exist in retrieved chunks."""

    @property
    def provider_name(self) -> str:
        return "mock_fabricated_citation_llm"

    def generate(self, prompt: str, query: str, query_type: QueryType, chunks: List[RetrievedPassage]) -> str:
        snippet = chunks[0].text[:120]
        return f"{snippet} [Doc: non_existent_handbook.pdf, Chunk: 99]"


class MockValidGroundedProvider(ResponseGeneratorProvider):
    """Simulates a compliant pluggable LLM strictly using retrieved context and valid citations."""

    @property
    def provider_name(self) -> str:
        return "mock_valid_grounded_llm"

    def generate(self, prompt: str, query: str, query_type: QueryType, chunks: List[RetrievedPassage]) -> str:
        top = chunks[0]
        return (
            f"According to the retrieved documentation, {top.text.strip()} "
            f"[Doc: {top.document_name}, Chunk: {top.chunk_index}]"
        )


class MockFailingProvider(ResponseGeneratorProvider):
    """Simulates a generation backend failure."""

    @property
    def provider_name(self) -> str:
        return "mock_failing_llm"

    def generate(self, prompt: str, query: str, query_type: QueryType, chunks: List[RetrievedPassage]) -> str:
        raise RuntimeError("Simulated LLM timeout error")


# =====================================================================
# 1. Factual, Procedural, and Comparative Answers (Both Domains)
# =====================================================================

def test_factual_answers_both_domains(
    qua_agent: QueryUnderstandingAgent,
    retrieval_agent: RetrievalAgent,
    rga_agent: ResponseGenerationAgent,
):
    """Verify factual answers are grounded and cited in Cloud & DevOps and Healthcare."""
    # Cloud & DevOps
    u_cloud = qua_agent.understand_query("What is the role of etcd in Kubernetes cluster architecture?")
    ret_cloud = retrieval_agent.retrieve_from_understanding(u_cloud, top_k=3, similarity_threshold=0.35)
    gen_cloud = rga_agent.generate_from_retrieval(ret_cloud)

    assert isinstance(gen_cloud, ResponseGenerationResponse)
    assert gen_cloud.original_query == u_cloud.original_query
    assert gen_cloud.query_type == QueryType.FACTUAL
    assert gen_cloud.generation_status == GenerationStatus.ANSWERED
    assert gen_cloud.groundedness_status == GroundednessStatus.GROUNDED
    assert gen_cloud.has_sufficient_evidence is True
    assert gen_cloud.unavailable_message is None
    assert "etcd" in gen_cloud.generated_answer.lower()
    assert "kubernetes_cluster_setup.txt" in gen_cloud.generated_answer
    assert len(gen_cloud.citations) >= 1
    assert gen_cloud.citations[0].document_name == "kubernetes_cluster_setup.txt"

    # Healthcare
    u_health = qua_agent.understand_query(
        "How many healthy volunteers participate in Phase 1 clinical trial safety evaluations?"
    )
    ret_health = retrieval_agent.retrieve_from_understanding(u_health, top_k=3, similarity_threshold=0.35)
    gen_health = rga_agent.generate_from_retrieval(ret_health)

    assert gen_health.generation_status == GenerationStatus.ANSWERED
    assert gen_health.groundedness_status == GroundednessStatus.GROUNDED
    assert gen_health.has_sufficient_evidence is True
    assert any(c.document_name == "clinical_trial_protocol.txt" for c in gen_health.citations)


def test_procedural_answers_both_domains(
    qua_agent: QueryUnderstandingAgent,
    retrieval_agent: RetrievalAgent,
    rga_agent: ResponseGenerationAgent,
):
    """Verify procedural queries produce ordered step-style grounded responses in both domains."""
    # Cloud & DevOps
    u_cloud = qua_agent.understand_query(
        "What automated action occurs when a container image fails security vulnerability scan?"
    )
    ret_cloud = retrieval_agent.retrieve_from_understanding(u_cloud, top_k=3, similarity_threshold=0.35)
    gen_cloud = rga_agent.generate_from_retrieval(ret_cloud)

    assert gen_cloud.query_type == QueryType.PROCEDURAL
    assert gen_cloud.generation_status == GenerationStatus.ANSWERED
    assert gen_cloud.groundedness_status == GroundednessStatus.GROUNDED
    assert gen_cloud.has_sufficient_evidence is True
    assert "1." in gen_cloud.generated_answer
    assert any(c.document_name == "ci_cd_deployment_pipeline.docx" for c in gen_cloud.citations)

    # Healthcare
    u_health = qua_agent.understand_query(
        "What is the step-by-step triage protocol for an ESI Level 2 emergent patient?"
    )
    ret_health = retrieval_agent.retrieve_from_understanding(u_health, top_k=3, similarity_threshold=0.35)
    gen_health = rga_agent.generate_from_retrieval(ret_health)

    assert gen_health.query_type == QueryType.PROCEDURAL
    assert gen_health.generation_status == GenerationStatus.ANSWERED
    assert gen_health.has_sufficient_evidence is True
    assert "1." in gen_health.generated_answer
    assert any(c.document_name == "hospital_patient_triage_guidelines.docx" for c in gen_health.citations)


def test_comparative_answers_both_domains(
    qua_agent: QueryUnderstandingAgent,
    retrieval_agent: RetrievalAgent,
    rga_agent: ResponseGenerationAgent,
):
    """Verify comparative queries synthesize grounded comparison points across both domains."""
    # Cloud & DevOps
    u_cloud = qua_agent.understand_query(
        "Compare the responsibilities of kubelet versus kube-proxy in Kubernetes worker nodes."
    )
    ret_cloud = retrieval_agent.retrieve_from_understanding(u_cloud, top_k=4, similarity_threshold=0.35)
    gen_cloud = rga_agent.generate_from_retrieval(ret_cloud)

    assert gen_cloud.query_type == QueryType.COMPARATIVE
    assert gen_cloud.generation_status == GenerationStatus.ANSWERED
    assert gen_cloud.groundedness_status == GroundednessStatus.GROUNDED
    assert gen_cloud.has_sufficient_evidence is True
    assert any(c.document_name == "kubernetes_cluster_setup.txt" for c in gen_cloud.citations)

    # Healthcare
    u_health = qua_agent.understand_query(
        "Compare normal resting heart rate ranges for neonates versus adults."
    )
    ret_health = retrieval_agent.retrieve_from_understanding(u_health, top_k=4, similarity_threshold=0.35)
    gen_health = rga_agent.generate_from_retrieval(ret_health)

    assert gen_health.query_type == QueryType.COMPARATIVE
    assert gen_health.generation_status == GenerationStatus.ANSWERED
    assert gen_health.has_sufficient_evidence is True
    assert any(c.document_name == "vital_signs_reference_ranges.csv" for c in gen_health.citations)


# =====================================================================
# 2. Unsupported, Empty & Low-Confidence Retrieval Handling
# =====================================================================

def test_unsupported_unavailable_query_handling(
    qua_agent: QueryUnderstandingAgent,
    retrieval_agent: RetrievalAgent,
    rga_agent: ResponseGenerationAgent,
):
    """Verify unavailable queries from M2.2 produce explicit refusal with zero citations."""
    u = qua_agent.understand_query("What are the official rules and field positions of professional test cricket?")
    ret = retrieval_agent.retrieve_from_understanding(u, top_k=3, similarity_threshold=0.35)
    gen = rga_agent.generate_from_retrieval(ret)

    assert ret.retrieval_status == RetrievalStatus.UNAVAILABLE
    assert gen.generation_status == GenerationStatus.UNAVAILABLE
    assert gen.groundedness_status == GroundednessStatus.INSUFFICIENT_EVIDENCE
    assert gen.has_sufficient_evidence is False
    assert gen.citations == []
    assert gen.confidence.level == ConfidenceLevel.LOW
    assert gen.confidence.is_calibrated_probability is False
    assert gen.unavailable_message is not None and len(gen.unavailable_message) > 20


def test_empty_retrieval_results(rga_agent: ResponseGenerationAgent):
    """Verify empty retrieved_chunks list is handled cleanly without hallucination."""
    gen = rga_agent.generate_response(
        query="What is the default API server port?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[],
        relevance_scores=[],
        source_metadata=[],
    )
    assert gen.generation_status == GenerationStatus.UNAVAILABLE
    assert gen.groundedness_status == GroundednessStatus.INSUFFICIENT_EVIDENCE
    assert gen.has_sufficient_evidence is False
    assert gen.citations == []
    assert gen.confidence.level == ConfidenceLevel.LOW
    assert gen.confidence.score == 0.0
    assert gen.unavailable_message is not None


def test_low_confidence_retrieval_results_rejected(rga_agent: ResponseGenerationAgent):
    """Verify chunks below min_relevance_threshold are rejected as insufficient evidence."""
    weak_chunk = RetrievedPassage(
        chunk_id="chk_weak_001",
        document_id="doc_weak_001",
        document_name="kubernetes_cluster_setup.txt",
        domain="cloud_devops",
        chunk_index=0,
        rank=1,
        text="Kubernetes manages containerized workloads across worker nodes.",
        similarity_score=0.22,
    )
    gen = rga_agent.generate_response(
        query="How do I bake sourdough bread?",
        query_type=QueryType.PROCEDURAL,
        retrieved_chunks=[weak_chunk],
        relevance_scores=[0.22],
        min_relevance_threshold=0.35,
    )
    assert gen.generation_status == GenerationStatus.UNAVAILABLE
    assert gen.groundedness_status == GroundednessStatus.INSUFFICIENT_EVIDENCE
    assert gen.has_sufficient_evidence is False
    assert gen.citations == []
    assert gen.confidence.level == ConfidenceLevel.LOW
    assert "0.35" in gen.unavailable_message


# =====================================================================
# 3. Source Attribution & Groundedness Verification
# =====================================================================

def test_source_attribution_exact_metadata_mapping(rga_agent: ResponseGenerationAgent):
    """Verify every citation maps strictly to actual retrieved chunks including page/section."""
    chunk = RetrievedPassage(
        chunk_id="chk_attr_01",
        document_id="doc_attr_01",
        document_name="network_security_policy.pdf",
        domain="cloud_devops",
        chunk_index=1,
        rank=1,
        text="All inter-service traffic under the zero trust policy must use mutual TLS 1.3 encryption.",
        similarity_score=0.79,
        page_number=3,
        section="Zero Trust Transport Layer",
    )
    meta = SourceMetadata(
        document_id="doc_attr_01",
        document_name="network_security_policy.pdf",
        chunk_id="chk_attr_01",
        chunk_index=1,
        domain="cloud_devops",
        page_number=3,
        section="Zero Trust Transport Layer",
        similarity_score=0.79,
    )
    gen = rga_agent.generate_response(
        query="What encryption is required by the zero trust network security policy?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
        relevance_scores=[0.79],
        source_metadata=[meta],
    )
    assert gen.generation_status == GenerationStatus.ANSWERED
    assert len(gen.citations) == 1
    cit = gen.citations[0]
    assert cit.document_name == "network_security_policy.pdf"
    assert cit.document_id == "doc_attr_01"
    assert cit.chunk_id == "chk_attr_01"
    assert cit.chunk_index == 1
    assert cit.page_number == 3
    assert cit.section == "Zero Trust Transport Layer"
    assert cit.relevance_score == 0.79
    assert "Page: 3" in gen.generated_answer
    assert "Section: Zero Trust Transport Layer" in gen.generated_answer


def test_groundedness_blocks_unsupported_claims_and_fabricated_citations():
    """Verify post-generation guard blocks hallucinated content and fabricated citations."""
    chunk = RetrievedPassage(
        chunk_id="chk_guard_01",
        document_id="doc_guard_01",
        document_name="kubernetes_cluster_setup.txt",
        domain="cloud_devops",
        chunk_index=2,
        rank=1,
        text="etcd is a consistent and highly-available key-value store used for all Kubernetes cluster state data.",
        similarity_score=0.81,
    )

    # 1. Hallucinating provider -> blocked
    hallucinating_agent = ResponseGenerationAgent(provider=MockHallucinatingProvider())
    res_hal = hallucinating_agent.generate_response(
        query="What is etcd?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
    )
    assert res_hal.groundedness_status == GroundednessStatus.UNSUPPORTED_BLOCKED
    assert res_hal.generation_status == GenerationStatus.UNAVAILABLE
    assert res_hal.has_sufficient_evidence is False
    assert res_hal.citations == []
    assert res_hal.confidence.level == ConfidenceLevel.LOW

    # 2. Fabricated citation provider -> blocked
    fab_cit_agent = ResponseGenerationAgent(provider=MockFabricatedCitationProvider())
    res_fab = fab_cit_agent.generate_response(
        query="What is etcd?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
    )
    assert res_fab.groundedness_status == GroundednessStatus.UNSUPPORTED_BLOCKED
    assert res_fab.generation_status == GenerationStatus.UNAVAILABLE
    assert res_fab.has_sufficient_evidence is False
    assert "fabricated citation" in res_fab.unavailable_message.lower()

    # 3. Compliant pluggable provider -> passes cleanly
    valid_agent = ResponseGenerationAgent(provider=MockValidGroundedProvider())
    res_ok = valid_agent.generate_response(
        query="What is etcd?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
    )
    assert res_ok.groundedness_status == GroundednessStatus.GROUNDED
    assert res_ok.generation_status == GenerationStatus.ANSWERED
    assert res_ok.has_sufficient_evidence is True
    assert res_ok.provider_name == "mock_valid_grounded_llm"
    assert len(res_ok.citations) == 1


# =====================================================================
# 4. Confidence Indicator & Prompt Design Tests
# =====================================================================

def test_confidence_indicator_tiers_high_medium_low(rga_agent: ResponseGenerationAgent):
    """Verify high, medium, and low confidence tiers and transparent non-calibrated metadata."""
    high_chunks = [
        RetrievedPassage(
            chunk_id="chk_h1", document_id="doc_1", document_name="kubernetes_cluster_setup.txt",
            domain="cloud_devops", chunk_index=0, rank=1,
            text="etcd is the consistent key-value store for Kubernetes cluster state data.",
            similarity_score=0.84,
        ),
        RetrievedPassage(
            chunk_id="chk_h2", document_id="doc_1", document_name="kubernetes_cluster_setup.txt",
            domain="cloud_devops", chunk_index=1, rank=2,
            text="Kubernetes control plane components communicate with etcd via kube-apiserver.",
            similarity_score=0.72,
        ),
        RetrievedPassage(
            chunk_id="chk_h3", document_id="doc_1", document_name="kubernetes_cluster_setup.txt",
            domain="cloud_devops", chunk_index=2, rank=3,
            text="etcd snapshots back up the Kubernetes cluster architecture state.",
            similarity_score=0.68,
        ),
    ]
    c_high = rga_agent.calculate_confidence(
        query="What is the role of etcd in Kubernetes cluster architecture?",
        supporting_chunks=high_chunks,
        has_sufficient_evidence=True,
    )
    assert c_high.level == ConfidenceLevel.HIGH
    assert c_high.score >= 0.65
    assert c_high.is_calibrated_probability is False
    assert "not a calibrated probability" in c_high.explanation.lower()

    med_chunk = [
        RetrievedPassage(
            chunk_id="chk_m1", document_id="doc_2", document_name="ci_cd_deployment_pipeline.docx",
            domain="cloud_devops", chunk_index=0, rank=1,
            text="Container images are scanned during the continuous integration build stage.",
            similarity_score=0.50,
        )
    ]
    c_med = rga_agent.calculate_confidence(
        query="How are container images scanned?",
        supporting_chunks=med_chunk,
        has_sufficient_evidence=True,
    )
    assert c_med.level == ConfidenceLevel.MEDIUM
    assert 0.45 <= c_med.score < 0.65
    assert c_med.is_calibrated_probability is False

    low_chunk = [
        RetrievedPassage(
            chunk_id="chk_l1", document_id="doc_3", document_name="server_incident_metrics.csv",
            domain="cloud_devops", chunk_index=0, rank=1,
            text="Incident records track mean time to recovery on production nodes.",
            similarity_score=0.36,
        )
    ]
    c_low = rga_agent.calculate_confidence(
        query="What is the exact firewall rule syntax?",
        supporting_chunks=low_chunk,
        has_sufficient_evidence=True,
    )
    assert c_low.level == ConfidenceLevel.LOW
    assert c_low.score < 0.45
    assert c_low.is_calibrated_probability is False


def test_grounded_prompt_construction(rga_agent: ResponseGenerationAgent):
    """Verify build_prompt includes grounding constraints, task style, context, and query."""
    chunk = RetrievedPassage(
        chunk_id="chk_p1", document_id="doc_p1", document_name="clinical_trial_protocol.txt",
        domain="healthcare", chunk_index=0, rank=1,
        text="Phase 1 clinical trials typically enroll 20 to 80 healthy volunteers for safety evaluation.",
        similarity_score=0.75,
    )
    prompt = rga_agent.build_prompt(
        query="How many volunteers participate in Phase 1?",
        query_type=QueryType.FACTUAL,
        chunks=[chunk],
    )
    assert "STRICT GROUNDING RULES" in prompt
    assert "Answer ONLY using facts" in prompt
    assert "Never fabricate citations" in prompt
    assert "clinical_trial_protocol.txt" in prompt
    assert "How many volunteers participate in Phase 1?" in prompt


# =====================================================================
# 5. Invalid Inputs, Ambiguous Boundary & Generation Failures
# =====================================================================

def test_invalid_inputs_and_ambiguous_boundary(rga_agent: ResponseGenerationAgent):
    """Verify empty, non-string, oversized, invalid query_type, and ambiguous queries behave safely."""
    for bad_q in ["", "   ", None, 999]:
        res = rga_agent.generate_response(query=bad_q, query_type=QueryType.FACTUAL)
        assert res.generation_status == GenerationStatus.INVALID_INPUT
        assert res.has_sufficient_evidence is False
        assert res.citations == []
        assert res.confidence.level == ConfidenceLevel.LOW

    res_long = rga_agent.generate_response(query="etcd " * 250, query_type=QueryType.FACTUAL)
    assert res_long.generation_status == GenerationStatus.INVALID_INPUT

    res_bad_type = rga_agent.generate_response(query="What is etcd?", query_type="invalid_cat")
    assert res_bad_type.generation_status == GenerationStatus.INVALID_INPUT

    res_bad_payload = rga_agent.generate_from_retrieval("not_a_retrieval_response")  # type: ignore[arg-type]
    assert res_bad_payload.generation_status == GenerationStatus.INVALID_INPUT

    res_amb = rga_agent.generate_response(query="cluster update?", query_type=QueryType.AMBIGUOUS)
    assert res_amb.generation_status == GenerationStatus.CLARIFICATION_REQUIRED
    assert res_amb.has_sufficient_evidence is False
    assert res_amb.citations == []


def test_generation_provider_failure_handled_safely():
    """Verify an exception raised by a generation provider returns GENERATION_ERROR cleanly."""
    chunk = RetrievedPassage(
        chunk_id="chk_err_1", document_id="doc_err_1", document_name="kubernetes_cluster_setup.txt",
        domain="cloud_devops", chunk_index=0, rank=1,
        text="etcd stores cluster state.",
        similarity_score=0.75,
    )
    failing_agent = ResponseGenerationAgent(provider=MockFailingProvider())
    res = failing_agent.generate_response(
        query="What does etcd store?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
    )
    assert res.generation_status == GenerationStatus.GENERATION_ERROR
    assert res.has_sufficient_evidence is False
    assert res.citations == []
    assert res.confidence.level == ConfidenceLevel.LOW
    assert "Simulated LLM timeout error" in res.unavailable_message


# =====================================================================
# 6. FastAPI Endpoint Handler & OpenAPI Registration Tests
# =====================================================================

def test_api_handler_generate_valid_and_empty_error(retrieval_agent: RetrievalAgent):
    """Verify POST /api/agents/generate handler generates grounded answers and rejects empty queries."""
    ret = retrieval_agent.retrieve(
        query="What is the role of etcd in Kubernetes cluster architecture?",
        query_type=QueryType.FACTUAL,
        top_k=3,
        similarity_threshold=0.35,
    )
    req = ResponseGenerationRequest(
        query=ret.original_query,
        query_type=ret.query_type,
        retrieved_chunks=ret.retrieved_chunks,
        relevance_scores=ret.relevance_scores,
        source_metadata=ret.source_metadata,
        has_sufficient_context=ret.has_sufficient_context,
        retrieval_status=ret.retrieval_status,
    )
    res = handle_response_generation(req)
    assert res.generation_status == GenerationStatus.ANSWERED
    assert res.groundedness_status == GroundednessStatus.GROUNDED
    assert res.has_sufficient_evidence is True
    assert len(res.citations) >= 1

    with pytest.raises(HTTPException) as exc_info:
        handle_response_generation(ResponseGenerationRequest(query="   "))
    assert exc_info.value.status_code == 400


def test_openapi_registers_response_generation_endpoint():
    """Verify /api/agents/generate is exposed in FastAPI OpenAPI schema."""
    schema = app.openapi()
    assert "/api/agents/generate" in schema["paths"]
    assert "post" in schema["paths"]["/api/agents/generate"]


def test_answer_quality_filters_fragments_orders_steps_and_balances_comparisons(
    rga_agent: ResponseGenerationAgent,
):
    """Audit regression test: filters truncated fragments/headings, orders steps, balances comparisons."""
    # 1. Fragment + heading filtering & factual precision
    noisy_chunks = [
        RetrievedPassage(
            chunk_id="chk_q1", document_id="doc_k8s", document_name="kubernetes_cluster_setup.txt",
            domain="cloud_devops", chunk_index=0, rank=1,
            text="# Kubernetes Cluster Architecture\nthe Kubernetes API fragment.\n- etcd: Consistent key-value store for all Kubernetes cluster state data.",
            similarity_score=0.78,
        ),
        RetrievedPassage(
            chunk_id="chk_q2", document_id="doc_k8s", document_name="kubernetes_cluster_setup.txt",
            domain="cloud_devops", chunk_index=1, rank=2,
            text="vestigations broken prefix.\n- kubelet: Node agent ensuring containers run in a Pod.\n- kube-proxy: Network proxy maintaining network rules for Pods.",
            similarity_score=0.72,
        ),
    ]
    res_fact = rga_agent.generate_response(
        query="What is the role of etcd in Kubernetes?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=noisy_chunks,
    )
    assert "# Kubernetes" not in res_fact.generated_answer
    assert "vestigations" not in res_fact.generated_answer
    assert "etcd: Consistent key-value store" in res_fact.generated_answer

    # 2. Comparative balances both kubelet and kube-proxy
    res_comp = rga_agent.generate_response(
        query="Compare kubelet versus kube-proxy in worker nodes.",
        query_type=QueryType.COMPARATIVE,
        retrieved_chunks=noisy_chunks,
    )
    assert "kubelet:" in res_comp.generated_answer
    assert "kube-proxy:" in res_comp.generated_answer

    # 3. Missing-side disclosure when only one compared cohort exists in retrieved chunks
    one_side = [
        RetrievedPassage(
            chunk_id="chk_v1", document_id="doc_v", document_name="vital_signs_reference_ranges.csv",
            domain="healthcare", chunk_index=0, rank=1,
            text="Row 1 - age_group: Neonate (0-28 days); hr_min_bpm: 100; hr_max_bpm: 180.\n100; diastolic_min_mmhg: 45; resp_max: 40.",
            similarity_score=0.55,
        )
    ]
    res_partial = rga_agent.generate_response(
        query="Compare normal resting heart rate ranges for neonates versus adults.",
        query_type=QueryType.COMPARATIVE,
        retrieved_chunks=one_side,
    )
    assert "Neonate" in res_partial.generated_answer
    assert "100; diastolic_min_mmhg" not in res_partial.generated_answer
    assert "adults" in res_partial.generated_answer.lower()
    assert "does not contain direct evidence" in res_partial.generated_answer.lower()


# =====================================================================
# 7. Grounded Safeguards: Unsupported, Weak, Contradictory & Missing Evidence
# =====================================================================

def test_unsupported_out_of_domain_question_clear_refusal(
    rga_agent: ResponseGenerationAgent,
):
    """Verify out-of-domain questions with no retrieved evidence produce explicit refusal without hallucination."""
    res = rga_agent.generate_response(
        query="What is the recipe for baking chocolate chip cookies in an antique clay oven?",
        query_type=QueryType.PROCEDURAL,
        retrieved_chunks=[],
        relevance_scores=[],
    )
    assert res.generation_status == GenerationStatus.UNAVAILABLE
    assert res.groundedness_status == GroundednessStatus.INSUFFICIENT_EVIDENCE
    assert res.has_sufficient_evidence is False
    assert res.citations == []
    assert res.confidence.level == ConfidenceLevel.LOW
    assert res.confidence.is_calibrated_probability is False
    assert "does not contain sufficiently relevant evidence" in res.generated_answer.lower() or "cannot provide a grounded answer" in res.generated_answer.lower()
    assert res.unavailable_message is not None


def test_weak_retrieval_below_custom_threshold_rejected(
    rga_agent: ResponseGenerationAgent,
):
    """Verify chunks below a custom high similarity threshold are strictly rejected."""
    subpar_chunk = RetrievedPassage(
        chunk_id="chk_sub_01",
        document_id="doc_sub_01",
        document_name="network_security_policy.pdf",
        domain="cloud_devops",
        chunk_index=0,
        rank=1,
        text="Network traffic is monitored using perimeter firewall rules.",
        similarity_score=0.42,
    )
    res = rga_agent.generate_response(
        query="How to configure mutual TLS 1.3 encryption across all microservices?",
        query_type=QueryType.PROCEDURAL,
        retrieved_chunks=[subpar_chunk],
        relevance_scores=[0.42],
        min_relevance_threshold=0.60,
    )
    assert res.generation_status == GenerationStatus.UNAVAILABLE
    assert res.groundedness_status == GroundednessStatus.INSUFFICIENT_EVIDENCE
    assert res.has_sufficient_evidence is False
    assert res.citations == []
    assert "0.60" in res.unavailable_message or "threshold" in res.unavailable_message.lower()


def test_contradictory_evidence_preserves_both_sources_without_fabrication(
    rga_agent: ResponseGenerationAgent,
):
    """Verify that when retrieved passages present differing policies, both sources are cited."""
    chunk_v1 = RetrievedPassage(
        chunk_id="chk_policy_v1",
        document_id="doc_v1",
        document_name="policy_v1.txt",
        domain="cloud_devops",
        chunk_index=0,
        rank=1,
        text="Session idle timeout policy is set to 15 minutes across all corporate bastion servers.",
        similarity_score=0.78,
    )
    chunk_v2 = RetrievedPassage(
        chunk_id="chk_policy_v2",
        document_id="doc_v2",
        document_name="policy_v2.txt",
        domain="cloud_devops",
        chunk_index=1,
        rank=2,
        text="Updated zero trust policy specifies session idle timeout must be 30 minutes for administrator consoles.",
        similarity_score=0.74,
    )
    res = rga_agent.generate_response(
        query="What is the corporate session idle timeout policy?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk_v1, chunk_v2],
        relevance_scores=[0.78, 0.74],
    )
    assert res.generation_status == GenerationStatus.ANSWERED
    assert res.groundedness_status == GroundednessStatus.GROUNDED
    assert len(res.citations) >= 2
    doc_names = {c.document_name for c in res.citations}
    assert "policy_v1.txt" in doc_names
    assert "policy_v2.txt" in doc_names
    assert "15 minutes" in res.generated_answer
    assert "30 minutes" in res.generated_answer


def test_citation_correctness_and_source_integrity(
    rga_agent: ResponseGenerationAgent,
):
    """Verify that citations contain exact chunk IDs, document names, scores, and page/section numbers."""
    chunk = RetrievedPassage(
        chunk_id="chunk-abc-123",
        document_id="doc-xyz-789",
        document_name="clinical_trial_protocol.txt",
        domain="healthcare",
        chunk_index=3,
        rank=1,
        text="Eligible patients must be aged 18 to 65 with confirmed laboratory biomarker diagnosis.",
        similarity_score=0.88,
        page_number=4,
        section="Inclusion Criteria",
    )
    res = rga_agent.generate_response(
        query="What are the patient age eligibility criteria for the clinical trial?",
        query_type=QueryType.FACTUAL,
        retrieved_chunks=[chunk],
        relevance_scores=[0.88],
    )
    assert res.generation_status == GenerationStatus.ANSWERED
    assert len(res.citations) == 1
    cit = res.citations[0]
    assert cit.document_id == "doc-xyz-789"
    assert cit.chunk_id == "chunk-abc-123"
    assert cit.document_name == "clinical_trial_protocol.txt"
    assert cit.chunk_index == 3
    assert cit.page_number == 4
    assert cit.section == "Inclusion Criteria"
    assert cit.relevance_score == 0.88
    assert res.confidence.is_calibrated_probability is False

