"""Unit and integration tests for Milestone 2.1 Query Understanding Agent (QUA).

Validates:
1. Exact 4-category intent classification: Factual, Procedural, Comparative, Ambiguous.
2. Routing behavior: Factual/Procedural/Comparative -> retrieval_agent, Ambiguous -> clarification_system.
3. Edge cases: Empty strings, whitespace, punctuation, single isolated words, dangling pronouns.
4. Entity extraction and domain detection across Cloud/DevOps and Healthcare domains.
5. Structured output compliance and confidence bounds.
6. REST API endpoint: POST /api/query/understand.
7. Empirical accuracy on a 24-query standardized dual-domain benchmark suite.
"""

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from backend.app.agents.query_understanding import (
    QueryType,
    QueryUnderstandingAgent,
    QueryUnderstandingRequest,
    QueryUnderstandingResult,
    RoutingTarget,
)
from backend.app.api.query_understanding import understand_query_endpoint


@pytest.fixture(scope="module")
def agent() -> QueryUnderstandingAgent:
    """Fixture providing a QueryUnderstandingAgent instance."""
    return QueryUnderstandingAgent(use_embeddings=True)


# --- Representative Dual-Domain Evaluation Dataset ---
STANDARDIZED_BENCHMARK_QUERIES = [
    # --- CLOUD & DEVOPS DOMAIN (12 queries) ---
    # Factual (3)
    {
        "query": "What is the role of etcd in Kubernetes cluster architecture?",
        "domain": "cloud_devops",
        "expected_type": QueryType.FACTUAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What is the default port number for the Kubernetes API server?",
        "domain": "cloud_devops",
        "expected_type": QueryType.FACTUAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What encryption protocol is required for zero trust network security policy?",
        "domain": "cloud_devops",
        "expected_type": QueryType.FACTUAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    # Procedural (3)
    {
        "query": "How do I configure a rolling update deployment in Kubernetes?",
        "domain": "cloud_devops",
        "expected_type": QueryType.PROCEDURAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What are the steps to deploy a container image using Helm charts?",
        "domain": "cloud_devops",
        "expected_type": QueryType.PROCEDURAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "How to recover an etcd cluster from snapshot after a control plane failure?",
        "domain": "cloud_devops",
        "expected_type": QueryType.PROCEDURAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    # Comparative (3)
    {
        "query": "Compare container virtualization with Docker versus hypervisor virtual machines.",
        "domain": "cloud_devops",
        "expected_type": QueryType.COMPARATIVE,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What is the difference between kubelet and kube-proxy in worker node responsibilities?",
        "domain": "cloud_devops",
        "expected_type": QueryType.COMPARATIVE,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "Compare mutual TLS vs basic authentication for inter-service communication.",
        "domain": "cloud_devops",
        "expected_type": QueryType.COMPARATIVE,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    # Ambiguous (3)
    {
        "query": "kubernetes",
        "domain": "cloud_devops",
        "expected_type": QueryType.AMBIGUOUS,
        "expected_routing": RoutingTarget.CLARIFICATION_SYSTEM,
    },
    {
        "query": "cluster update?",
        "domain": "cloud_devops",
        "expected_type": QueryType.AMBIGUOUS,
        "expected_routing": RoutingTarget.CLARIFICATION_SYSTEM,
    },
    {
        "query": "Why did it fail?",
        "domain": "cloud_devops",
        "expected_type": QueryType.AMBIGUOUS,
        "expected_routing": RoutingTarget.CLARIFICATION_SYSTEM,
    },

    # --- HEALTHCARE DOMAIN (12 queries) ---
    # Factual (3)
    {
        "query": "What is the normal resting heart rate range for neonates?",
        "domain": "healthcare",
        "expected_type": QueryType.FACTUAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What is the primary concern of clinical investigations according to Declaration of Helsinki?",
        "domain": "healthcare",
        "expected_type": QueryType.FACTUAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "How many healthy human volunteers participate in Phase 1 clinical trial safety evaluations?",
        "domain": "healthcare",
        "expected_type": QueryType.FACTUAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    # Procedural (3)
    {
        "query": "What is the step-by-step triage protocol for an ESI Level 2 emergent patient?",
        "domain": "healthcare",
        "expected_type": QueryType.PROCEDURAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "How to report a serious adverse event within 24 hours to the Institutional Review Board?",
        "domain": "healthcare",
        "expected_type": QueryType.PROCEDURAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What are the clinical guidelines for administering pediatric resuscitation?",
        "domain": "healthcare",
        "expected_type": QueryType.PROCEDURAL,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    # Comparative (3)
    {
        "query": "Compare normal resting heart rate ranges for neonates versus adults.",
        "domain": "healthcare",
        "expected_type": QueryType.COMPARATIVE,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "What are the differences between Phase 1 and Phase 2 clinical trials in goals and cohort size?",
        "domain": "healthcare",
        "expected_type": QueryType.COMPARATIVE,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    {
        "query": "Compare ESI Level 1 immediate resuscitation vs ESI Level 2 emergent triage criteria.",
        "domain": "healthcare",
        "expected_type": QueryType.COMPARATIVE,
        "expected_routing": RoutingTarget.RETRIEVAL_AGENT,
    },
    # Ambiguous (3)
    {
        "query": "dosage",
        "domain": "healthcare",
        "expected_type": QueryType.AMBIGUOUS,
        "expected_routing": RoutingTarget.CLARIFICATION_SYSTEM,
    },
    {
        "query": "patient triage?",
        "domain": "healthcare",
        "expected_type": QueryType.AMBIGUOUS,
        "expected_routing": RoutingTarget.CLARIFICATION_SYSTEM,
    },
    {
        "query": "How do I administer it?",
        "domain": "healthcare",
        "expected_type": QueryType.AMBIGUOUS,
        "expected_routing": RoutingTarget.CLARIFICATION_SYSTEM,
    },
]


# =====================================================================
# 1. Category Classification Tests
# =====================================================================

def test_classify_factual_queries(agent: QueryUnderstandingAgent):
    """Verify factual queries from both domains are classified accurately."""
    cloud_q = "What is the role of etcd in Kubernetes cluster architecture?"
    res_cloud = agent.understand_query(cloud_q)
    assert res_cloud.query_type == QueryType.FACTUAL
    assert res_cloud.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res_cloud.requires_clarification is False
    assert res_cloud.confidence_score >= 0.70
    assert "Factual" in res_cloud.reason

    health_q = "What is the normal resting heart rate range for neonates?"
    res_health = agent.understand_query(health_q)
    assert res_health.query_type == QueryType.FACTUAL
    assert res_health.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res_health.requires_clarification is False
    assert res_health.confidence_score >= 0.70


def test_classify_procedural_queries(agent: QueryUnderstandingAgent):
    """Verify procedural queries from both domains are classified accurately."""
    cloud_q = "How do I configure a rolling update deployment in Kubernetes?"
    res_cloud = agent.understand_query(cloud_q)
    assert res_cloud.query_type == QueryType.PROCEDURAL
    assert res_cloud.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res_cloud.requires_clarification is False
    assert res_cloud.confidence_score >= 0.70
    assert "Procedural" in res_cloud.reason

    health_q = "What is the step-by-step triage protocol for an ESI Level 2 emergent patient?"
    res_health = agent.understand_query(health_q)
    assert res_health.query_type == QueryType.PROCEDURAL
    assert res_health.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res_health.requires_clarification is False
    assert res_health.confidence_score >= 0.70


def test_classify_comparative_queries(agent: QueryUnderstandingAgent):
    """Verify comparative queries from both domains are classified accurately."""
    cloud_q = "Compare container virtualization with Docker versus hypervisor virtual machines."
    res_cloud = agent.understand_query(cloud_q)
    assert res_cloud.query_type == QueryType.COMPARATIVE
    assert res_cloud.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res_cloud.requires_clarification is False
    assert res_cloud.confidence_score >= 0.70
    assert "Comparative" in res_cloud.reason

    health_q = "Compare Phase 1 versus Phase 2 clinical trial objectives and sample sizes."
    res_health = agent.understand_query(health_q)
    assert res_health.query_type == QueryType.COMPARATIVE
    assert res_health.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res_health.requires_clarification is False
    assert res_health.confidence_score >= 0.70


def test_classify_ambiguous_queries(agent: QueryUnderstandingAgent):
    """Verify underspecified or isolated keyword queries are classified as ambiguous."""
    ambiguous_samples = [
        "cluster update?",
        "dosage",
        "kubernetes",
        "triage",
        "How do I fix it?",
    ]
    for q in ambiguous_samples:
        res = agent.understand_query(q)
        assert res.query_type == QueryType.AMBIGUOUS, f"Expected ambiguous for: {q}"
        assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        assert res.requires_clarification is True
        assert res.confidence_score >= 0.80
        assert len(res.reason) > 0


# =====================================================================
# 2. Edge Case and Robustness Tests
# =====================================================================

def test_empty_and_whitespace_query_handling(agent: QueryUnderstandingAgent):
    """Verify empty and whitespace-only queries do not crash and route to clarification."""
    for empty_input in ["", "   ", "\t\n", None]:
        res = agent.understand_query(empty_input)
        assert res.query_type == QueryType.AMBIGUOUS
        assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        assert res.requires_clarification is True
        assert res.confidence_score == 1.0
        assert "empty" in res.reason.lower() or "whitespace" in res.reason.lower()


def test_punctuation_only_query_handling(agent: QueryUnderstandingAgent):
    """Verify punctuation-only queries route safely to clarification."""
    for punct in ["?", "???", "...", "!#@$"]:
        res = agent.understand_query(punct)
        assert res.query_type == QueryType.AMBIGUOUS
        assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        assert res.requires_clarification is True
        assert res.confidence_score == 1.0


def test_dangling_pronoun_detection(agent: QueryUnderstandingAgent):
    """Verify queries with unresolved anaphora are flagged as ambiguous."""
    for q in ["how does it work?", "why did that fail?", "update it"]:
        res = agent.understand_query(q)
        assert res.query_type == QueryType.AMBIGUOUS
        assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        assert res.requires_clarification is True
        assert "pronoun" in res.reason.lower() or "isolated" in res.reason.lower() or "underspecified" in res.reason.lower()


def test_invalid_input_types_and_oversized_query(agent: QueryUnderstandingAgent):
    """Verify non-string invalid inputs and oversized queries degrade safely."""
    for bad_input in [12345, ["kubernetes"], {"query": "etcd"}]:
        res = agent.understand_query(bad_input)
        assert res.query_type == QueryType.AMBIGUOUS
        assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        assert res.requires_clarification is True
        assert "invalid query input type" in res.reason.lower()

    long_query = "kubernetes " * 120  # > 1000 chars
    res_long = agent.understand_query(long_query)
    assert res_long.query_type == QueryType.AMBIGUOUS
    assert res_long.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
    assert "exceeds maximum allowed length" in res_long.reason.lower()


def test_classification_failure_fallback(monkeypatch):
    """Verify unexpected internal classification failures return a safe fallback instead of crashing."""
    failing_agent = QueryUnderstandingAgent(use_embeddings=False)

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated internal classifier failure")

    monkeypatch.setattr(failing_agent, "_classify_valid_string", _boom)
    res = failing_agent.understand_query("What is the role of etcd?")
    assert res.query_type == QueryType.AMBIGUOUS
    assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
    assert res.requires_clarification is True
    assert res.confidence_score == 0.0
    assert "classification fallback" in res.reason.lower()


def test_classification_prompt_template(agent: QueryUnderstandingAgent):
    """Verify formal classification prompts exist for all four categories."""
    prompt = agent.get_classification_prompt("What is etcd?")
    for label in ["FACTUAL", "PROCEDURAL", "COMPARATIVE", "AMBIGUOUS", "What is etcd?"]:
        assert label in prompt


def test_two_word_capitalized_question_phrases_not_ambiguous(agent: QueryUnderstandingAgent):
    """Regression test: 'Define etcd' / 'Explain Kubernetes' must not be flagged ambiguous due to casing."""
    for q in ["Define etcd", "Explain Kubernetes"]:
        res = agent.understand_query(q)
        assert res.query_type == QueryType.FACTUAL
        assert res.routing_target == RoutingTarget.RETRIEVAL_AGENT
        assert res.requires_clarification is False


# =====================================================================
# 3. Output Schema & Routing Tests
# =====================================================================

def test_structured_output_fields(agent: QueryUnderstandingAgent):
    """Verify all fields required by M2.1 specification are present and valid."""
    q = "What is the difference between kubelet and kube-proxy?"
    res = agent.understand_query(q)

    assert isinstance(res, QueryUnderstandingResult)
    assert res.original_query == q
    assert isinstance(res.query_type, QueryType)
    assert 0.0 <= res.confidence_score <= 1.0
    assert isinstance(res.routing_target, RoutingTarget)
    assert isinstance(res.reason, str) and len(res.reason) > 10
    assert isinstance(res.requires_clarification, bool)
    assert isinstance(res.key_entities, list)
    assert len(res.intent_scores) == 4
    assert sum(res.intent_scores.values()) == pytest.approx(1.0, abs=0.01)


def test_entity_and_domain_extraction(agent: QueryUnderstandingAgent):
    """Verify technical entities and domain identification operate correctly."""
    res_cloud = agent.understand_query("What is the role of etcd in Kubernetes cluster?")
    assert "etcd" in res_cloud.key_entities
    assert "kubernetes" in res_cloud.key_entities
    assert res_cloud.detected_domain == "cloud_devops"

    res_health = agent.understand_query("What is the resting heart rate protocol in clinical trial?")
    assert "heart rate" in res_health.key_entities or "resting heart rate" in res_health.key_entities
    assert "clinical trial" in res_health.key_entities
    assert res_health.detected_domain == "healthcare"


# =====================================================================
# 4. REST API Endpoint Integration Tests
# =====================================================================

def test_api_understand_factual_endpoint():
    """Verify POST /api/query/understand handler processes factual requests."""
    payload = QueryUnderstandingRequest(query="What is the role of etcd in Kubernetes cluster architecture?")
    res = understand_query_endpoint(payload)
    assert res.query_type == QueryType.FACTUAL
    assert res.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res.requires_clarification is False
    assert res.confidence_score >= 0.70
    assert "Factual" in res.reason


def test_api_understand_procedural_endpoint():
    """Verify POST /api/query/understand handler processes procedural requests."""
    payload = QueryUnderstandingRequest(query="How do I configure a rolling update deployment in Kubernetes?")
    res = understand_query_endpoint(payload)
    assert res.query_type == QueryType.PROCEDURAL
    assert res.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res.requires_clarification is False
    assert res.confidence_score >= 0.70


def test_api_understand_comparative_endpoint():
    """Verify POST /api/query/understand handler processes comparative requests."""
    payload = QueryUnderstandingRequest(query="Compare container virtualization with Docker versus hypervisor virtual machines.")
    res = understand_query_endpoint(payload)
    assert res.query_type == QueryType.COMPARATIVE
    assert res.routing_target == RoutingTarget.RETRIEVAL_AGENT
    assert res.requires_clarification is False


def test_api_understand_ambiguous_endpoint():
    """Verify POST /api/query/understand handler processes ambiguous queries."""
    payload = QueryUnderstandingRequest(query="dosage?")
    res = understand_query_endpoint(payload)
    assert res.query_type == QueryType.AMBIGUOUS
    assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
    assert res.requires_clarification is True


def test_api_understand_empty_string():
    """Verify POST /api/query/understand handler gracefully handles empty query strings."""
    payload = QueryUnderstandingRequest(query="   ")
    res = understand_query_endpoint(payload)
    assert res.query_type == QueryType.AMBIGUOUS
    assert res.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
    assert res.requires_clarification is True


# =====================================================================
# 5. Dual-Domain Benchmark Evaluation Suite
# =====================================================================

def test_dual_domain_benchmark_accuracy(agent: QueryUnderstandingAgent):
    """Empirically evaluate classification accuracy across 24 dual-domain queries.
    
    Verifies that classification accuracy across all 4 categories reaches >= 90%.
    """
    correct_count = 0
    total_count = len(STANDARDIZED_BENCHMARK_QUERIES)

    category_stats = {
        QueryType.FACTUAL: {"total": 0, "correct": 0},
        QueryType.PROCEDURAL: {"total": 0, "correct": 0},
        QueryType.COMPARATIVE: {"total": 0, "correct": 0},
        QueryType.AMBIGUOUS: {"total": 0, "correct": 0},
    }

    for item in STANDARDIZED_BENCHMARK_QUERIES:
        q = item["query"]
        expected_type = item["expected_type"]
        expected_routing = item["expected_routing"]

        res = agent.understand_query(q)

        category_stats[expected_type]["total"] += 1

        is_type_correct = res.query_type == expected_type
        is_routing_correct = res.routing_target == expected_routing

        if is_type_correct and is_routing_correct:
            correct_count += 1
            category_stats[expected_type]["correct"] += 1

    overall_accuracy = (correct_count / total_count) * 100.0

    # Ensure overall classification accuracy exceeds 90%
    assert overall_accuracy >= 90.0, (
        f"Benchmark accuracy {overall_accuracy:.2f}% is below 90% threshold. "
        f"Stats: {category_stats}"
    )

    # Ensure each category has at least 80% accuracy
    for qtype, stats in category_stats.items():
        cat_acc = (stats["correct"] / stats["total"]) * 100.0
        assert cat_acc >= 80.0, f"Category {qtype} accuracy {cat_acc:.1f}% below 80% target."
