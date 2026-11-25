"""Empirical evaluation script for Milestone 2.1 Query Understanding Agent."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.agents.query_understanding import QueryUnderstandingAgent, QueryType
from backend.tests.test_query_understanding import STANDARDIZED_BENCHMARK_QUERIES


def run_evaluation():
    agent = QueryUnderstandingAgent(use_embeddings=True)

    category_stats = {
        QueryType.FACTUAL: {"total": 0, "correct": 0, "samples": []},
        QueryType.PROCEDURAL: {"total": 0, "correct": 0, "samples": []},
        QueryType.COMPARATIVE: {"total": 0, "correct": 0, "samples": []},
        QueryType.AMBIGUOUS: {"total": 0, "correct": 0, "samples": []},
    }

    domain_stats = {
        "cloud_devops": {"total": 0, "correct": 0},
        "healthcare": {"total": 0, "correct": 0},
    }

    results_table = []

    for item in STANDARDIZED_BENCHMARK_QUERIES:
        q = item["query"]
        exp_type = item["expected_type"]
        exp_route = item["expected_routing"]
        domain = item["domain"]

        res = agent.understand_query(q)

        category_stats[exp_type]["total"] += 1
        domain_stats[domain]["total"] += 1

        is_correct = (res.query_type == exp_type) and (res.routing_target == exp_route)

        if is_correct:
            category_stats[exp_type]["correct"] += 1
            domain_stats[domain]["correct"] += 1

        category_stats[exp_type]["samples"].append({
            "query": q,
            "domain": domain,
            "predicted_type": res.query_type.value,
            "confidence": res.confidence_score,
            "routing_target": res.routing_target.value,
            "reason": res.reason,
            "is_correct": is_correct,
        })

        results_table.append({
            "query": q,
            "domain": domain,
            "expected_type": exp_type.value,
            "predicted_type": res.query_type.value,
            "confidence": res.confidence_score,
            "routing": res.routing_target.value,
            "correct": is_correct,
        })

    total_correct = sum(s["correct"] for s in category_stats.values())
    total_queries = len(STANDARDIZED_BENCHMARK_QUERIES)
    overall_acc = (total_correct / total_queries) * 100.0

    print("=" * 70)
    print("  MILESTONE 2.1 — QUERY UNDERSTANDING AGENT EVALUATION BENCHMARK")
    print("=" * 70)
    print(f"Total Standardized Queries Evaluated: {total_queries}")
    print(f"Overall Classification Accuracy:     {total_correct}/{total_queries} ({overall_acc:.2f}%)")
    print("-" * 70)
    print("ACCURACY BY INTENT CATEGORY:")
    for qtype, s in category_stats.items():
        pct = (s["correct"] / s["total"]) * 100.0
        print(f"  • {qtype.value.capitalize():<12}: {s['correct']}/{s['total']} ({pct:>5.1f}%)")
    print("-" * 70)
    print("ACCURACY BY DOMAIN:")
    for dom, s in domain_stats.items():
        pct = (s["correct"] / s["total"]) * 100.0
        print(f"  • {dom:<14}: {s['correct']}/{s['total']} ({pct:>5.1f}%)")
    print("=" * 70)

    return {
        "overall_accuracy": overall_acc,
        "category_stats": category_stats,
        "domain_stats": domain_stats,
        "results_table": results_table,
    }


if __name__ == "__main__":
    run_evaluation()
