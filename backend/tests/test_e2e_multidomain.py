"""Milestone 4.2 End-to-End Multi-Domain System Testing.

Validates complete ingestion -> understanding -> clarification -> retrieval ->
response generation -> memory -> context switching -> transparency -> analytics
across three distinct knowledge domains:
1. cloud_devops
2. healthcare
3. finance_compliance
"""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.database.connection import init_db
from backend.app.main import app


SAMPLE_ROOT = Path(__file__).resolve().parents[2] / "sample_documents"

DOMAIN_DOCS = {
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


def _mime_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".txt": "text/plain",
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".csv": "text/csv",
    }.get(ext, "application/octet-stream")


def _ingest_all_three_domains(client: TestClient) -> dict:
    uploaded = {}
    for domain, filenames in DOMAIN_DOCS.items():
        uploaded[domain] = []
        for fname in filenames:
            fpath = SAMPLE_ROOT / domain / fname
            assert fpath.exists(), f"Missing sample document: {fpath}"
            res = client.post(
                f"/api/documents/upload?domain={domain}&chunk_size=400&chunk_overlap=60",
                files={"file": (fname, fpath.read_bytes(), _mime_type(fname))},
            )
            assert res.status_code == 201, f"Failed uploading {fname}: {res.text}"
            payload = res.json()
            assert payload["success"] is True
            assert payload["chunk_count"] >= 1
            uploaded[domain].append(payload["document_id"])
    return uploaded


def test_e2e_three_domain_rag_clarification_memory_switching_and_analytics(tmp_path, monkeypatch):
    """Comprehensive E2E test across cloud_devops, healthcare, and finance_compliance."""
    db_file = str(tmp_path / "e2e_3domains.sqlite")
    monkeypatch.setenv("KNOWLEDGE_BASE_DB_PATH", db_file)
    init_db(db_file)

    with TestClient(app) as client:
        # 1. Ingest >= 3 distinct domains
        uploaded = _ingest_all_three_domains(client)
        assert len(uploaded) == 3
        list_res = client.get("/api/documents/list")
        assert list_res.status_code == 200
        assert len(list_res.json()) == 12

        # 2. Factual queries across all 3 domains + citation/transparency validation
        factual_cases = [
            ("cloud_devops", "What is etcd in Kubernetes cluster architecture?", "key-value store"),
            ("healthcare", "How many participants are involved in Phase I clinical trials?", "20 to 80"),
            ("finance_compliance", "What is the domestic daily meal per diem cap?", "$75"),
        ]
        for dom, query, expected_sub in factual_cases:
            res = client.post(
                "/api/query/resolve",
                json={"query": query, "top_k": 3, "similarity_threshold": 0.28, "use_memory": False},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["clarification_required"] is False
            assert body["generation_status"] == "answered"
            assert body["has_sufficient_evidence"] is True
            assert body["query_classification"]["query_type"] == "factual"
            assert expected_sub.lower() in body["generated_answer"].lower()
            assert len(body["citations"]) >= 1
            chunk_ids_returned = {c["chunk_id"] for c in body["retrieved_chunks"]}
            for cit in body["citations"]:
                assert cit["chunk_id"] in chunk_ids_returned
                assert cit["domain"] == dom
                assert cit["document_name"] in DOMAIN_DOCS[dom]

        # 3. Procedural queries (step-by-step workflow retrieval)
        proc_res = client.post(
            "/api/query/resolve",
            json={
                "query": "What is the step-by-step vendor onboarding workflow before issuing a Purchase Order?",
                "top_k": 4,
                "similarity_threshold": 0.25,
                "use_memory": False,
            },
        )
        assert proc_res.status_code == 200
        proc_body = proc_res.json()
        assert proc_body["query_classification"]["query_type"] == "procedural"
        assert proc_body["generation_status"] == "answered"
        proc_ans_lower = proc_body["generated_answer"].lower()
        assert "purchase order" in proc_ans_lower and ("compliance screening" in proc_ans_lower or "step 3" in proc_ans_lower)
        assert proc_body["citations"][0]["document_name"] == "vendor_onboarding_sop.docx"

        # 4. Comparative queries
        comp_res = client.post(
            "/api/query/resolve",
            json={
                "query": "Compare Standard Micro-Purchase and Enterprise RFP Contract procurement tiers.",
                "top_k": 4,
                "similarity_threshold": 0.25,
                "use_memory": False,
            },
        )
        assert comp_res.status_code == 200
        comp_body = comp_res.json()
        assert comp_body["query_classification"]["query_type"] == "comparative"
        assert comp_body["generation_status"] == "answered"
        ans_lower = comp_body["generated_answer"].lower()
        assert "micro-purchase" in ans_lower or "enterprise rfp" in ans_lower

        # 5. Clarification handling (ambiguous vs clear specific query)
        clear_specific = client.post(
            "/api/query/resolve",
            json={"query": "What does SOX require for audit logs?", "top_k": 3, "similarity_threshold": 0.25, "use_memory": False},
        )
        assert clear_specific.status_code == 200
        assert clear_specific.json()["clarification_required"] is False

        ambig_res = client.post(
            "/api/query/resolve",
            json={"query": "policy", "top_k": 3, "similarity_threshold": 0.25, "session_id": "sess_m4_clarify"},
        )
        assert ambig_res.status_code == 200
        assert ambig_res.json()["clarification_required"] is True
        assert ambig_res.json()["clarification_question"]

        follow_clarify = client.post(
            "/api/query/resolve",
            json={
                "query": "policy",
                "clarification_response": "expense reimbursement hotel lodging limit",
                "top_k": 3,
                "similarity_threshold": 0.25,
                "session_id": "sess_m4_clarify",
            },
        )
        assert follow_clarify.status_code == 200
        fc_body = follow_clarify.json()
        assert fc_body["clarification_required"] is False
        assert fc_body["generation_status"] == "answered"
        assert "240" in fc_body["generated_answer"]

        # 6. Multi-turn memory & cross-domain context switching isolation
        switch_sess = "sess_m4_switch"
        t1 = client.post(
            "/api/query/resolve",
            json={
                "query": "What is etcd in Kubernetes cluster setup?",
                "domain": "cloud_devops",
                "top_k": 3,
                "similarity_threshold": 0.28,
                "session_id": switch_sess,
            },
        )
        assert t1.status_code == 200
        assert t1.json()["citations"][0]["domain"] == "cloud_devops"

        # Follow-up without repeating Kubernetes/etcd
        t2 = client.post(
            "/api/query/resolve",
            json={
                "query": "How does kubelet work alongside it on worker nodes?",
                "top_k": 3,
                "similarity_threshold": 0.25,
                "session_id": switch_sess,
            },
        )
        assert t2.status_code == 200
        t2_body = t2.json()
        assert t2_body["memory_context_used"] is True
        assert t2_body["generation_status"] == "answered"
        assert any(c["domain"] == "cloud_devops" for c in t2_body["citations"])

        # Switch to healthcare domain in the SAME session -> must NOT pull cloud_devops docs
        t3 = client.post(
            "/api/query/resolve",
            json={
                "query": "What are the phases in clinical trial protocol guidelines?",
                "domain": "healthcare",
                "top_k": 3,
                "similarity_threshold": 0.28,
                "session_id": switch_sess,
            },
        )
        assert t3.status_code == 200
        t3_body = t3.json()
        assert t3_body["generation_status"] == "answered"
        assert all(c["domain"] == "healthcare" for c in t3_body["citations"])
        assert "phase" in t3_body["generated_answer"].lower()

        # Switch to finance_compliance domain in the SAME session -> no healthcare/cloud bleed
        t4 = client.post(
            "/api/query/resolve",
            json={
                "query": "Which cost center had escalated budget variance in Q1?",
                "domain": "finance_compliance",
                "top_k": 3,
                "similarity_threshold": 0.28,
                "session_id": switch_sess,
            },
        )
        assert t4.status_code == 200
        t4_body = t4.json()
        assert t4_body["generation_status"] == "answered"
        assert all(c["domain"] == "finance_compliance" for c in t4_body["citations"])
        assert "marketing" in t4_body["generated_answer"].lower() or "cc-412" in t4_body["generated_answer"].lower()

        # 7. Repeated unsupported queries trigger Knowledge Gap Detection in M4.1 analytics
        for ood_q in [
            "What is the cryptocurrency treasury custody policy?",
            "Check cryptocurrency cold-wallet treasury custody guidelines",
        ]:
            ood_r = client.post(
                "/api/query/resolve",
                json={
                    "query": ood_q,
                    "domain": "finance_compliance",
                    "top_k": 3,
                    "similarity_threshold": 0.45,
                    "use_memory": False,
                },
            )
            assert ood_r.status_code == 200
            assert ood_r.json()["has_sufficient_evidence"] is False

        analytics_res = client.get("/api/analytics/summary?min_gap_repeats=2")
        assert analytics_res.status_code == 200
        ana = analytics_res.json()
        assert ana["total_queries"] >= 11
        assert set(["cloud_devops", "healthcare", "finance_compliance"]).issubset(set(ana["by_domain"].keys()))
        recurring_gaps = [g for g in ana["knowledge_gaps"] if g["is_recurring_gap"]]
        assert len(recurring_gaps) >= 1
        assert any("cryptocurrency" in " ".join(g["sample_queries"]).lower() for g in recurring_gaps)


def test_dashboard_html_includes_m4_analytics_multidomain_and_voice_optimizations():
    """Verify UI serves Finance domain filter, M4.1 Analytics Panel, and M4.3 Voice normalization."""
    with TestClient(app) as client:
        res = client.get("/", headers={"accept": "text/html"})
    assert res.status_code == 200
    html = res.text

    assert "finance_compliance" in html
    assert "Finance &amp; Compliance" in html
    assert "analytics-panel" in html
    assert "/api/analytics/summary" in html
    assert "Detected Knowledge Gaps" in html
    assert "normalizeVoiceTranscript" in html
    assert "voice-compat-banner" in html
