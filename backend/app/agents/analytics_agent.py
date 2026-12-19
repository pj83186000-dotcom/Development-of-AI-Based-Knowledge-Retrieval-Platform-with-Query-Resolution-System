"""Query Analytics and Knowledge Gap Detection Module for Milestone 4.1.

Tracks query execution, classification, resolution paths, confidence indicators,
retrieval scores, clarification frequency, recurring themes, and knowledge base gaps
in dedicated SQLite storage isolated from the permanent knowledge base.
"""

from collections import Counter, defaultdict
import json
import sqlite3
from typing import Any, Dict, List, Optional, Set
import uuid
from pydantic import BaseModel, Field

from backend.app.agents.query_understanding import extract_topic_terms
from backend.app.database.connection import get_connection, init_db


class AnalyticsEventRecord(BaseModel):
    """Single logged query resolution analytics event."""
    id: str
    session_id: Optional[str] = None
    query_text: str
    resolved_query: str
    normalized_theme: str
    query_type: str
    domain: str
    resolution_path: str
    clarification_required: bool
    clarification_resolved: bool
    has_sufficient_evidence: bool
    confidence_level: str
    confidence_score: float
    top_similarity_score: float
    num_retrieved_chunks: int
    response_time_ms: float
    referenced_documents: List[Dict[str, str]] = Field(default_factory=list)
    referenced_chunks: List[str] = Field(default_factory=list)
    topic_tags: List[str] = Field(default_factory=list)
    created_at: Optional[str] = None


class ConfidenceTrendPoint(BaseModel):
    """Daily aggregated confidence and volume metrics."""
    date: str
    query_count: int
    avg_confidence_score: float
    avg_top_similarity: float
    unanswered_count: int


class ThemeSummary(BaseModel):
    """Frequently asked topic/theme cluster."""
    theme: str
    query_count: int
    sample_query: str
    avg_confidence_score: float
    unanswered_count: int
    domains: List[str] = Field(default_factory=list)


class KnowledgeGapEntry(BaseModel):
    """Detected knowledge base gap from unanswered or low-confidence queries."""
    theme: str
    occurrence_count: int
    is_recurring_gap: bool
    gap_severity: str  # high | medium
    sample_queries: List[str] = Field(default_factory=list)
    domains: List[str] = Field(default_factory=list)
    max_similarity_observed: float
    avg_confidence_score: float
    resolution_paths: List[str] = Field(default_factory=list)
    recommended_action: str


class AnalyticsReportResponse(BaseModel):
    """Comprehensive analytics and knowledge gap report."""
    total_queries: int
    answered_queries: int
    unanswered_queries: int
    low_confidence_queries: int
    clarification_queries: int
    clarification_rate: float
    avg_confidence_score: float
    avg_top_similarity: float
    avg_response_time_ms: float
    by_domain: Dict[str, int] = Field(default_factory=dict)
    by_query_type: Dict[str, int] = Field(default_factory=dict)
    by_confidence_level: Dict[str, int] = Field(default_factory=dict)
    by_resolution_status: Dict[str, int] = Field(default_factory=dict)
    confidence_trend: List[ConfidenceTrendPoint] = Field(default_factory=list)
    recurring_themes: List[ThemeSummary] = Field(default_factory=list)
    top_referenced_documents: List[Dict[str, Any]] = Field(default_factory=list)
    unanswered_and_low_confidence: List[AnalyticsEventRecord] = Field(default_factory=list)
    knowledge_gaps: List[KnowledgeGapEntry] = Field(default_factory=list)
    applied_filters: Dict[str, Any] = Field(default_factory=dict)


class QueryAnalyticsAgent:
    """Milestone 4.1 Query Analytics and Knowledge Gap Detection Agent.

    Time Complexity: O(E log E) for generating filtered reports over E stored events,
    where theme grouping and gap aggregation run in O(E * T) with T <= 8 topic tags per query.
    Space Complexity: O(E) for filtered event aggregation; isolated from permanent KB vector tables.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path

    def _get_conn(self) -> sqlite3.Connection:
        conn = get_connection(self.db_path)
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='query_analytics'"
        ).fetchone()
        if row is None:
            conn.close()
            init_db(self.db_path)
            conn = get_connection(self.db_path)
        return conn

    _THEME_FILLERS = frozenset({
        "check", "show", "give", "get", "find", "list", "explain", "tell", "describe",
        "policy", "policies", "guideline", "guidelines", "rule", "rules", "detail", "details",
    })

    @staticmethod
    def build_theme_signature(query_text: str, topic_tags: Optional[List[str]] = None) -> str:
        """Normalize a query into a canonical sorted topic signature for gap clustering."""
        terms = extract_topic_terms(query_text)
        if not terms and topic_tags:
            terms = [t.lower() for t in topic_tags if t]
        normalized: List[str] = []
        for term in terms:
            t = term.strip().lower()
            if not t or t in QueryAnalyticsAgent._THEME_FILLERS:
                continue
            if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
                t = t[:-1]
            if t not in normalized:
                normalized.append(t)
        unique_sorted = sorted(normalized[:5])[:3]
        return " ".join(unique_sorted) if unique_sorted else (query_text or "").strip().lower()[:60]

    def record_query_event(
        self,
        query_text: str,
        resolved_query: str,
        query_type: str,
        domain: Optional[str],
        resolution_path: str,
        clarification_required: bool,
        clarification_resolved: bool,
        has_sufficient_evidence: bool,
        confidence_level: Optional[str],
        confidence_score: Optional[float],
        top_similarity_score: Optional[float],
        num_retrieved_chunks: int,
        response_time_ms: float,
        referenced_documents: Optional[List[Dict[str, str]]] = None,
        referenced_chunks: Optional[List[str]] = None,
        topic_tags: Optional[List[str]] = None,
        session_id: Optional[str] = None,
    ) -> AnalyticsEventRecord:
        """Persist a single query execution event into query_analytics."""
        tags = list(topic_tags or extract_topic_terms(resolved_query)[:6])
        theme = self.build_theme_signature(resolved_query, tags)
        eff_domain = domain or "general"
        eff_conf_level = (confidence_level or "low").lower()
        eff_conf_score = round(float(confidence_score or 0.0), 4)
        eff_top_sim = round(float(top_similarity_score if top_similarity_score is not None else -1.0), 4)
        event_id = f"ana_{uuid.uuid4().hex[:12]}"

        conn = self._get_conn()
        try:
            conn.execute(
                """
                INSERT INTO query_analytics (
                    id, session_id, query_text, resolved_query, normalized_theme,
                    query_type, domain, resolution_path, clarification_required,
                    clarification_resolved, has_sufficient_evidence, confidence_level,
                    confidence_score, top_similarity_score, num_retrieved_chunks,
                    response_time_ms, referenced_documents_json, referenced_chunks_json,
                    topic_tags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    session_id,
                    query_text,
                    resolved_query,
                    theme,
                    query_type,
                    eff_domain,
                    resolution_path,
                    1 if clarification_required else 0,
                    1 if clarification_resolved else 0,
                    1 if has_sufficient_evidence else 0,
                    eff_conf_level,
                    eff_conf_score,
                    eff_top_sim,
                    num_retrieved_chunks,
                    round(float(response_time_ms), 2),
                    json.dumps(referenced_documents or []),
                    json.dumps(referenced_chunks or []),
                    json.dumps(tags),
                ),
            )
            conn.commit()
            return AnalyticsEventRecord(
                id=event_id,
                session_id=session_id,
                query_text=query_text,
                resolved_query=resolved_query,
                normalized_theme=theme,
                query_type=query_type,
                domain=eff_domain,
                resolution_path=resolution_path,
                clarification_required=clarification_required,
                clarification_resolved=clarification_resolved,
                has_sufficient_evidence=has_sufficient_evidence,
                confidence_level=eff_conf_level,
                confidence_score=eff_conf_score,
                top_similarity_score=eff_top_sim,
                num_retrieved_chunks=num_retrieved_chunks,
                response_time_ms=round(float(response_time_ms), 2),
                referenced_documents=list(referenced_documents or []),
                referenced_chunks=list(referenced_chunks or []),
                topic_tags=tags,
            )
        finally:
            conn.close()

    def clear_events(self) -> int:
        """Delete all analytics events without modifying permanent knowledge-base tables."""
        conn = self._get_conn()
        try:
            cur = conn.execute("DELETE FROM query_analytics")
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def _fetch_filtered_events(
        self,
        domain: Optional[str] = None,
        query_type: Optional[str] = None,
        confidence_level: Optional[str] = None,
        resolution_status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[AnalyticsEventRecord]:
        sql = "SELECT * FROM query_analytics WHERE 1=1"
        params: List[Any] = []
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        if query_type:
            sql += " AND query_type = ?"
            params.append(query_type.lower())
        if confidence_level:
            sql += " AND confidence_level = ?"
            params.append(confidence_level.lower())
        if resolution_status:
            sql += " AND resolution_path = ?"
            params.append(resolution_status.lower())
        if start_date:
            sql += " AND date(created_at) >= date(?)"
            params.append(start_date)
        if end_date:
            sql += " AND date(created_at) <= date(?)"
            params.append(end_date)
        sql += " ORDER BY created_at DESC, rowid DESC"

        conn = self._get_conn()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [
                AnalyticsEventRecord(
                    id=r["id"],
                    session_id=r["session_id"],
                    query_text=r["query_text"],
                    resolved_query=r["resolved_query"],
                    normalized_theme=r["normalized_theme"],
                    query_type=r["query_type"],
                    domain=r["domain"],
                    resolution_path=r["resolution_path"],
                    clarification_required=bool(r["clarification_required"]),
                    clarification_resolved=bool(r["clarification_resolved"]),
                    has_sufficient_evidence=bool(r["has_sufficient_evidence"]),
                    confidence_level=r["confidence_level"],
                    confidence_score=float(r["confidence_score"]),
                    top_similarity_score=float(r["top_similarity_score"]),
                    num_retrieved_chunks=int(r["num_retrieved_chunks"]),
                    response_time_ms=float(r["response_time_ms"]),
                    referenced_documents=json.loads(r["referenced_documents_json"] or "[]"),
                    referenced_chunks=json.loads(r["referenced_chunks_json"] or "[]"),
                    topic_tags=json.loads(r["topic_tags_json"] or "[]"),
                    created_at=str(r["created_at"]) if r["created_at"] else None,
                )
                for r in rows
            ]
        finally:
            conn.close()

    def get_analytics_report(
        self,
        domain: Optional[str] = None,
        query_type: Optional[str] = None,
        confidence_level: Optional[str] = None,
        resolution_status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_gap_repeats: int = 2,
    ) -> AnalyticsReportResponse:
        """Compute filtered analytics metrics, theme frequencies, and knowledge gaps."""
        events = self._fetch_filtered_events(
            domain=domain,
            query_type=query_type,
            confidence_level=confidence_level,
            resolution_status=resolution_status,
            start_date=start_date,
            end_date=end_date,
        )

        total = len(events)
        if total == 0:
            return AnalyticsReportResponse(
                total_queries=0,
                answered_queries=0,
                unanswered_queries=0,
                low_confidence_queries=0,
                clarification_queries=0,
                clarification_rate=0.0,
                avg_confidence_score=0.0,
                avg_top_similarity=0.0,
                avg_response_time_ms=0.0,
                applied_filters={
                    k: v
                    for k, v in {
                        "domain": domain,
                        "query_type": query_type,
                        "confidence_level": confidence_level,
                        "resolution_status": resolution_status,
                        "start_date": start_date,
                        "end_date": end_date,
                    }.items()
                    if v is not None
                },
            )

        by_domain: Counter[str] = Counter()
        by_query_type: Counter[str] = Counter()
        by_conf_level: Counter[str] = Counter()
        by_res_status: Counter[str] = Counter()
        doc_counter: Counter[str] = Counter()

        daily_buckets: Dict[str, List[AnalyticsEventRecord]] = defaultdict(list)
        theme_buckets: Dict[str, List[AnalyticsEventRecord]] = defaultdict(list)
        gap_clusters: List[Dict[str, Any]] = []
        unanswered_or_low: List[AnalyticsEventRecord] = []

        answered_cnt = 0
        unanswered_cnt = 0
        low_conf_cnt = 0
        clarify_cnt = 0

        sim_values: List[float] = []
        conf_values: List[float] = []
        latency_values: List[float] = []

        for ev in events:
            by_domain[ev.domain] += 1
            by_query_type[ev.query_type] += 1
            by_conf_level[ev.confidence_level] += 1
            by_res_status[ev.resolution_path] += 1

            if ev.resolution_path == "answered":
                answered_cnt += 1
            if ev.resolution_path == "unavailable":
                unanswered_cnt += 1
            if ev.confidence_level == "low" and not ev.clarification_required:
                low_conf_cnt += 1
            if ev.clarification_required:
                clarify_cnt += 1

            conf_values.append(ev.confidence_score)
            latency_values.append(ev.response_time_ms)
            if ev.top_similarity_score >= 0.0:
                sim_values.append(ev.top_similarity_score)

            for d in ev.referenced_documents:
                d_name = d.get("document_name")
                if d_name:
                    doc_counter[d_name] += 1

            day = (ev.created_at or "")[:10] or "unknown"
            daily_buckets[day].append(ev)
            theme_buckets[ev.normalized_theme].append(ev)

            if ev.resolution_path in ("unavailable", "low_confidence") or (
                not ev.has_sufficient_evidence and not ev.clarification_required and ev.resolution_path != "invalid_input"
            ):
                unanswered_or_low.append(ev)
                ev_terms: Set[str] = {
                    (t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")) else t)
                    for t in ([*ev.normalized_theme.split(), *(ev.topic_tags or [])])
                    if t and t.lower() not in self._THEME_FILLERS
                }
                matched_cluster = None
                for cl in gap_clusters:
                    if ev.normalized_theme == cl["theme"] or len(ev_terms & cl["terms"]) >= 2:
                        matched_cluster = cl
                        break
                if matched_cluster is not None:
                    matched_cluster["events"].append(ev)
                    shared = ev_terms & matched_cluster["terms"]
                    if len(shared) >= 2:
                        matched_cluster["theme"] = " ".join(sorted(shared)[:3])
                    matched_cluster["terms"] |= ev_terms
                else:
                    gap_clusters.append(
                        {
                            "theme": ev.normalized_theme,
                            "terms": set(ev_terms),
                            "events": [ev],
                        }
                    )

        trend = []
        for day in sorted(daily_buckets.keys()):
            items = daily_buckets[day]
            day_sims = [x.top_similarity_score for x in items if x.top_similarity_score >= 0.0]
            trend.append(
                ConfidenceTrendPoint(
                    date=day,
                    query_count=len(items),
                    avg_confidence_score=round(sum(x.confidence_score for x in items) / len(items), 4),
                    avg_top_similarity=round(sum(day_sims) / len(day_sims), 4) if day_sims else 0.0,
                    unanswered_count=sum(1 for x in items if x.resolution_path == "unavailable"),
                )
            )

        recurring_themes = []
        for theme, items in sorted(theme_buckets.items(), key=lambda kv: len(kv[1]), reverse=True)[:10]:
            recurring_themes.append(
                ThemeSummary(
                    theme=theme,
                    query_count=len(items),
                    sample_query=items[0].query_text,
                    avg_confidence_score=round(sum(x.confidence_score for x in items) / len(items), 4),
                    unanswered_count=sum(1 for x in items if x.resolution_path == "unavailable"),
                    domains=sorted({x.domain for x in items}),
                )
            )

        knowledge_gaps: List[KnowledgeGapEntry] = []
        for cl in gap_clusters:
            theme = cl["theme"]
            items = cl["events"]
            occ = len(items)
            is_recurring = occ >= min_gap_repeats
            unavail_hits = sum(1 for x in items if x.resolution_path == "unavailable")
            severity = "high" if (is_recurring and unavail_hits > 0) or unavail_hits >= min_gap_repeats else "medium"
            max_sim = max((x.top_similarity_score for x in items), default=-1.0)
            avg_conf = round(sum(x.confidence_score for x in items) / occ, 4)
            unique_queries = list(dict.fromkeys(x.query_text for x in items))[:4]
            domains_hit = sorted({x.domain for x in items})
            res_paths = sorted({x.resolution_path for x in items})
            action = (
                f"Upload authoritative documentation covering '{theme}' "
                f"to address {occ} unanswered/low-confidence query event(s)."
            )
            knowledge_gaps.append(
                KnowledgeGapEntry(
                    theme=theme,
                    occurrence_count=occ,
                    is_recurring_gap=is_recurring,
                    gap_severity=severity,
                    sample_queries=unique_queries,
                    domains=domains_hit,
                    max_similarity_observed=round(max_sim, 4),
                    avg_confidence_score=avg_conf,
                    resolution_paths=res_paths,
                    recommended_action=action,
                )
            )

        knowledge_gaps.sort(key=lambda g: (g.is_recurring_gap, g.occurrence_count, -g.avg_confidence_score), reverse=True)

        top_docs = [{"document_name": name, "reference_count": cnt} for name, cnt in doc_counter.most_common(10)]

        return AnalyticsReportResponse(
            total_queries=total,
            answered_queries=answered_cnt,
            unanswered_queries=unanswered_cnt,
            low_confidence_queries=low_conf_cnt,
            clarification_queries=clarify_cnt,
            clarification_rate=round(clarify_cnt / total, 4),
            avg_confidence_score=round(sum(conf_values) / total, 4),
            avg_top_similarity=round(sum(sim_values) / len(sim_values), 4) if sim_values else 0.0,
            avg_response_time_ms=round(sum(latency_values) / total, 2),
            by_domain=dict(by_domain),
            by_query_type=dict(by_query_type),
            by_confidence_level=dict(by_conf_level),
            by_resolution_status=dict(by_res_status),
            confidence_trend=trend,
            recurring_themes=recurring_themes,
            top_referenced_documents=top_docs,
            unanswered_and_low_confidence=unanswered_or_low[:20],
            knowledge_gaps=knowledge_gaps,
            applied_filters={
                k: v
                for k, v in {
                    "domain": domain,
                    "query_type": query_type,
                    "confidence_level": confidence_level,
                    "resolution_status": resolution_status,
                    "start_date": start_date,
                    "end_date": end_date,
                }.items()
                if v is not None
            },
        )
