"""REST API endpoints for Milestone 4.1 Query Analytics and Knowledge Gap Detection."""

from typing import Dict, List, Optional
from fastapi import APIRouter, Query

from backend.app.agents.analytics_agent import (
    AnalyticsReportResponse,
    KnowledgeGapEntry,
    QueryAnalyticsAgent,
)

router = APIRouter(prefix="/api/analytics", tags=["query-analytics"])

_ANALYTICS_AGENT: Optional[QueryAnalyticsAgent] = None


def get_analytics_agent() -> QueryAnalyticsAgent:
    """Return cached QueryAnalyticsAgent singleton."""
    global _ANALYTICS_AGENT
    if _ANALYTICS_AGENT is None:
        _ANALYTICS_AGENT = QueryAnalyticsAgent()
    return _ANALYTICS_AGENT


@router.get(
    "/summary",
    response_model=AnalyticsReportResponse,
    summary="Get Query Analytics and Knowledge Gap Report (M4.1)",
)
def get_analytics_summary(
    domain: Optional[str] = Query(default=None),
    query_type: Optional[str] = Query(default=None),
    confidence_level: Optional[str] = Query(default=None),
    resolution_status: Optional[str] = Query(default=None),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    min_gap_repeats: int = Query(default=2, ge=1, le=20),
) -> AnalyticsReportResponse:
    """Return filtered analytics metrics, confidence trends, themes, and detected knowledge gaps."""
    return get_analytics_agent().get_analytics_report(
        domain=domain,
        query_type=query_type,
        confidence_level=confidence_level,
        resolution_status=resolution_status,
        start_date=start_date,
        end_date=end_date,
        min_gap_repeats=min_gap_repeats,
    )


@router.get(
    "/gaps",
    response_model=List[KnowledgeGapEntry],
    summary="List Detected Knowledge Base Gaps (M4.1)",
)
def get_knowledge_gaps(
    domain: Optional[str] = Query(default=None),
    min_gap_repeats: int = Query(default=2, ge=1, le=20),
) -> List[KnowledgeGapEntry]:
    """Return detected knowledge gaps ordered by severity and frequency."""
    return get_analytics_agent().get_analytics_report(
        domain=domain,
        min_gap_repeats=min_gap_repeats,
    ).knowledge_gaps


@router.delete(
    "/events",
    summary="Clear Logged Analytics Events (M4.1)",
)
def clear_analytics_events() -> Dict[str, int]:
    """Clear analytics events while keeping the permanent knowledge base untouched."""
    deleted = get_analytics_agent().clear_events()
    return {"deleted_events": deleted}
