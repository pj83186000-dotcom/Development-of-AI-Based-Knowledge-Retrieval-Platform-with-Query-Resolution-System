"""REST API endpoint for Milestone 3.1 Clarification Agent."""

from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.agents.clarification_agent import (
    ClarificationAgent,
    ClarificationRequest,
    ClarificationResponse,
    PendingClarification,
)
from backend.app.api.query_understanding import get_query_understanding_agent

router = APIRouter(prefix="/api/agents", tags=["clarification-agent"])

_CLARIFICATION_AGENT: Optional[ClarificationAgent] = None


def get_clarification_agent() -> ClarificationAgent:
    """Return cached ClarificationAgent singleton."""
    global _CLARIFICATION_AGENT
    if _CLARIFICATION_AGENT is None:
        _CLARIFICATION_AGENT = ClarificationAgent(
            understanding_agent=get_query_understanding_agent()
        )
    return _CLARIFICATION_AGENT


@router.post(
    "/clarify",
    response_model=ClarificationResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze Ambiguity or Resolve Clarification (M3.1)",
)
def clarify_query_endpoint(request: ClarificationRequest) -> ClarificationResponse:
    """Detect ambiguity/incompleteness or combine a clarification reply into a refined query."""
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body cannot be null.",
        )

    agent = get_clarification_agent()
    pending = agent.get_pending(request.session_id)

    # If user supplied clarification_response (or session has a pending clarification)
    if request.clarification_response is not None:
        base_query = pending.original_query if pending else request.query
        reason = pending.ambiguity_reason if pending else agent.analyze_query(base_query).ambiguity_reason
        resolution = agent.combine_clarification(
            original_query=base_query,
            clarification_response=request.clarification_response,
            ambiguity_reason=reason,
        )
        if not resolution.still_requires_clarification:
            agent.clear_pending(request.session_id)
        return ClarificationResponse(
            session_id=request.session_id,
            original_query=base_query,
            requires_clarification=resolution.still_requires_clarification,
            ambiguity_reason=reason if resolution.still_requires_clarification else agent.analyze_query(resolution.refined_query, has_resolved_context=True).ambiguity_reason,
            clarification_question=resolution.follow_up_question,
            refined_query=resolution.refined_query if not resolution.still_requires_clarification else None,
            diagnostic=resolution.reason,
        )

    analysis = agent.analyze_query(
        query=request.query,
        available_domains=request.available_domains,
    )
    if analysis.requires_clarification and request.session_id and analysis.clarification_question:
        agent.set_pending(
            PendingClarification(
                session_id=request.session_id,
                original_query=analysis.original_query,
                clarification_question=analysis.clarification_question,
                ambiguity_reason=analysis.ambiguity_reason,
                sub_queries=analysis.sub_queries,
                suggested_options=analysis.suggested_options,
            )
        )

    return ClarificationResponse(
        session_id=request.session_id,
        original_query=analysis.original_query,
        requires_clarification=analysis.requires_clarification,
        ambiguity_reason=analysis.ambiguity_reason,
        clarification_question=analysis.clarification_question,
        suggested_options=analysis.suggested_options,
        is_multipart=analysis.is_multipart,
        sub_queries=analysis.sub_queries,
        can_resolve_together=analysis.can_resolve_together,
        refined_query=None if analysis.requires_clarification else request.query,
        diagnostic=analysis.diagnostic,
    )
