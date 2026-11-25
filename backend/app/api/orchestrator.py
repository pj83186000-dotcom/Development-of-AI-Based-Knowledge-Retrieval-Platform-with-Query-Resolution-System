"""REST API endpoint for Milestone 2.4 Query Resolution Orchestration Layer."""

from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.agents.orchestrator import (
    OrchestrationRequest,
    OrchestrationResponse,
    QueryResolutionOrchestrator,
)
from backend.app.api.query_understanding import get_query_understanding_agent
from backend.app.api.response_generation import get_response_generation_agent
from backend.app.api.retrieval_agent import get_retrieval_agent

router = APIRouter(prefix="/api/query", tags=["orchestration"])

# Module-level cached orchestrator reusing all three shared agent singletons
_ORCHESTRATOR_INSTANCE: Optional[QueryResolutionOrchestrator] = None


def get_orchestrator() -> QueryResolutionOrchestrator:
    """Return cached QueryResolutionOrchestrator singleton (avoids reloading models)."""
    global _ORCHESTRATOR_INSTANCE
    if _ORCHESTRATOR_INSTANCE is None:
        _ORCHESTRATOR_INSTANCE = QueryResolutionOrchestrator(
            query_understanding_agent=get_query_understanding_agent(),
            retrieval_agent=get_retrieval_agent(),
            response_generation_agent=get_response_generation_agent(),
        )
    return _ORCHESTRATOR_INSTANCE


def handle_query_resolution(request: OrchestrationRequest) -> OrchestrationResponse:
    """Core synchronous handler for POST /api/query/resolve."""
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body cannot be null or empty.",
        )

    if not request.query or not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty or whitespace.",
        )

    try:
        orchestrator = get_orchestrator()
        return orchestrator.resolve_query(
            query=request.query,
            domain=request.domain,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            session_id=request.session_id,
            log_to_db=request.log_to_db,
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Query resolution failed due to an unexpected internal error.",
        )


@router.post(
    "/resolve",
    response_model=OrchestrationResponse,
    status_code=status.HTTP_200_OK,
    summary="End-to-End Multi-Agent Query Resolution (M2.4)",
    description=(
        "Executes the complete Milestone 2 pipeline sequentially: "
        "Query Understanding (M2.1) -> Retrieval (M2.2) -> Response Generation (M2.3). "
        "Ambiguous queries stop immediately and return clarification_required for Milestone 3."
    ),
)
async def resolve_query_endpoint(request: OrchestrationRequest) -> OrchestrationResponse:
    """FastAPI route for Milestone 2.4 Orchestration Layer."""
    return handle_query_resolution(request)
