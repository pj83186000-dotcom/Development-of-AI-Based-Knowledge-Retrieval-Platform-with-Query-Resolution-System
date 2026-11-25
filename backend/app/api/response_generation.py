"""REST API endpoint for Milestone 2.3 Response Generation Agent."""

from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.agents.response_generation import (
    ResponseGenerationAgent,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)

router = APIRouter(prefix="/api/agents", tags=["response-generation-agent"])

_RESPONSE_GEN_AGENT: Optional[ResponseGenerationAgent] = None


def get_response_generation_agent() -> ResponseGenerationAgent:
    """Return cached ResponseGenerationAgent singleton."""
    global _RESPONSE_GEN_AGENT
    if _RESPONSE_GEN_AGENT is None:
        _RESPONSE_GEN_AGENT = ResponseGenerationAgent()
    return _RESPONSE_GEN_AGENT


def handle_response_generation(
    request: ResponseGenerationRequest,
) -> ResponseGenerationResponse:
    """Core synchronous handler for the Milestone 2.3 Response Generation Agent endpoint."""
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

    agent = get_response_generation_agent()
    try:
        return agent.generate_response(
            query=request.query,
            query_type=request.query_type,
            retrieved_chunks=request.retrieved_chunks,
            relevance_scores=request.relevance_scores,
            source_metadata=request.source_metadata,
            has_sufficient_context=request.has_sufficient_context,
            retrieval_status=request.retrieval_status,
            retrieval_explanation=request.retrieval_explanation,
            min_relevance_threshold=request.min_relevance_threshold,
            session_id=request.session_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Response Generation Agent encountered an error: {str(exc)}",
        ) from exc


@router.post(
    "/generate",
    response_model=ResponseGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Grounded Cited Response from Retrieved Context (M2.3)",
    description=(
        "Accepts the user's original query, M2.1 query classification, and M2.2 retrieved "
        "chunks, relevance scores, and source metadata. Synthesizes a grounded response "
        "strictly constrained to the supplied context, attaches verifiable citations, and "
        "returns a transparent application-level confidence indicator."
    ),
)
async def generate_response_endpoint(
    request: ResponseGenerationRequest,
) -> ResponseGenerationResponse:
    """FastAPI route for Milestone 2.3 Response Generation Agent."""
    return handle_response_generation(request)
