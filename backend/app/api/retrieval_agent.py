"""REST API endpoint for Milestone 2.2 Retrieval Agent."""

from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.agents.retrieval_agent import (
    RetrievalAgent,
    RetrievalAgentRequest,
    RetrievalAgentResponse,
)

router = APIRouter(prefix="/api/agents", tags=["retrieval-agent"])

_RETRIEVAL_AGENT: Optional[RetrievalAgent] = None


def get_retrieval_agent() -> RetrievalAgent:
    """Return cached RetrievalAgent singleton (reads KNOWLEDGE_BASE_DB_PATH dynamically)."""
    global _RETRIEVAL_AGENT
    if _RETRIEVAL_AGENT is None:
        _RETRIEVAL_AGENT = RetrievalAgent()
    return _RETRIEVAL_AGENT


def handle_agent_retrieval(request: RetrievalAgentRequest) -> RetrievalAgentResponse:
    """Core synchronous handler for the Milestone 2.2 Retrieval Agent endpoint."""
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body cannot be null or empty.",
        )

    if not request.query or not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty or whitespace.",
        )

    agent = get_retrieval_agent()
    try:
        return agent.retrieve(
            query=request.query,
            query_type=request.query_type,
            normalized_query=request.normalized_query,
            classification_confidence=request.classification_confidence,
            routing_target=request.routing_target,
            key_entities=request.key_entities,
            detected_domain=request.detected_domain,
            domain=request.domain,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            session_id=request.session_id,
            log_to_db=request.log_to_db,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval Agent encountered an error: {str(exc)}",
        ) from exc


@router.post(
    "/retrieve",
    response_model=RetrievalAgentResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute Retrieval Agent Semantic Search (M2.2)",
    description=(
        "Accepts the user's original query along with M2.1 Query Understanding classification "
        "metadata, executes semantic vector search against the indexed SQLite knowledge base, "
        "applies Top-K ranking and minimum relevance threshold filtering, preserves document "
        "and chunk metadata, and returns a structured Pydantic response."
    ),
)
async def retrieve_agent_endpoint(request: RetrievalAgentRequest) -> RetrievalAgentResponse:
    """FastAPI route for Milestone 2.2 Retrieval Agent."""
    return handle_agent_retrieval(request)
