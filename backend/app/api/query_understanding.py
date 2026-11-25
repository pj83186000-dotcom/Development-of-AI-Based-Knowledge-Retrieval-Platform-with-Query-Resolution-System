"""REST API endpoint for Milestone 2.1 Query Understanding Agent."""

from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.agents.query_understanding import (
    QueryUnderstandingAgent,
    QueryUnderstandingRequest,
    QueryUnderstandingResult,
)

router = APIRouter(prefix="/api/query", tags=["query-understanding"])

# Singleton agent instance for request handling
_AGENT_INSTANCE: Optional[QueryUnderstandingAgent] = None


def get_query_understanding_agent() -> QueryUnderstandingAgent:
    """Return cached QueryUnderstandingAgent singleton."""
    global _AGENT_INSTANCE
    if _AGENT_INSTANCE is None:
        _AGENT_INSTANCE = QueryUnderstandingAgent(use_embeddings=True)
    return _AGENT_INSTANCE


@router.post(
    "/understand",
    response_model=QueryUnderstandingResult,
    status_code=status.HTTP_200_OK,
    summary="Analyze and Classify Query Intent (M2.1)",
    description=(
        "Analyzes a natural language query, extracts domain entities, and classifies "
        "intent into exactly one of four categories: Factual, Procedural, Comparative, "
        "or Ambiguous. Routes factual, procedural, and comparative queries to the "
        "Retrieval Agent, and marks ambiguous queries for clarification handling."
    ),
)
def understand_query_endpoint(payload: QueryUnderstandingRequest) -> QueryUnderstandingResult:
    """Analyze query intent and generate structured routing metadata."""
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body cannot be null or empty.",
        )
    
    agent = get_query_understanding_agent()
    try:
        result = agent.understand_query(
            query=payload.query,
            session_id=payload.session_id,
            domain_hint=payload.domain_hint,
        )
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query Understanding Agent encountered an error: {str(exc)}",
        ) from exc
