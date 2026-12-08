"""REST API endpoints for Milestone 3.2 Conversation Memory Agent."""

from typing import Dict, Optional
from fastapi import APIRouter

from backend.app.agents.conversation_memory import (
    ConversationMemoryAgent,
    SessionMemorySnapshot,
)

router = APIRouter(prefix="/api/memory", tags=["conversation-memory"])

_MEMORY_AGENT: Optional[ConversationMemoryAgent] = None


def get_conversation_memory_agent() -> ConversationMemoryAgent:
    """Return cached ConversationMemoryAgent singleton."""
    global _MEMORY_AGENT
    if _MEMORY_AGENT is None:
        _MEMORY_AGENT = ConversationMemoryAgent()
    return _MEMORY_AGENT


@router.get(
    "/session/{session_id}",
    response_model=SessionMemorySnapshot,
    summary="Inspect Conversation Memory for a Session (M3.2)",
)
def get_session_memory(session_id: str) -> SessionMemorySnapshot:
    """Return stored multi-turn conversation history and active entities for a session."""
    agent = get_conversation_memory_agent()
    return agent.get_session_snapshot(session_id)


@router.delete(
    "/session/{session_id}",
    summary="Clear Conversation Memory for a Session (M3.2)",
)
def clear_session_memory(session_id: str) -> Dict[str, str]:
    """Reset conversation history and any pending clarification for a session."""
    agent = get_conversation_memory_agent()
    agent.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}
