"""Conversation Memory Agent (CMA) module for Milestone 3.2.

Maintains multi-turn session history in dedicated SQLite tables isolated from
the permanent document knowledge base, selects only relevant prior turns,
resolves follow-up references without requiring users to restate prior context,
prevents irrelevant/excessive history bloat, and flags missing prior context.
"""

import json
import re
import sqlite3
import uuid
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from backend.app.agents.clarification_agent import AmbiguityReason, PendingClarification
from backend.app.agents.query_understanding import (
    QueryUnderstandingAgent,
    extract_topic_terms as _extract_topic_terms,
    has_dangling_pronoun,
)
from backend.app.database.connection import get_connection, init_db

_PRONOUN_RE = re.compile(r"\b(it|this|that|they|them|these|those|its|their)\b", re.IGNORECASE)
_FOLLOWUP_PHRASE_RE = re.compile(
    r"^\s*(?:and|also|what about|how about|tell me more|more details|explain more|"
    r"can you elaborate|same for|compare that|what else|why|how)\b",
    re.IGNORECASE,
)


class ReferencedDocument(BaseModel):
    """Document and chunk IDs cited in a conversation turn."""
    document_id: str
    document_name: str
    chunk_ids: List[str] = Field(default_factory=list)


class ConversationTurnRecord(BaseModel):
    """Stored turn record in conversation memory."""
    id: str
    session_id: str
    turn_index: int
    user_query: str
    resolved_query: str
    clarification_question: Optional[str] = None
    clarification_response: Optional[str] = None
    assistant_response: Optional[str] = None
    query_type: Optional[str] = None
    domain: Optional[str] = None
    entities: List[str] = Field(default_factory=list)
    referenced_documents: List[ReferencedDocument] = Field(default_factory=list)
    has_sufficient_evidence: bool = False
    created_at: Optional[str] = None


class MemoryContextResult(BaseModel):
    """Resolved context returned by ConversationMemoryAgent for the current query."""
    session_id: str
    original_query: str
    resolved_query: str
    context_used: bool = False
    is_followup: bool = False
    topic_switched: bool = False
    missing_prior_context: bool = False
    inferred_domain: Optional[str] = None
    active_entities: List[str] = Field(default_factory=list)
    referenced_documents: List[str] = Field(default_factory=list)
    relevant_turns: List[ConversationTurnRecord] = Field(default_factory=list)
    context_summary: Optional[str] = None


class SessionMemorySnapshot(BaseModel):
    """Complete view of a conversation session's stored memory."""
    session_id: str
    turn_count: int
    active_domain: Optional[str] = None
    active_entities: List[str] = Field(default_factory=list)
    pending_clarification: Optional[PendingClarification] = None
    turns: List[ConversationTurnRecord] = Field(default_factory=list)


class ConversationMemoryAgent:
    """Milestone 3.2 Conversation Memory Agent.

    Time Complexity: O(T * E + C) where T <= max_stored_turns (20) is the number of
    stored turns retrieved for the session, E is average entities/tokens per turn,
    and C <= max_context_chars (800) is the bounded context summary size.
    Space Complexity: O(T + C) per session lookup; permanent KB vector tables are never queried.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        max_stored_turns: int = 20,
        max_context_turns: int = 3,
        max_context_chars: int = 600,
        understanding_agent: Optional[QueryUnderstandingAgent] = None,
    ):
        self.db_path = db_path
        self.max_stored_turns = max_stored_turns
        self.max_context_turns = max_context_turns
        self.max_context_chars = max_context_chars
        self._qua = understanding_agent or QueryUnderstandingAgent(use_embeddings=False)

    def _get_conn(self) -> sqlite3.Connection:
        conn = get_connection(self.db_path)
        # Ensure conversation tables exist even on older pre-M3 SQLite files
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='conversation_turns'"
        ).fetchone()
        if row is None:
            conn.close()
            init_db(self.db_path)
            conn = get_connection(self.db_path)
        return conn

    def _ensure_session_row(self, conn: sqlite3.Connection, session_id: str) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO conversation_sessions (session_id)
            VALUES (?)
            """,
            (session_id,),
        )

    def save_pending_clarification(self, pending: PendingClarification) -> None:
        conn = self._get_conn()
        try:
            self._ensure_session_row(conn, pending.session_id)
            conn.execute(
                """
                UPDATE conversation_sessions
                SET pending_original_query = ?,
                    pending_clarification_question = ?,
                    pending_ambiguity_reason = ?,
                    pending_sub_queries_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                """,
                (
                    pending.original_query,
                    pending.clarification_question,
                    pending.ambiguity_reason.value,
                    json.dumps(pending.sub_queries),
                    pending.session_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_pending_clarification(self, session_id: Optional[str]) -> Optional[PendingClarification]:
        if not session_id:
            return None
        conn = self._get_conn()
        try:
            row = conn.execute(
                """
                SELECT session_id, pending_original_query, pending_clarification_question,
                       pending_ambiguity_reason, pending_sub_queries_json
                FROM conversation_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if not row or not row["pending_original_query"]:
                return None
            return PendingClarification(
                session_id=row["session_id"],
                original_query=row["pending_original_query"],
                clarification_question=row["pending_clarification_question"] or "",
                ambiguity_reason=AmbiguityReason(row["pending_ambiguity_reason"] or "unclear_terminology"),
                sub_queries=json.loads(row["pending_sub_queries_json"] or "[]"),
            )
        finally:
            conn.close()

    def clear_pending_clarification(self, session_id: Optional[str]) -> None:
        if not session_id:
            return
        conn = self._get_conn()
        try:
            conn.execute(
                """
                UPDATE conversation_sessions
                SET pending_original_query = NULL,
                    pending_clarification_question = NULL,
                    pending_ambiguity_reason = NULL,
                    pending_sub_queries_json = '[]',
                    updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                """,
                (session_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def record_turn(
        self,
        session_id: str,
        user_query: str,
        resolved_query: str,
        assistant_response: Optional[str] = None,
        query_type: Optional[str] = None,
        domain: Optional[str] = None,
        entities: Optional[List[str]] = None,
        referenced_documents: Optional[List[ReferencedDocument]] = None,
        has_sufficient_evidence: bool = False,
        clarification_question: Optional[str] = None,
        clarification_response: Optional[str] = None,
    ) -> ConversationTurnRecord:
        """Persist a conversation turn in SQLite, separated from permanent KB tables."""
        extracted_entities = list(entities or [])
        if not extracted_entities:
            extracted_entities = self._qua._extract_entities(resolved_query) or _extract_topic_terms(resolved_query)[:6]

        inferred_domain = domain or self._qua._detect_domain(extracted_entities)
        clipped_answer = (assistant_response or "")[:1000] if assistant_response else None

        conn = self._get_conn()
        try:
            self._ensure_session_row(conn, session_id)
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) AS max_idx FROM conversation_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_idx = int(row["max_idx"]) + 1
            turn_id = f"trn_{uuid.uuid4().hex[:12]}"
            docs_payload = [d.model_dump() for d in (referenced_documents or [])]

            conn.execute(
                """
                INSERT INTO conversation_turns (
                    id, session_id, turn_index, user_query, resolved_query,
                    clarification_question, clarification_response, assistant_response,
                    query_type, domain, entities_json, referenced_documents_json,
                    has_sufficient_evidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn_id,
                    session_id,
                    next_idx,
                    user_query,
                    resolved_query,
                    clarification_question,
                    clarification_response,
                    clipped_answer,
                    query_type,
                    inferred_domain,
                    json.dumps(extracted_entities),
                    json.dumps(docs_payload),
                    1 if has_sufficient_evidence else 0,
                ),
            )
            conn.execute(
                """
                UPDATE conversation_sessions
                SET active_domain = COALESCE(?, active_domain),
                    active_entities_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                """,
                (inferred_domain, json.dumps(extracted_entities[:8]), session_id),
            )
            conn.commit()
            return ConversationTurnRecord(
                id=turn_id,
                session_id=session_id,
                turn_index=next_idx,
                user_query=user_query,
                resolved_query=resolved_query,
                clarification_question=clarification_question,
                clarification_response=clarification_response,
                assistant_response=clipped_answer,
                query_type=query_type,
                domain=inferred_domain,
                entities=extracted_entities,
                referenced_documents=list(referenced_documents or []),
                has_sufficient_evidence=has_sufficient_evidence,
            )
        finally:
            conn.close()

    def get_session_turns(self, session_id: str, limit: Optional[int] = None) -> List[ConversationTurnRecord]:
        """Retrieve recent turns for a session in chronological order."""
        eff_limit = limit or self.max_stored_turns
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM conversation_turns
                    WHERE session_id = ?
                    ORDER BY turn_index DESC
                    LIMIT ?
                ) sub
                ORDER BY turn_index ASC
                """,
                (session_id, eff_limit),
            ).fetchall()
            turns: List[ConversationTurnRecord] = []
            for r in rows:
                raw_docs = json.loads(r["referenced_documents_json"] or "[]")
                turns.append(
                    ConversationTurnRecord(
                        id=r["id"],
                        session_id=r["session_id"],
                        turn_index=r["turn_index"],
                        user_query=r["user_query"],
                        resolved_query=r["resolved_query"],
                        clarification_question=r["clarification_question"],
                        clarification_response=r["clarification_response"],
                        assistant_response=r["assistant_response"],
                        query_type=r["query_type"],
                        domain=r["domain"],
                        entities=json.loads(r["entities_json"] or "[]"),
                        referenced_documents=[ReferencedDocument(**d) for d in raw_docs],
                        has_sufficient_evidence=bool(r["has_sufficient_evidence"]),
                        created_at=str(r["created_at"]) if r["created_at"] else None,
                    )
                )
            return turns
        finally:
            conn.close()

    def get_session_snapshot(self, session_id: str) -> SessionMemorySnapshot:
        turns = self.get_session_turns(session_id)
        pending = self.get_pending_clarification(session_id)
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT active_domain, active_entities_json FROM conversation_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            active_domain = row["active_domain"] if row else None
            active_entities = json.loads(row["active_entities_json"] or "[]") if row else []
        finally:
            conn.close()

        return SessionMemorySnapshot(
            session_id=session_id,
            turn_count=len(turns),
            active_domain=active_domain,
            active_entities=active_entities,
            pending_clarification=pending,
            turns=turns,
        )

    def clear_session(self, session_id: str) -> None:
        conn = self._get_conn()
        try:
            conn.execute("DELETE FROM conversation_turns WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM conversation_sessions WHERE session_id = ?", (session_id,))
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _is_followup_reference(query: str) -> bool:
        stripped = (query or "").strip()
        if not stripped:
            return False
        if has_dangling_pronoun(stripped):
            return True
        if _FOLLOWUP_PHRASE_RE.match(stripped) and len(stripped.split()) <= 8:
            return True
        return False

    def _build_bounded_summary(self, turns: List[ConversationTurnRecord]) -> str:
        """Build a concise, bounded summary of relevant prior turns without citation/boilerplate bloat."""
        lines: List[str] = []
        total_chars = 0
        for t in turns[-self.max_context_turns:]:
            docs = ", ".join(d.document_name for d in t.referenced_documents[:2])
            clean_resp = re.sub(r"\[Doc:[^\]]+\]", "", t.assistant_response or "")
            snippet = re.sub(r"\s+", " ", clean_resp)[:150].strip()
            entry = f"Turn {t.turn_index} Q: {t.resolved_query}"
            if docs:
                entry += f" [Docs: {docs}]"
            if snippet:
                entry += f" -> A: {snippet}"
            if total_chars + len(entry) > self.max_context_chars:
                break
            lines.append(entry)
            total_chars += len(entry) + 1
        return "\n".join(lines)

    def resolve_context(self, session_id: Optional[str], current_query: str) -> MemoryContextResult:
        """Select relevant prior turns, resolve follow-ups, and prevent irrelevant history bloat."""
        cleaned_q = (current_query or "").strip()
        if not session_id or not cleaned_q:
            is_ref = self._is_followup_reference(cleaned_q)
            return MemoryContextResult(
                session_id=session_id or "",
                original_query=current_query,
                resolved_query=current_query,
                is_followup=is_ref,
                missing_prior_context=is_ref,
            )

        history = self.get_session_turns(session_id)
        cur_entities = self._qua._extract_entities(cleaned_q)
        cur_domain = self._qua._detect_domain(cur_entities) if cur_entities else None
        cur_terms = set(_extract_topic_terms(cleaned_q))
        has_followup_marker = self._is_followup_reference(cleaned_q)

        # Case 1: Empty history
        if not history:
            return MemoryContextResult(
                session_id=session_id,
                original_query=current_query,
                resolved_query=current_query,
                is_followup=has_followup_marker,
                missing_prior_context=has_followup_marker and not cur_entities,
            )

        # Score prior turns for relevance (filtering out unrelated topics/domains)
        scored_turns: List[tuple[float, ConversationTurnRecord]] = []
        for idx, turn in enumerate(history):
            turn_terms = set(turn.entities) | set(_extract_topic_terms(turn.resolved_query))
            overlap = len(cur_terms & turn_terms)
            recency_bonus = (idx + 1) / len(history)

            # Hard domain mismatch -> ignore turn (topic switch protection)
            if cur_domain and turn.domain and cur_domain != turn.domain:
                continue

            if overlap > 0:
                scored_turns.append((overlap * 2.0 + recency_bonus, turn))
            elif has_followup_marker and turn.has_sufficient_evidence:
                # Only link follow-up markers to recent grounded turns (or turns with entities)
                scored_turns.append((recency_bonus, turn))

        # Check if user explicitly switched to a different topic/domain without follow-up cues
        last_turn = history[-1]
        domain_switched = bool(cur_domain and last_turn.domain and cur_domain != last_turn.domain)

        if not scored_turns:
            # Current query uses a dangling pronoun/follow-up, but prior turns lacked grounded context
            if has_followup_marker and not cur_entities:
                return MemoryContextResult(
                    session_id=session_id,
                    original_query=current_query,
                    resolved_query=current_query,
                    is_followup=True,
                    topic_switched=domain_switched,
                    missing_prior_context=True,
                )
            return MemoryContextResult(
                session_id=session_id,
                original_query=current_query,
                resolved_query=current_query,
                context_used=False,
                is_followup=False,
                topic_switched=True,
            )

        # Keep only top relevant turns in chronological order (max_context_turns)
        scored_turns.sort(key=lambda item: item[0], reverse=True)
        selected = sorted(
            [t for _, t in scored_turns[: self.max_context_turns]],
            key=lambda t: t.turn_index,
        )
        anchor_turn = selected[-1]

        # Collect active entities and referenced docs from selected turns
        active_entities: List[str] = []
        seen_ent: Set[str] = set()
        ref_docs: List[str] = []
        seen_docs: Set[str] = set()
        for t in selected:
            for e in t.entities:
                if e not in seen_ent:
                    seen_ent.add(e)
                    active_entities.append(e)
            for d in t.referenced_documents:
                if d.document_name not in seen_docs:
                    seen_docs.add(d.document_name)
                    ref_docs.append(d.document_name)

        # Rewrite follow-up query when it contains a dangling pronoun or omits explicit topic/entities
        resolved_query = current_query
        if has_followup_marker:
            missing_entities = [e for e in anchor_turn.entities if e not in cur_entities]
            topic_terms = missing_entities[:2] or (
                _extract_topic_terms(anchor_turn.resolved_query)[:3] if not cur_entities else []
            )
            if has_dangling_pronoun(cleaned_q) and topic_terms:
                topic_phrase = " ".join(topic_terms)
                resolved_query = _PRONOUN_RE.sub(topic_phrase, cleaned_q, count=1)
            elif not cur_entities:
                if not topic_terms:
                    return MemoryContextResult(
                        session_id=session_id,
                        original_query=current_query,
                        resolved_query=current_query,
                        is_followup=True,
                        missing_prior_context=True,
                    )
                resolved_query = f"{cleaned_q.rstrip('?.!')} regarding {' '.join(topic_terms)}?"

        summary = self._build_bounded_summary(selected)
        return MemoryContextResult(
            session_id=session_id,
            original_query=current_query,
            resolved_query=resolved_query,
            context_used=True,
            is_followup=has_followup_marker,
            topic_switched=False,
            missing_prior_context=False,
            inferred_domain=cur_domain or anchor_turn.domain,
            active_entities=active_entities[:8],
            referenced_documents=ref_docs,
            relevant_turns=selected,
            context_summary=summary,
        )
