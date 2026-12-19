"""Query Resolution Orchestration Layer for Milestone 2, Milestone 3, and Milestone 4.

Connects all specialized agents sequentially:
    Conversation Memory (M3.2) -> Query Understanding (M2.1) ->
    Clarification Gate (M3.1) -> Retrieval (M2.2) -> Response Generation (M2.3) ->
    Conversation Memory Update (M3.2) -> Query Analytics & Gap Tracking (M4.1) -> Final Response
"""

import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.app.agents.analytics_agent import QueryAnalyticsAgent
from backend.app.agents.clarification_agent import (
    ClarificationAgent,
    PendingClarification,
)
from backend.app.agents.conversation_memory import (
    ConversationMemoryAgent,
    MemoryContextResult,
    ReferencedDocument,
)
from backend.app.agents.query_understanding import (
    QueryType,
    QueryUnderstandingAgent,
    QueryUnderstandingResult,
)
from backend.app.agents.response_generation import (
    ConfidenceIndicator,
    ConfidenceLevel,
    GenerationStatus,
    GroundednessStatus,
    ResponseGenerationAgent,
    SourceCitation,
)
from backend.app.agents.retrieval_agent import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    RetrievalAgent,
    RetrievalAgentResponse,
    RetrievalStatus,
    RetrievedPassage,
    SourceMetadata,
)


class OrchestrationError(BaseModel):
    """Safe, standardized error metadata without exposing internal stack traces."""
    stage: str = Field(..., description="Pipeline stage where the error occurred")
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="User-safe error description")


class OrchestrationRequest(BaseModel):
    """Input payload for the end-to-end orchestration endpoint."""
    query: str = Field(..., description="Natural-language user query or follow-up")
    domain: Optional[str] = Field(default=None, description="Optional domain filter")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    similarity_threshold: float = Field(default=DEFAULT_SIMILARITY_THRESHOLD, ge=-1.0, le=1.0)
    session_id: Optional[str] = Field(default=None, description="Session ID for multi-turn memory & clarification")
    clarification_response: Optional[str] = Field(
        default=None,
        description="Optional explicit reply to a pending clarification question",
    )
    use_memory: bool = Field(default=True, description="Whether to consult and update session conversation memory")
    log_to_db: bool = Field(default=True)


class OrchestrationResponse(BaseModel):
    """Standardized final response emitted by the Orchestration Layer."""
    original_query: str
    resolved_query: Optional[str] = None
    query_classification: Optional[QueryUnderstandingResult] = None
    retrieved_sources: List[SourceMetadata] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedPassage] = Field(default_factory=list)
    num_retrieved_sources: int = Field(default=0, ge=0)
    retrieval_status: Optional[RetrievalStatus] = None
    generated_answer: Optional[str] = None
    citations: List[SourceCitation] = Field(default_factory=list)
    confidence: Optional[ConfidenceIndicator] = None
    generation_status: GenerationStatus
    groundedness_status: GroundednessStatus
    clarification_required: bool = False
    clarification_message: Optional[str] = None
    clarification_question: Optional[str] = None
    ambiguity_reason: Optional[str] = None
    suggested_options: List[str] = Field(default_factory=list)
    is_multipart: bool = False
    sub_queries: List[str] = Field(default_factory=list)
    memory_context_used: bool = False
    memory_turns_used: int = 0
    active_topics: List[str] = Field(default_factory=list)
    missing_prior_context: bool = False
    has_sufficient_evidence: bool = False
    missing_information_note: Optional[str] = None
    unavailable_message: Optional[str] = None
    error: Optional[OrchestrationError] = None
    session_id: Optional[str] = None
    response_time_ms: Optional[float] = Field(default=None, ge=0.0)


class QueryResolutionOrchestrator:
    """Sequential multi-agent orchestrator connecting M2.1-M2.4 and M3.1-M3.2.

    Execution order & complexity:
        1. Validation: O(1)
        2. Pending clarification / Conversation Memory (M3.1/M3.2): O(T * E) where T <= 20
        3. Query Understanding (M2.1): O(L * P + d) using cached MiniLM & anchor vectors
        4. Clarification Gate (M3.1): O(L + M * P)
        5. Retrieval (M2.2): O(N * d + N + K log K) per query / sub-query
        6. Response Generation (M2.3): O(C + U log U)
        7. Memory persistence (M3.2): O(1) SQLite turn insert
    """

    def __init__(
        self,
        query_understanding_agent: Optional[QueryUnderstandingAgent] = None,
        retrieval_agent: Optional[RetrievalAgent] = None,
        response_generation_agent: Optional[ResponseGenerationAgent] = None,
        clarification_agent: Optional[ClarificationAgent] = None,
        conversation_memory_agent: Optional[ConversationMemoryAgent] = None,
        analytics_agent: Optional[QueryAnalyticsAgent] = None,
        db_path: Optional[str] = None,
    ):
        self.qua = query_understanding_agent or QueryUnderstandingAgent(use_embeddings=True)
        self.ra = retrieval_agent or RetrievalAgent(db_path=db_path)
        self.rga = response_generation_agent or ResponseGenerationAgent()
        self.ca = clarification_agent or ClarificationAgent(understanding_agent=self.qua)
        self.cma = conversation_memory_agent or ConversationMemoryAgent(
            db_path=db_path or self.ra.db_path,
            understanding_agent=self.qua,
        )
        self.aa = analytics_agent or QueryAnalyticsAgent(db_path=db_path or self.ra.db_path)

    def _record_analytics(
        self,
        enabled: bool,
        start_time: float,
        query_text: str,
        resolved_query: Optional[str],
        query_type: str,
        domain: str,
        resolution_path: str,
        clarification_required: bool = False,
        clarification_resolved: bool = False,
        has_sufficient_evidence: bool = False,
        confidence: Optional[ConfidenceIndicator] = None,
        retrieval: Optional[RetrievalAgentResponse] = None,
        citations: Optional[List[SourceCitation]] = None,
        topic_tags: Optional[List[str]] = None,
        session_id: Optional[str] = None,
    ) -> float:
        """Compute elapsed latency in ms and persist analytics safely when enabled."""
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        if not enabled or not query_text.strip():
            return elapsed_ms
        try:
            doc_seen: Dict[str, Dict[str, str]] = {}
            for c in (citations or []):
                if c.document_name and c.document_id not in doc_seen:
                    doc_seen[c.document_id] = {"document_id": c.document_id, "document_name": c.document_name}
            if not doc_seen and retrieval is not None:
                for m in retrieval.source_metadata:
                    if m.document_name and m.document_id not in doc_seen:
                        doc_seen[m.document_id] = {"document_id": m.document_id, "document_name": m.document_name}
            ref_docs = list(doc_seen.values())
            ref_chunks = [c.chunk_id for c in (citations or []) if c.chunk_id]
            if not ref_chunks and retrieval is not None:
                ref_chunks = [p.chunk_id for p in retrieval.retrieved_chunks if p.chunk_id]

            self.aa.record_query_event(
                query_text=query_text,
                resolved_query=resolved_query,
                query_type=query_type,
                domain=domain or "general",
                resolution_path=resolution_path,
                clarification_required=clarification_required,
                clarification_resolved=clarification_resolved,
                has_sufficient_evidence=has_sufficient_evidence,
                confidence_level=confidence.level.value if confidence else "unavailable",
                confidence_score=confidence.score if confidence else 0.0,
                top_similarity_score=max(0.0, float(retrieval.max_similarity_score)) if retrieval else 0.0,
                num_retrieved_chunks=retrieval.num_retrieved_chunks if retrieval else 0,
                response_time_ms=elapsed_ms,
                referenced_documents=ref_docs,
                referenced_chunks=ref_chunks,
                topic_tags=topic_tags or [],
                session_id=session_id,
            )
        except Exception:
            pass
        return elapsed_ms

    @staticmethod
    def _error_response(
        original_query: str,
        stage: str,
        code: str,
        message: str,
        generation_status: GenerationStatus,
        classification: Optional[QueryUnderstandingResult] = None,
        retrieved_sources: Optional[List[SourceMetadata]] = None,
        retrieval_status: Optional[RetrievalStatus] = None,
        error: Optional[OrchestrationError] = None,
        session_id: Optional[str] = None,
        response_time_ms: Optional[float] = None,
    ) -> OrchestrationResponse:
        sources = retrieved_sources or []
        return OrchestrationResponse(
            original_query=original_query,
            query_classification=classification,
            retrieved_sources=sources,
            num_retrieved_sources=len(sources),
            retrieval_status=retrieval_status,
            generated_answer=None,
            citations=[],
            confidence=None,
            generation_status=generation_status,
            groundedness_status=GroundednessStatus.NOT_APPLICABLE,
            clarification_required=False,
            has_sufficient_evidence=False,
            error=OrchestrationError(stage=stage, code=code, message=message),
            session_id=session_id,
            response_time_ms=response_time_ms,
        )

    @staticmethod
    def _looks_like_new_full_question(text: str) -> bool:
        stripped = (text or "").strip()
        words = stripped.split()
        return (
            len(words) >= 6
            and bool(
                stripped.lower().startswith(
                    ("what ", "how ", "compare ", "which ", "when ", "where ", "who ", "why ")
                )
            )
            and "?" in stripped
        )

    def _retrieve_multipart(
        self,
        sub_queries: List[str],
        classification: QueryUnderstandingResult,
        top_k: int,
        threshold: float,
        domain: Optional[str],
        session_id: Optional[str],
        log_to_db: bool,
    ) -> RetrievalAgentResponse:
        """Retrieve for each sub-query in a clear multi-part question and merge uniquely."""
        by_chunk_id: Dict[str, RetrievedPassage] = {}
        meta_by_chunk_id: Dict[str, SourceMetadata] = {}
        last_res: Optional[RetrievalAgentResponse] = None
        total_indexed = 0
        max_sim = -1.0

        for sub_q in sub_queries:
            sub_u = self.qua.understand_query(sub_q, session_id=session_id, domain_hint=domain)
            res = self.ra.retrieve_from_understanding(
                understanding=sub_u,
                top_k=top_k,
                similarity_threshold=threshold,
                domain=domain,
                session_id=session_id,
                log_to_db=log_to_db,
            )
            last_res = res
            total_indexed = max(total_indexed, res.total_indexed_chunks)
            max_sim = max(max_sim, res.max_similarity_score)
            for p, m in zip(res.retrieved_chunks, res.source_metadata):
                existing = by_chunk_id.get(p.chunk_id)
                if existing is None or p.similarity_score > existing.similarity_score:
                    by_chunk_id[p.chunk_id] = p
                    meta_by_chunk_id[p.chunk_id] = m

        if not by_chunk_id:
            if last_res is not None:
                return last_res
            return self.ra.retrieve_from_understanding(
                understanding=classification,
                top_k=top_k,
                similarity_threshold=threshold,
                domain=domain,
                session_id=session_id,
                log_to_db=log_to_db,
            )

        ranked = sorted(by_chunk_id.values(), key=lambda x: x.similarity_score, reverse=True)
        limit = min(len(ranked), max(top_k, len(sub_queries) * 2))
        ranked = ranked[:limit]
        final_passages: List[RetrievedPassage] = []
        final_scores: List[float] = []
        final_meta: List[SourceMetadata] = []
        for rank_idx, p in enumerate(ranked, start=1):
            final_passages.append(p.model_copy(update={"rank": rank_idx}))
            final_scores.append(p.similarity_score)
            final_meta.append(meta_by_chunk_id[p.chunk_id])

        return RetrievalAgentResponse(
            original_query=classification.original_query,
            query_type=classification.query_type,
            retrieved_chunks=final_passages,
            relevance_scores=final_scores,
            source_metadata=final_meta,
            num_retrieved_chunks=len(final_passages),
            has_sufficient_context=True,
            retrieval_status=RetrievalStatus.RETRIEVED,
            explanation=None,
            query_id=last_res.query_id if last_res else None,
            session_id=session_id,
            max_similarity_score=round(max_sim, 4),
            similarity_threshold=threshold,
            top_k=top_k,
            total_indexed_chunks=total_indexed,
            domain_filter=domain,
            classification_confidence=classification.confidence_score,
            message=f"Retrieved {len(final_passages)} passage(s) across {len(sub_queries)} sub-queries.",
        )

    def resolve_query(
        self,
        query: Any,
        domain: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        session_id: Optional[str] = None,
        clarification_response: Optional[str] = None,
        use_memory: bool = True,
        log_to_db: bool = True,
        log_analytics: Optional[bool] = None,
    ) -> OrchestrationResponse:
        """Execute Memory -> QUA -> Clarification Gate -> Retrieval -> Generation -> Memory -> Analytics."""
        start_time = time.perf_counter()
        eff_log_analytics = log_to_db if log_analytics is None else log_analytics
        if query is None or not isinstance(query, str) or not query.strip():
            return self._error_response(
                original_query="" if query is None else str(query),
                stage="validation",
                code="invalid_input",
                message="Query must be a non-empty natural-language string.",
                generation_status=GenerationStatus.INVALID_INPUT,
                session_id=session_id,
            )

        if len(query) > MAX_QUERY_LENGTH:
            return self._error_response(
                original_query=query[:MAX_QUERY_LENGTH],
                stage="validation",
                code="invalid_input",
                message=f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters.",
                generation_status=GenerationStatus.INVALID_INPUT,
                session_id=session_id,
            )

        if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= MAX_TOP_K):
            return self._error_response(
                original_query=query,
                stage="validation",
                code="invalid_input",
                message=f"top_k must be an integer between 1 and {MAX_TOP_K}.",
                generation_status=GenerationStatus.INVALID_INPUT,
                session_id=session_id,
            )

        if (
            not isinstance(similarity_threshold, (int, float))
            or isinstance(similarity_threshold, bool)
            or not (-1.0 <= float(similarity_threshold) <= 1.0)
        ):
            return self._error_response(
                original_query=query,
                stage="validation",
                code="invalid_input",
                message="similarity_threshold must be a number between -1.0 and 1.0.",
                generation_status=GenerationStatus.INVALID_INPUT,
                session_id=session_id,
            )

        threshold = float(similarity_threshold)
        effective_query = query.strip()
        used_clarification_question: Optional[str] = None
        used_clarification_reply: Optional[str] = None

        # --- Stage 1: Pending Clarification Merge (M3.1) ---
        pending: Optional[PendingClarification] = None
        if session_id:
            pending = self.ca.get_pending(session_id) or (
                self.cma.get_pending_clarification(session_id) if use_memory else None
            )

        if clarification_response is not None:
            base_q = pending.original_query if pending else query
            amb_reason = pending.ambiguity_reason if pending else self.ca.analyze_query(base_q).ambiguity_reason
            used_clarification_question = pending.clarification_question if pending else None
            used_clarification_reply = clarification_response.strip()
            resolution = self.ca.combine_clarification(
                original_query=base_q,
                clarification_response=clarification_response,
                ambiguity_reason=amb_reason,
            )
            if resolution.still_requires_clarification:
                elapsed_ms = self._record_analytics(
                    enabled=eff_log_analytics,
                    start_time=start_time,
                    query_text=query,
                    resolved_query=resolution.refined_query,
                    query_type=QueryType.AMBIGUOUS.value,
                    domain=domain or "general",
                    resolution_path="clarification_required",
                    clarification_required=True,
                    clarification_resolved=False,
                    has_sufficient_evidence=False,
                    session_id=session_id,
                )
                return OrchestrationResponse(
                    original_query=query,
                    resolved_query=resolution.refined_query,
                    retrieved_sources=[],
                    retrieved_chunks=[],
                    num_retrieved_sources=0,
                    retrieval_status=RetrievalStatus.CLARIFICATION_REQUIRED,
                    generated_answer=None,
                    citations=[],
                    confidence=None,
                    generation_status=GenerationStatus.CLARIFICATION_REQUIRED,
                    groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                    clarification_required=True,
                    clarification_message=resolution.follow_up_question,
                    clarification_question=resolution.follow_up_question,
                    ambiguity_reason=amb_reason.value,
                    has_sufficient_evidence=False,
                    error=None,
                    session_id=session_id,
                    response_time_ms=elapsed_ms,
                )
            effective_query = resolution.refined_query
            if session_id:
                self.ca.clear_pending(session_id)
                if use_memory:
                    self.cma.clear_pending_clarification(session_id)

        elif pending is not None:
            if self._looks_like_new_full_question(query):
                # User moved on to a fresh self-contained question
                self.ca.clear_pending(session_id)
                if use_memory:
                    self.cma.clear_pending_clarification(session_id)
            else:
                used_clarification_question = pending.clarification_question
                used_clarification_reply = query.strip()
                resolution = self.ca.combine_clarification(
                    original_query=pending.original_query,
                    clarification_response=query,
                    ambiguity_reason=pending.ambiguity_reason,
                )
                if resolution.still_requires_clarification:
                    elapsed_ms = self._record_analytics(
                        enabled=eff_log_analytics,
                        start_time=start_time,
                        query_text=query,
                        resolved_query=resolution.refined_query,
                        query_type=QueryType.AMBIGUOUS.value,
                        domain=domain or "general",
                        resolution_path="clarification_required",
                        clarification_required=True,
                        clarification_resolved=False,
                        has_sufficient_evidence=False,
                        session_id=session_id,
                    )
                    return OrchestrationResponse(
                        original_query=query,
                        resolved_query=resolution.refined_query,
                        retrieved_sources=[],
                        retrieved_chunks=[],
                        num_retrieved_sources=0,
                        retrieval_status=RetrievalStatus.CLARIFICATION_REQUIRED,
                        generated_answer=None,
                        citations=[],
                        confidence=None,
                        generation_status=GenerationStatus.CLARIFICATION_REQUIRED,
                        groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                        clarification_required=True,
                        clarification_message=resolution.follow_up_question,
                        clarification_question=resolution.follow_up_question,
                        ambiguity_reason=pending.ambiguity_reason.value,
                        has_sufficient_evidence=False,
                        error=None,
                        session_id=session_id,
                        response_time_ms=elapsed_ms,
                    )
                effective_query = resolution.refined_query
                self.ca.clear_pending(session_id)
                if use_memory:
                    self.cma.clear_pending_clarification(session_id)

        # --- Stage 2: Conversation Memory Context Resolution (M3.2) ---
        memory_ctx = MemoryContextResult(
            session_id=session_id or "",
            original_query=query,
            resolved_query=effective_query,
        )
        if session_id and use_memory:
            try:
                memory_ctx = self.cma.resolve_context(session_id=session_id, current_query=effective_query)
                effective_query = memory_ctx.resolved_query
            except Exception:
                memory_ctx = MemoryContextResult(
                    session_id=session_id,
                    original_query=query,
                    resolved_query=effective_query,
                )

        # --- Stage 3: M2.1 Query Understanding ---
        try:
            classification = self.qua.understand_query(
                query=effective_query,
                session_id=session_id,
                domain_hint=domain or memory_ctx.inferred_domain,
            )
        except Exception:
            return self._error_response(
                original_query=query,
                stage="query_understanding",
                code="classification_failed",
                message="Query classification failed due to an internal error.",
                generation_status=GenerationStatus.GENERATION_ERROR,
                session_id=session_id,
            )

        if (
            classification.confidence_score == 0.0
            and "classification fallback" in classification.reason.lower()
        ):
            return self._error_response(
                original_query=query,
                stage="query_understanding",
                code="classification_failed",
                message="Query classification could not be completed reliably.",
                generation_status=GenerationStatus.GENERATION_ERROR,
                classification=classification,
                session_id=session_id,
            )

        # --- Stage 4: M3.1 Clarification Gate ---
        clarification_analysis = self.ca.analyze_query(
            query=effective_query,
            understanding=classification,
            has_resolved_context=memory_ctx.context_used or (used_clarification_reply is not None),
            missing_prior_context=memory_ctx.missing_prior_context,
        )

        if clarification_analysis.requires_clarification:
            follow_up = (
                clarification_analysis.clarification_question
                or classification.clarification_message
                or "Your query is ambiguous or underspecified. Please clarify your question with more specific details."
            )
            if session_id:
                pending_obj = PendingClarification(
                    session_id=session_id,
                    original_query=query,
                    clarification_question=follow_up,
                    ambiguity_reason=clarification_analysis.ambiguity_reason,
                    sub_queries=clarification_analysis.sub_queries,
                    suggested_options=clarification_analysis.suggested_options,
                )
                self.ca.set_pending(pending_obj)
                if use_memory:
                    try:
                        self.cma.save_pending_clarification(pending_obj)
                        self.cma.record_turn(
                            session_id=session_id,
                            user_query=query,
                            resolved_query=effective_query,
                            assistant_response=follow_up,
                            query_type=QueryType.AMBIGUOUS.value,
                            domain=classification.detected_domain,
                            entities=classification.key_entities,
                            has_sufficient_evidence=False,
                            clarification_question=follow_up,
                        )
                    except Exception:
                        pass

            elapsed_ms = self._record_analytics(
                enabled=eff_log_analytics,
                start_time=start_time,
                query_text=query,
                resolved_query=effective_query,
                query_type=classification.query_type.value,
                domain=domain or classification.detected_domain or "general",
                resolution_path="clarification_required",
                clarification_required=True,
                clarification_resolved=False,
                has_sufficient_evidence=False,
                topic_tags=classification.key_entities,
                session_id=session_id,
            )
            return OrchestrationResponse(
                original_query=query,
                resolved_query=effective_query,
                query_classification=classification,
                retrieved_sources=[],
                retrieved_chunks=[],
                num_retrieved_sources=0,
                retrieval_status=RetrievalStatus.CLARIFICATION_REQUIRED,
                generated_answer=None,
                citations=[],
                confidence=None,
                generation_status=GenerationStatus.CLARIFICATION_REQUIRED,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                clarification_required=True,
                clarification_message=follow_up,
                clarification_question=follow_up,
                ambiguity_reason=clarification_analysis.ambiguity_reason.value,
                suggested_options=clarification_analysis.suggested_options,
                is_multipart=clarification_analysis.is_multipart,
                sub_queries=clarification_analysis.sub_queries,
                memory_context_used=memory_ctx.context_used,
                memory_turns_used=len(memory_ctx.relevant_turns),
                active_topics=memory_ctx.active_entities,
                missing_prior_context=memory_ctx.missing_prior_context,
                has_sufficient_evidence=False,
                error=None,
                session_id=session_id,
                response_time_ms=elapsed_ms,
            )

        # --- Stage 5: M2.2 Retrieval (single or multi-part) ---
        try:
            if (
                clarification_analysis.is_multipart
                and clarification_analysis.can_resolve_together
                and len(clarification_analysis.sub_queries) > 1
            ):
                retrieval = self._retrieve_multipart(
                    sub_queries=clarification_analysis.sub_queries,
                    classification=classification,
                    top_k=top_k,
                    threshold=threshold,
                    domain=domain,
                    session_id=session_id,
                    log_to_db=log_to_db,
                )
            else:
                retrieval = self.ra.retrieve_from_understanding(
                    understanding=classification,
                    top_k=top_k,
                    similarity_threshold=threshold,
                    domain=domain,
                    session_id=session_id,
                    log_to_db=log_to_db,
                )
        except Exception:
            return self._error_response(
                original_query=query,
                stage="retrieval",
                code="retrieval_failed",
                message="Knowledge base retrieval failed due to an internal error.",
                generation_status=GenerationStatus.GENERATION_ERROR,
                classification=classification,
                retrieval_status=RetrievalStatus.ERROR,
                session_id=session_id,
            )

        active_session = retrieval.session_id or session_id

        if retrieval.retrieval_status == RetrievalStatus.ERROR:
            return self._error_response(
                original_query=query,
                stage="retrieval",
                code="retrieval_failed",
                message="Knowledge base retrieval encountered an internal error.",
                generation_status=GenerationStatus.GENERATION_ERROR,
                classification=classification,
                retrieval_status=RetrievalStatus.ERROR,
                session_id=active_session,
            )

        if retrieval.retrieval_status == RetrievalStatus.INVALID_QUERY:
            return self._error_response(
                original_query=query,
                stage="retrieval",
                code="invalid_input",
                message=retrieval.explanation or "Invalid retrieval parameters.",
                generation_status=GenerationStatus.INVALID_INPUT,
                classification=classification,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                session_id=active_session,
            )

        # --- Stage 6: M2.3 Response Generation ---
        try:
            generation = self.rga.generate_from_retrieval(
                retrieval_response=retrieval,
                min_relevance_threshold=threshold,
                conversation_context=memory_ctx.context_summary,
            )
        except Exception:
            return self._error_response(
                original_query=query,
                stage="response_generation",
                code="generation_failed",
                message="Response generation failed due to an internal error.",
                generation_status=GenerationStatus.GENERATION_ERROR,
                classification=classification,
                retrieved_sources=retrieval.source_metadata,
                retrieval_status=retrieval.retrieval_status,
                session_id=active_session,
            )

        if generation.generation_status == GenerationStatus.GENERATION_ERROR:
            return self._error_response(
                original_query=query,
                stage="response_generation",
                code="generation_failed",
                message="Response generation could not be completed due to a provider error.",
                generation_status=GenerationStatus.GENERATION_ERROR,
                classification=classification,
                retrieved_sources=retrieval.source_metadata,
                retrieval_status=retrieval.retrieval_status,
                session_id=active_session,
            )

        # --- Stage 7: Persist Turn in Conversation Memory (M3.2) ---
        resolved_domain = (
            (generation.citations[0].domain if generation.citations else None)
            or (retrieval.source_metadata[0].domain if retrieval.source_metadata else None)
            or domain
            or classification.detected_domain
            or "general"
        )
        if session_id and use_memory:
            try:
                doc_map: Dict[str, ReferencedDocument] = {}
                for c in generation.citations:
                    if c.document_id not in doc_map:
                        doc_map[c.document_id] = ReferencedDocument(
                            document_id=c.document_id,
                            document_name=c.document_name,
                            chunk_ids=[c.chunk_id],
                        )
                    else:
                        doc_map[c.document_id].chunk_ids.append(c.chunk_id)

                self.cma.record_turn(
                    session_id=session_id,
                    user_query=query,
                    resolved_query=effective_query,
                    assistant_response=generation.generated_answer,
                    query_type=classification.query_type.value,
                    domain=resolved_domain,
                    entities=classification.key_entities,
                    referenced_documents=list(doc_map.values()),
                    has_sufficient_evidence=generation.has_sufficient_evidence,
                    clarification_question=used_clarification_question,
                    clarification_response=used_clarification_reply,
                )
            except Exception:
                pass

        # --- Stage 8: Record Query Analytics & Gap Signals (M4.1) ---
        if not generation.has_sufficient_evidence:
            res_path = "unavailable"
        elif generation.confidence.level == ConfidenceLevel.LOW:
            res_path = "low_confidence"
        else:
            res_path = "answered"

        elapsed_ms = self._record_analytics(
            enabled=eff_log_analytics,
            start_time=start_time,
            query_text=query,
            resolved_query=effective_query,
            query_type=classification.query_type.value,
            domain=resolved_domain,
            resolution_path=res_path,
            clarification_required=used_clarification_reply is not None,
            clarification_resolved=used_clarification_reply is not None,
            has_sufficient_evidence=generation.has_sufficient_evidence,
            confidence=generation.confidence,
            retrieval=retrieval,
            citations=generation.citations,
            topic_tags=memory_ctx.active_entities or classification.key_entities,
            session_id=active_session,
        )

        return OrchestrationResponse(
            original_query=query,
            resolved_query=effective_query,
            query_classification=classification,
            retrieved_sources=retrieval.source_metadata,
            retrieved_chunks=retrieval.retrieved_chunks,
            num_retrieved_sources=retrieval.num_retrieved_chunks,
            retrieval_status=retrieval.retrieval_status,
            generated_answer=generation.generated_answer,
            citations=generation.citations,
            confidence=generation.confidence,
            generation_status=generation.generation_status,
            groundedness_status=generation.groundedness_status,
            clarification_required=False,
            clarification_message=None,
            clarification_question=None,
            ambiguity_reason=None,
            suggested_options=[],
            is_multipart=clarification_analysis.is_multipart,
            sub_queries=clarification_analysis.sub_queries,
            memory_context_used=memory_ctx.context_used,
            memory_turns_used=len(memory_ctx.relevant_turns),
            active_topics=memory_ctx.active_entities or classification.key_entities,
            missing_prior_context=memory_ctx.missing_prior_context,
            has_sufficient_evidence=generation.has_sufficient_evidence,
            missing_information_note=generation.missing_information_note,
            unavailable_message=generation.unavailable_message,
            error=None,
            session_id=active_session,
            response_time_ms=elapsed_ms,
        )
