"""Query Resolution Orchestration Layer for Milestone 2.4.

Connects the Milestone 2 agents in strict sequential order:
    Query Understanding (M2.1) -> Retrieval (M2.2) -> Response Generation (M2.3) -> Final Response
"""

from typing import Any, List, Optional
from pydantic import BaseModel, Field

from backend.app.agents.query_understanding import (
    QueryType,
    QueryUnderstandingAgent,
    QueryUnderstandingResult,
    RoutingTarget,
)
from backend.app.agents.response_generation import (
    ConfidenceIndicator,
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
    """Input payload for the Milestone 2.4 end-to-end orchestration endpoint."""
    query: str = Field(..., description="Natural-language user query")
    domain: Optional[str] = Field(default=None, description="Optional domain filter")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    similarity_threshold: float = Field(default=DEFAULT_SIMILARITY_THRESHOLD, ge=-1.0, le=1.0)
    session_id: Optional[str] = Field(default=None)
    log_to_db: bool = Field(default=True)


class OrchestrationResponse(BaseModel):
    """Standardized final response emitted by the M2.4 Orchestration Layer."""
    original_query: str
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
    clarification_message: Optional[str] = Field(
        default=None,
        description="Clear request for clarification when query is ambiguous",
    )
    has_sufficient_evidence: bool = False
    missing_information_note: Optional[str] = None
    unavailable_message: Optional[str] = None
    error: Optional[OrchestrationError] = None
    session_id: Optional[str] = None


class QueryResolutionOrchestrator:
    """Sequential multi-agent orchestrator for Milestone 2.4.

    Execution order & complexity:
        1. Validation: O(1) time & space.
        2. Query Understanding (M2.1): O(L * P + d) using cached MiniLM & anchor vectors.
        3. Ambiguous short-circuit: O(1) -> halts before retrieval/generation.
        4. Retrieval (M2.2): O(N * d + N + K log K) vectorized cosine similarity + top-K.
        5. Response Generation (M2.3): O(C + U log U) extractive synthesis & grounding check.
    """

    def __init__(
        self,
        query_understanding_agent: Optional[QueryUnderstandingAgent] = None,
        retrieval_agent: Optional[RetrievalAgent] = None,
        response_generation_agent: Optional[ResponseGenerationAgent] = None,
        db_path: Optional[str] = None,
    ):
        self.qua = query_understanding_agent or QueryUnderstandingAgent(use_embeddings=True)
        self.ra = retrieval_agent or RetrievalAgent(db_path=db_path)
        self.rga = response_generation_agent or ResponseGenerationAgent()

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
        session_id: Optional[str] = None,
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
            clarification_message=None,
            has_sufficient_evidence=False,
            error=OrchestrationError(stage=stage, code=code, message=message),
            session_id=session_id,
        )

    def resolve_query(
        self,
        query: Any,
        domain: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        session_id: Optional[str] = None,
        log_to_db: bool = True,
    ) -> OrchestrationResponse:
        """Execute Query Understanding -> Retrieval -> Response Generation sequentially."""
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

        # Stage 1: M2.1 Query Understanding
        try:
            classification = self.qua.understand_query(
                query=query,
                session_id=session_id,
                domain_hint=domain,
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

        # Stop and request clarification for ambiguous queries (no retrieval/generation)
        if (
            classification.query_type == QueryType.AMBIGUOUS
            or classification.requires_clarification
            or classification.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        ):
            clarification_msg = (
                classification.clarification_message
                or "Your query is ambiguous or underspecified. Please clarify your question with more specific details."
            )
            return OrchestrationResponse(
                original_query=query,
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
                clarification_message=clarification_msg,
                has_sufficient_evidence=False,
                error=None,
                session_id=session_id,
            )

        # Stage 2: M2.2 Retrieval (direct in-memory handoff)
        try:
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

        # Stage 3: M2.3 Response Generation (direct in-memory handoff)
        try:
            generation = self.rga.generate_from_retrieval(
                retrieval_response=retrieval,
                min_relevance_threshold=threshold,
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

        return OrchestrationResponse(
            original_query=query,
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
            has_sufficient_evidence=generation.has_sufficient_evidence,
            missing_information_note=generation.missing_information_note,
            unavailable_message=generation.unavailable_message,
            error=None,
            session_id=active_session,
        )
