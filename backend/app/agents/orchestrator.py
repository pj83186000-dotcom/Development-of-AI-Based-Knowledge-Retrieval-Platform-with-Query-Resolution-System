"""Query Resolution Orchestration Layer for Milestone 2.4.

Connects the completed Milestone 2 agents in strict sequential order:
    Query Understanding (M2.1) -> Retrieval (M2.2) -> Response Generation (M2.3) -> Final Response

Design & Efficiency Notes:
- Reuses existing Pydantic schemas directly with zero duplicate DTOs or list copies.
- Performs direct in-memory Python handoffs between agents (no internal HTTP round-trips).
- Reuses cached agent/model singletons so all-MiniLM-L6-v2 and anchor embeddings load once.
- Short-circuits ambiguous queries in O(1) before retrieval/generation (Milestone 3 boundary).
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
    message: str = Field(..., description="Meaningful, user-safe error description")


class OrchestrationRequest(BaseModel):
    """Input payload for the Milestone 2.4 end-to-end orchestration endpoint."""
    query: str = Field(..., description="Natural-language user query")
    domain: Optional[str] = Field(
        default=None,
        description="Optional domain filter ('cloud_devops', 'healthcare')",
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description="Maximum ranked passages to retrieve (1 to 20)",
    )
    similarity_threshold: float = Field(
        default=DEFAULT_SIMILARITY_THRESHOLD,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity threshold (-1.0 to 1.0)",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session identifier for audit logging",
    )
    log_to_db: bool = Field(
        default=True,
        description="Whether retrieval records query/matches in SQLite audit tables",
    )


class OrchestrationResponse(BaseModel):
    """Standardized final response emitted by the M2.4 Orchestration Layer."""
    original_query: str = Field(..., description="Original user query as submitted")
    query_classification: Optional[QueryUnderstandingResult] = Field(
        default=None,
        description="Structured M2.1 classification output (query type, confidence, routing, reason)",
    )
    retrieved_sources: List[SourceMetadata] = Field(
        default_factory=list,
        description="Preserved M2.2 source metadata for retrieved chunks",
    )
    retrieved_chunks: List[RetrievedPassage] = Field(
        default_factory=list,
        description="Ranked retrieved passages with full text content and metadata",
    )
    num_retrieved_sources: int = Field(default=0, ge=0, description="Number of retrieved sources")
    retrieval_status: Optional[RetrievalStatus] = Field(
        default=None,
        description="Outcome status from M2.2 Retrieval Agent",
    )
    generated_answer: Optional[str] = Field(
        default=None,
        description="Final grounded answer from M2.3 (or refusal message when unavailable)",
    )
    citations: List[SourceCitation] = Field(
        default_factory=list,
        description="Verifiable M2.3 source citations mapped to retrieved chunks",
    )
    confidence: Optional[ConfidenceIndicator] = Field(
        default=None,
        description="Application-level confidence indicator from M2.3",
    )
    generation_status: GenerationStatus = Field(..., description="Final pipeline/generation status")
    groundedness_status: GroundednessStatus = Field(..., description="Groundedness verification state")
    clarification_required: bool = Field(
        default=False,
        description="True when pipeline stopped because query is ambiguous (deferred to Milestone 3)",
    )
    has_sufficient_evidence: bool = Field(
        default=False,
        description="True when retrieved knowledge base evidence supported a grounded answer",
    )
    missing_information_note: Optional[str] = Field(
        default=None,
        description="Explicit note on information missing from the retrieved evidence (partial answering)",
    )
    unavailable_message: Optional[str] = Field(
        default=None,
        description="Explicit user-facing message when evidence is unavailable",
    )
    error: Optional[OrchestrationError] = Field(
        default=None,
        description="Structured error details if validation or any agent stage failed",
    )
    session_id: Optional[str] = Field(default=None, description="Session identifier")


class QueryResolutionOrchestrator:
    """Sequential multi-agent orchestrator for Milestone 2.4.

    Execution order:
        1. Input validation: O(1)
        2. Query Understanding (M2.1): O(L + P + d) using cached MiniLM & anchor vectors
        3. Ambiguous short-circuit: O(1) -> returns clarification_required
        4. Retrieval (M2.2): O(N*d + N log N) vectorized dot-product cosine search
        5. Response Generation (M2.3): O(K*U log U) extractive synthesis & grounding check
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
        # --- Stage 0: Input & Parameter Validation (O(1)) ---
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

        # --- Stage 1: M2.1 Query Understanding ---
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

        # Detect safe internal fallback reported by M2.1 when its classifier failed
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

        # Ambiguous query boundary: stop before Retrieval & Generation (Milestone 3 scope)
        if (
            classification.query_type == QueryType.AMBIGUOUS
            or classification.requires_clarification
            or classification.routing_target == RoutingTarget.CLARIFICATION_SYSTEM
        ):
            return OrchestrationResponse(
                original_query=query,
                query_classification=classification,
                retrieved_sources=[],
                num_retrieved_sources=0,
                retrieval_status=RetrievalStatus.CLARIFICATION_REQUIRED,
                generated_answer=None,
                citations=[],
                confidence=None,
                generation_status=GenerationStatus.CLARIFICATION_REQUIRED,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                clarification_required=True,
                has_sufficient_evidence=False,
                error=None,
                session_id=session_id,
            )

        # --- Stage 2: M2.2 Retrieval (direct in-memory handoff) ---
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

        # --- Stage 3: M2.3 Response Generation (direct in-memory handoff) ---
        # Handles RETRIEVED as well as EMPTY_CORPUS / UNAVAILABLE consistently via M2.3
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

        # --- Stage 4: Standardized Final Response (zero-copy reference wiring) ---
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
            has_sufficient_evidence=generation.has_sufficient_evidence,
            missing_information_note=getattr(generation, "unavailable_message", None),
            unavailable_message=getattr(generation, "unavailable_message", None),
            error=None,
            session_id=active_session,
        )
