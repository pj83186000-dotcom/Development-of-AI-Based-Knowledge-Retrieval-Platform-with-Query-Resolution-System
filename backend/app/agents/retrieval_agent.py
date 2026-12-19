"""Retrieval Agent (RA) module for Milestone 2.2.

Reuses the Milestone 1 SemanticSearchEngine (SQLite vector store + all-MiniLM-L6-v2
embeddings), ranks candidate chunks by cosine similarity, enforces configurable Top-K
and relevance thresholds, preserves source metadata, and returns structured results.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.app.agents.query_understanding import (
    QueryType,
    QueryUnderstandingAgent,
    QueryUnderstandingResult,
    RoutingTarget,
)
from backend.app.retrieval.search import (
    DEFAULT_SIMILARITY_THRESHOLD,
    SemanticSearchEngine,
)

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
MAX_QUERY_LENGTH = QueryUnderstandingAgent.MAX_QUERY_LENGTH


class RetrievalStatus(str, Enum):
    """Status codes describing the outcome of a Retrieval Agent execution."""
    RETRIEVED = "retrieved"
    UNAVAILABLE = "unavailable"
    EMPTY_CORPUS = "empty_corpus"
    CLARIFICATION_REQUIRED = "clarification_required"
    INVALID_QUERY = "invalid_query"
    ERROR = "error"


class SourceMetadata(BaseModel):
    """Source attribution and positional metadata preserved per retrieved chunk."""
    document_id: str = Field(..., description="Unique parent document identifier")
    document_name: str = Field(..., description="Original source document filename")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    chunk_index: int = Field(..., ge=0, description="0-based chunk sequence index within document")
    domain: str = Field(..., description="Knowledge base domain label")
    page_number: Optional[int] = Field(default=None, description="Source page number when available")
    section: Optional[str] = Field(default=None, description="Source section or heading when available")
    similarity_score: float = Field(..., ge=-1.0, le=1.0, description="Cosine similarity relevance score")
    extra_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional preserved chunk metadata",
    )


class RetrievedPassage(BaseModel):
    """Ranked retrieved text passage with relevance score and source metadata."""
    chunk_id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Parent document identifier")
    document_name: str = Field(..., description="Source document filename")
    domain: str = Field(..., description="Document domain")
    chunk_index: int = Field(..., ge=0, description="Chunk position in source document")
    rank: int = Field(..., ge=1, description="1-based relevance rank (1 = highest similarity)")
    text: str = Field(..., description="Cleaned text content of the retrieved chunk")
    similarity_score: float = Field(..., ge=-1.0, le=1.0, description="Cosine similarity score")
    page_number: Optional[int] = Field(default=None, description="Page number if present in metadata")
    section: Optional[str] = Field(default=None, description="Section title if present in metadata")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Preserved format/chunk metadata")


class RetrievalAgentRequest(BaseModel):
    """Input payload for the Retrieval Agent API and direct agent calls."""
    query: str = Field(..., description="Original natural-language user query")
    query_type: QueryType = Field(
        default=QueryType.FACTUAL,
        description="Classified query type from M2.1",
    )
    normalized_query: Optional[str] = Field(default=None, description="Optional normalized query text from M2.1")
    classification_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    routing_target: Optional[RoutingTarget] = Field(default=None)
    key_entities: List[str] = Field(default_factory=list)
    detected_domain: Optional[str] = Field(default=None)
    domain: Optional[str] = Field(default=None, description="Optional explicit domain filter")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    similarity_threshold: float = Field(default=DEFAULT_SIMILARITY_THRESHOLD, ge=-1.0, le=1.0)
    session_id: Optional[str] = Field(default=None)
    log_to_db: bool = Field(default=True)


class RetrievalAgentResponse(BaseModel):
    """Structured output returned by the Milestone 2.2 Retrieval Agent."""
    original_query: str
    query_type: QueryType
    retrieved_chunks: List[RetrievedPassage] = Field(default_factory=list)
    relevance_scores: List[float] = Field(default_factory=list)
    source_metadata: List[SourceMetadata] = Field(default_factory=list)
    num_retrieved_chunks: int = Field(..., ge=0)
    has_sufficient_context: bool
    retrieval_status: RetrievalStatus
    explanation: Optional[str] = None
    query_id: Optional[str] = None
    session_id: Optional[str] = None
    max_similarity_score: float = Field(default=-1.0, ge=-1.0, le=1.0)
    similarity_threshold: float = Field(default=DEFAULT_SIMILARITY_THRESHOLD)
    top_k: int = Field(default=DEFAULT_TOP_K)
    total_indexed_chunks: int = Field(default=0, ge=0)
    domain_filter: Optional[str] = None
    classification_confidence: Optional[float] = None
    message: str = ""


class RetrievalAgent:
    """Modular Retrieval Agent reusing M1 SemanticSearchEngine and embeddings.

    Time Complexity: O(N * d + N + K log K) where N is the number of indexed chunks,
    d=384 is the vector dimension, and K=top_k (via SemanticSearchEngine's vectorized
    matrix-vector dot product and np.argpartition top-K selection).
    Space Complexity: O(N * d) for the in-memory corpus matrix plus O(K) output payloads.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        default_top_k: int = DEFAULT_TOP_K,
        default_similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ):
        self.db_path = db_path
        self.default_top_k = default_top_k
        self.default_similarity_threshold = default_similarity_threshold
        self._search_engine = SemanticSearchEngine(db_path=db_path)

    @staticmethod
    def _is_near_duplicate(text_a: str, text_b: str, threshold: float = 0.85) -> bool:
        """Detect near-duplicate sliding-window chunks using token Jaccard similarity."""
        toks_a = set(text_a.lower().split())
        toks_b = set(text_b.lower().split())
        if not toks_a or not toks_b:
            return False
        return (len(toks_a & toks_b) / len(toks_a | toks_b)) >= threshold

    @staticmethod
    def _extract_page_and_section(meta: Dict[str, Any]) -> tuple[Optional[int], Optional[str]]:
        """Extract page_number and section from chunk metadata when available."""
        page_number: Optional[int] = None
        for page_key in ("page_number", "page"):
            raw_page = meta.get(page_key)
            if raw_page is not None:
                try:
                    page_number = int(raw_page)
                    break
                except (TypeError, ValueError):
                    pass

        section: Optional[str] = None
        for sec_key in ("section", "heading", "section_title"):
            raw_sec = meta.get(sec_key)
            if isinstance(raw_sec, str) and raw_sec.strip():
                section = raw_sec.strip()
                break

        return page_number, section

    def _build_empty_response(
        self,
        original_query: str,
        query_type: QueryType,
        retrieval_status: RetrievalStatus,
        explanation: str,
        top_k: int,
        similarity_threshold: float,
        domain_filter: Optional[str] = None,
        classification_confidence: Optional[float] = None,
        session_id: Optional[str] = None,
        query_id: Optional[str] = None,
        max_similarity_score: float = -1.0,
        total_indexed_chunks: int = 0,
    ) -> RetrievalAgentResponse:
        return RetrievalAgentResponse(
            original_query=original_query,
            query_type=query_type,
            retrieved_chunks=[],
            relevance_scores=[],
            source_metadata=[],
            num_retrieved_chunks=0,
            has_sufficient_context=False,
            retrieval_status=retrieval_status,
            explanation=explanation,
            query_id=query_id,
            session_id=session_id,
            max_similarity_score=max_similarity_score,
            similarity_threshold=similarity_threshold,
            top_k=top_k,
            total_indexed_chunks=total_indexed_chunks,
            domain_filter=domain_filter,
            classification_confidence=classification_confidence,
            message=explanation,
        )

    def retrieve(
        self,
        query: Any,
        query_type: QueryType | str = QueryType.FACTUAL,
        normalized_query: Optional[str] = None,
        classification_confidence: Optional[float] = None,
        routing_target: Optional[RoutingTarget | str] = None,
        key_entities: Optional[List[str]] = None,
        detected_domain: Optional[str] = None,
        domain: Optional[str] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        session_id: Optional[str] = None,
        log_to_db: bool = True,
    ) -> RetrievalAgentResponse:
        """Execute semantic retrieval against the indexed SQLite knowledge base."""
        eff_top_k = self.default_top_k if top_k is None else top_k
        eff_threshold = (
            self.default_similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )

        try:
            parsed_query_type = (
                query_type if isinstance(query_type, QueryType) else QueryType(str(query_type).lower())
            )
        except ValueError:
            return self._build_empty_response(
                original_query="" if query is None else str(query),
                query_type=QueryType.AMBIGUOUS,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation=(
                    f"Invalid query_type '{query_type}'. Expected one of: "
                    f"factual, procedural, comparative, ambiguous."
                ),
                top_k=DEFAULT_TOP_K,
                similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        if not isinstance(eff_top_k, int) or isinstance(eff_top_k, bool) or not (1 <= eff_top_k <= MAX_TOP_K):
            return self._build_empty_response(
                original_query="" if query is None else str(query),
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation=f"Invalid top_k value '{eff_top_k}'. Must be an integer between 1 and {MAX_TOP_K}.",
                top_k=DEFAULT_TOP_K,
                similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        if (
            not isinstance(eff_threshold, (int, float))
            or isinstance(eff_threshold, bool)
            or not (-1.0 <= float(eff_threshold) <= 1.0)
        ):
            return self._build_empty_response(
                original_query="" if query is None else str(query),
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation=(
                    f"Invalid similarity_threshold value '{eff_threshold}'. "
                    f"Must be a number between -1.0 and 1.0."
                ),
                top_k=eff_top_k,
                similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        eff_threshold = float(eff_threshold)

        if query is None or not isinstance(query, str):
            return self._build_empty_response(
                original_query="" if query is None else str(query),
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation="Invalid query input: query must be a non-empty natural-language string.",
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        if not query.strip():
            return self._build_empty_response(
                original_query=query,
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation="Query cannot be empty or whitespace-only.",
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        if len(query) > MAX_QUERY_LENGTH:
            return self._build_empty_response(
                original_query=query[:MAX_QUERY_LENGTH],
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation=f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters.",
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        parsed_routing: Optional[RoutingTarget] = None
        if routing_target is not None:
            try:
                parsed_routing = (
                    routing_target
                    if isinstance(routing_target, RoutingTarget)
                    else RoutingTarget(str(routing_target).lower())
                )
            except ValueError:
                parsed_routing = None

        if parsed_query_type == QueryType.AMBIGUOUS or parsed_routing == RoutingTarget.CLARIFICATION_SYSTEM:
            return self._build_empty_response(
                original_query=query,
                query_type=QueryType.AMBIGUOUS,
                retrieval_status=RetrievalStatus.CLARIFICATION_REQUIRED,
                explanation=(
                    "Query is classified as ambiguous and requires user clarification before retrieval; "
                    "semantic retrieval was not executed."
                ),
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        search_text = normalized_query.strip() if (normalized_query and normalized_query.strip()) else query.strip()

        try:
            search_payload = self._search_engine.search(
                query_text=search_text,
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain=domain,
                session_id=session_id,
                log_to_db=log_to_db,
            )
        except Exception as exc:
            return self._build_empty_response(
                original_query=query,
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.ERROR,
                explanation=f"Retrieval execution failed due to an internal error: {str(exc)}",
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=session_id,
            )

        if search_payload.status == "empty_corpus":
            domain_note = f" for domain '{domain}'" if domain else ""
            return self._build_empty_response(
                original_query=query,
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.EMPTY_CORPUS,
                explanation=f"No indexed documents or chunk embeddings were found in the knowledge base{domain_note}.",
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=search_payload.session_id,
                query_id=search_payload.query_id,
                max_similarity_score=search_payload.max_similarity_score,
                total_indexed_chunks=0,
            )

        if not search_payload.has_sufficient_context or not search_payload.retrieved_chunks:
            explanation = (
                f"No sufficiently relevant passages were found in the indexed knowledge base. "
                f"Highest observed cosine similarity score ({search_payload.max_similarity_score:.4f}) "
                f"is below the configured minimum relevance threshold ({eff_threshold:.2f})."
            )
            return self._build_empty_response(
                original_query=query,
                query_type=parsed_query_type,
                retrieval_status=RetrievalStatus.UNAVAILABLE,
                explanation=explanation,
                top_k=eff_top_k,
                similarity_threshold=eff_threshold,
                domain_filter=domain,
                classification_confidence=classification_confidence,
                session_id=search_payload.session_id,
                query_id=search_payload.query_id,
                max_similarity_score=search_payload.max_similarity_score,
                total_indexed_chunks=search_payload.total_indexed_chunks,
            )

        passages: List[RetrievedPassage] = []
        scores: List[float] = []
        metadata_list: List[SourceMetadata] = []
        kept_doc_texts: Dict[str, List[str]] = {}

        for chunk in search_payload.retrieved_chunks:
            if eff_top_k >= 2:
                prev_texts = kept_doc_texts.get(chunk.document_id, [])
                if any(self._is_near_duplicate(chunk.text, pt) for pt in prev_texts):
                    continue
                kept_doc_texts.setdefault(chunk.document_id, []).append(chunk.text)

            chunk_meta = dict(chunk.metadata or {})
            page_num, section = self._extract_page_and_section(chunk_meta)
            assigned_rank = len(passages) + 1

            passages.append(
                RetrievedPassage(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    domain=chunk.domain,
                    chunk_index=chunk.chunk_index,
                    rank=assigned_rank,
                    text=chunk.text,
                    similarity_score=chunk.similarity_score,
                    page_number=page_num,
                    section=section,
                    metadata=chunk_meta,
                )
            )
            scores.append(chunk.similarity_score)
            metadata_list.append(
                SourceMetadata(
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    domain=chunk.domain,
                    page_number=page_num,
                    section=section,
                    similarity_score=chunk.similarity_score,
                    extra_metadata=chunk_meta,
                )
            )

        summary_msg = (
            f"Retrieved {len(passages)} relevant passage(s) for {parsed_query_type.value} query "
            f"(top similarity: {search_payload.max_similarity_score:.4f}, threshold: {eff_threshold:.2f})."
        )

        return RetrievalAgentResponse(
            original_query=query,
            query_type=parsed_query_type,
            retrieved_chunks=passages,
            relevance_scores=scores,
            source_metadata=metadata_list,
            num_retrieved_chunks=len(passages),
            has_sufficient_context=True,
            retrieval_status=RetrievalStatus.RETRIEVED,
            explanation=None,
            query_id=search_payload.query_id,
            session_id=search_payload.session_id,
            max_similarity_score=search_payload.max_similarity_score,
            similarity_threshold=eff_threshold,
            top_k=eff_top_k,
            total_indexed_chunks=search_payload.total_indexed_chunks,
            domain_filter=domain,
            classification_confidence=classification_confidence,
            message=summary_msg,
        )

    def retrieve_from_understanding(
        self,
        understanding: QueryUnderstandingResult,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        domain: Optional[str] = None,
        session_id: Optional[str] = None,
        log_to_db: bool = True,
    ) -> RetrievalAgentResponse:
        """Execute retrieval directly from an M2.1 QueryUnderstandingResult payload."""
        if not isinstance(understanding, QueryUnderstandingResult):
            return self._build_empty_response(
                original_query="",
                query_type=QueryType.AMBIGUOUS,
                retrieval_status=RetrievalStatus.INVALID_QUERY,
                explanation="Invalid input: expected a QueryUnderstandingResult instance from M2.1.",
                top_k=self.default_top_k if top_k is None else top_k,
                similarity_threshold=(
                    self.default_similarity_threshold
                    if similarity_threshold is None
                    else similarity_threshold
                ),
                domain_filter=domain,
                session_id=session_id,
            )

        return self.retrieve(
            query=understanding.original_query,
            query_type=understanding.query_type,
            normalized_query=understanding.normalized_query,
            classification_confidence=understanding.confidence_score,
            routing_target=understanding.routing_target,
            key_entities=understanding.key_entities,
            detected_domain=understanding.detected_domain,
            domain=domain,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            session_id=session_id,
            log_to_db=log_to_db,
        )
