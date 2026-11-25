"""Response Generation Agent (RGA) module for Milestone 2.3.

Modular, grounded response synthesis agent that consumes:
- Original user query
- Query classification from M2.1 (factual, procedural, comparative, ambiguous)
- Retrieved passages, relevance scores, and source metadata from M2.2

Uses a pluggable ResponseGeneratorProvider interface with a built-in,
100% offline GroundedExtractiveSynthesisProvider (zero paid APIs or external
dependencies). Enforces strict context grounding, verifiable source attribution,
and a transparent application-level confidence indicator.
"""

from abc import ABC, abstractmethod
from enum import Enum
import re
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from backend.app.agents.query_understanding import QueryType
from backend.app.agents.retrieval_agent import (
    DEFAULT_SIMILARITY_THRESHOLD,
    MAX_QUERY_LENGTH,
    RetrievalAgentResponse,
    RetrievalStatus,
    RetrievedPassage,
    SourceMetadata,
)

# Stopwords excluded when scoring sentence relevance and lexical grounding overlap
_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "compare",
    "difference", "differences", "do", "does", "for", "from", "how", "i", "in",
    "is", "it", "of", "on", "or", "should", "step", "steps", "that", "the",
    "their", "these", "this", "to", "versus", "vs", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]*")
_LOWERCASE_TECH_PREFIXES = (
    "etcd", "kubelet", "kube-proxy", "kube-scheduler", "kube-apiserver",
    "kube-controller-manager", "kubectl", "docker", "mtls", "tls", "http", "https", "pod",
)


def _tokenize_terms(text: str, min_len: int = 2) -> Set[str]:
    """Extract normalized non-stopword content tokens (shared across provider and verifier)."""
    return {
        t for t in _TOKEN_RE.findall(text.lower())
        if len(t) >= min_len and t not in _STOPWORDS
    }


def _stem_simple(term: str) -> str:
    """Lightweight plural normalization for matching terms like neonates <-> neonate."""
    if len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
        return term[:-1]
    return term


class ConfidenceLevel(str, Enum):
    """Categorical tiers for the application-level confidence indicator."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class GenerationStatus(str, Enum):
    """Execution status of the Milestone 2.3 Response Generation Agent."""
    ANSWERED = "answered"
    UNAVAILABLE = "unavailable"
    CLARIFICATION_REQUIRED = "clarification_required"
    INVALID_INPUT = "invalid_input"
    GENERATION_ERROR = "generation_error"


class GroundednessStatus(str, Enum):
    """Verification state describing how well the answer is backed by retrieved context."""
    GROUNDED = "grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED_BLOCKED = "unsupported_blocked"
    NOT_APPLICABLE = "not_applicable"


class SourceCitation(BaseModel):
    """Verifiable citation pointing directly to an actual retrieved chunk."""
    document_name: str = Field(..., description="Source document filename")
    document_id: str = Field(..., description="Unique parent document identifier")
    chunk_id: str = Field(..., description="Unique retrieved chunk identifier")
    chunk_index: int = Field(..., ge=0, description="0-based chunk index in source document")
    page_number: Optional[int] = Field(default=None, description="Source page number when available")
    section: Optional[str] = Field(default=None, description="Source section or heading when available")
    relevance_score: float = Field(..., ge=-1.0, le=1.0, description="Cosine similarity score from M2.2")
    domain: Optional[str] = Field(default=None, description="Knowledge base domain of source document")


class ConfidenceIndicator(BaseModel):
    """Transparent application-level confidence indicator (heuristic, not calibrated probability)."""
    level: ConfidenceLevel = Field(..., description="Categorical confidence tier: high, medium, or low")
    score: float = Field(..., ge=0.0, le=1.0, description="Heuristic composite score between 0.0 and 1.0")
    is_calibrated_probability: bool = Field(
        default=False,
        description="Explicitly False: heuristic application indicator, not a statistically calibrated probability",
    )
    explanation: str = Field(..., description="Transparent explanation of how the confidence score and tier were derived")


class ResponseGenerationRequest(BaseModel):
    """Input payload for the Milestone 2.3 Response Generation Agent."""
    query: str = Field(..., description="Original natural-language user query")
    query_type: QueryType = Field(
        default=QueryType.FACTUAL,
        description="Classified query category from M2.1 (factual, procedural, comparative, ambiguous)",
    )
    retrieved_chunks: List[RetrievedPassage] = Field(
        default_factory=list,
        description="Ranked retrieved passages supplied by M2.2 Retrieval Agent",
    )
    relevance_scores: List[float] = Field(
        default_factory=list,
        description="Cosine similarity scores corresponding to retrieved_chunks",
    )
    source_metadata: List[SourceMetadata] = Field(
        default_factory=list,
        description="Source metadata objects supplied by M2.2 Retrieval Agent",
    )
    has_sufficient_context: Optional[bool] = Field(
        default=None,
        description="Optional sufficiency flag forwarded from M2.2 RetrievalAgentResponse",
    )
    retrieval_status: Optional[RetrievalStatus] = Field(
        default=None,
        description="Optional retrieval status forwarded from M2.2 RetrievalAgentResponse",
    )
    retrieval_explanation: Optional[str] = Field(
        default=None,
        description="Optional explanation forwarded from M2.2 when retrieval had no sufficient matches",
    )
    min_relevance_threshold: float = Field(
        default=DEFAULT_SIMILARITY_THRESHOLD,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity score required to treat a retrieved chunk as supporting evidence",
    )
    session_id: Optional[str] = Field(default=None, description="Optional session identifier")


class ResponseGenerationResponse(BaseModel):
    """Structured Pydantic output returned by the Milestone 2.3 Response Generation Agent."""
    original_query: str = Field(..., description="Original user query as submitted")
    query_type: QueryType = Field(..., description="Query category from M2.1")
    generated_answer: str = Field(..., description="Grounded user-facing answer or refusal message")
    citations: List[SourceCitation] = Field(
        default_factory=list,
        description="Verifiable citations referencing only actual retrieved chunks",
    )
    confidence: ConfidenceIndicator = Field(..., description="Application-level confidence indicator and explanation")
    groundedness_status: GroundednessStatus = Field(..., description="Groundedness verification outcome")
    generation_status: GenerationStatus = Field(..., description="Overall generation outcome status")
    has_sufficient_evidence: bool = Field(
        ...,
        description="True when retrieved evidence met thresholds and supported a grounded response",
    )
    unavailable_message: Optional[str] = Field(
        default=None,
        description="Explicit user-facing message when sufficient knowledge base evidence is unavailable",
    )
    provider_name: str = Field(..., description="Identifier of the generation provider used")
    prompt_used: Optional[str] = Field(
        default=None,
        description="Rendered grounded prompt supplied to the generation provider for auditability",
    )
    session_id: Optional[str] = Field(default=None, description="Session identifier, if supplied")


class ResponseGeneratorProvider(ABC):
    """Modular provider interface allowing offline extractive synthesis or pluggable LLMs."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique name identifying this generation provider."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        query: str,
        query_type: QueryType,
        chunks: List[RetrievedPassage],
    ) -> str:
        """Generate a grounded answer strictly from the supplied retrieved chunks."""


class GroundedExtractiveSynthesisProvider(ResponseGeneratorProvider):
    """Default offline deterministic synthesis provider requiring zero external APIs.

    Constructs user-friendly factual, procedural, and comparative responses exclusively
    from sentences and structured lines present inside the supplied retrieved chunks,
    attaching exact [Doc: <filename>, Chunk: <index>] inline citations.
    """

    @property
    def provider_name(self) -> str:
        return "grounded_extractive_synthesis_v1"

    @staticmethod
    def _is_clean_evidence_unit(unit: str) -> bool:
        """Filter out headings, table header rows, and truncated sliding-window fragments."""
        s = unit.strip()
        if len(s) < 15:
            return False
        # Skip markdown headings
        if s.startswith("#"):
            return False
        # Skip truncated leading fragments (bare number+semicolon or dangling pipe/colon)
        if re.match(r"^\d+\s*;", s) or s.endswith("|") or s.endswith(":"):
            return False
        # Skip mid-word/mid-sentence lowercase chunk-boundary cuts (keep known lowercase tech terms)
        if s[0].islower():
            lower_s = s.lower()
            if not any(
                lower_s.startswith(prefix) and (len(lower_s) == len(prefix) or not lower_s[len(prefix)].isalnum())
                for prefix in _LOWERCASE_TECH_PREFIXES
            ):
                return False
        # Skip bare numbered section titles like "3. Worker Node Architecture"
        if re.match(r"^\d+[\.\)]\s+[A-Z][A-Za-z0-9\s\(\)\-]{2,60}$", s) and ":" not in s and "|" not in s:
            return False
        # Skip short Title-Case headings lacking punctuation/colon/digits
        words = s.split()
        if (
            len(words) <= 7
            and not any(ch in s for ch in (":", "|", ".", "!", "?"))
            and not any(ch.isdigit() for ch in s)
        ):
            cap_words = sum(1 for w in words if w[0].isupper())
            if cap_words >= max(2, len(words) - 1):
                return False
        # Skip pipe-delimited table header rows (short non-numeric column names only)
        if "|" in s and not any(ch.isdigit() for ch in s):
            cells = [c.strip() for c in s.split("|") if c.strip()]
            if len(cells) >= 3 and all(len(c.split()) <= 3 for c in cells):
                return False
        return True

    @staticmethod
    def _split_evidence_units(chunk_text: str) -> List[str]:
        """Split chunk text into clean, readable sentences or bullet/tabular lines."""
        units: List[str] = []
        for raw_line in chunk_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if re.match(r"^([-*•]|\d+[\.\)])\s+", line) or ("|" in line) or (":" in line and len(line) <= 240):
                cleaned_line = re.sub(r"^[-*•]\s+", "", line).strip()
                if len(cleaned_line) >= 12:
                    units.append(cleaned_line)
            else:
                for sent in re.split(r"(?<=[.!?])\s+", line):
                    s = sent.strip()
                    if len(s) >= 12:
                        units.append(s)
        if not units and chunk_text.strip():
            units.append(chunk_text.strip())
        return units

    @staticmethod
    def _format_citation_tag(chunk: RetrievedPassage) -> str:
        parts = [f"Doc: {chunk.document_name}", f"Chunk: {chunk.chunk_index}"]
        if chunk.page_number is not None:
            parts.append(f"Page: {chunk.page_number}")
        if chunk.section:
            parts.append(f"Section: {chunk.section}")
        return "[" + ", ".join(parts) + "]"

    def _collect_candidate_units(
        self,
        query: str,
        chunks: List[RetrievedPassage],
    ) -> List[tuple[float, float, int, int, str, RetrievedPassage]]:
        """Extract, filter, deduplicate (including substrings), and score evidence units.

        Returns list of (unit_score, overlap, chunk_pos, unit_idx, unit_text, chunk).
        """
        query_stems = {_stem_simple(t) for t in _tokenize_terms(query, min_len=2)}
        raw_candidates: List[tuple[bool, float, float, int, int, str, RetrievedPassage]] = []

        for chunk_pos, chunk in enumerate(chunks):
            for unit_idx, unit in enumerate(self._split_evidence_units(chunk.text)):
                is_clean = self._is_clean_evidence_unit(unit)
                unit_stems = {_stem_simple(t) for t in _tokenize_terms(unit, min_len=2)}
                overlap = (len(query_stems & unit_stems) / len(query_stems)) if query_stems else 0.0
                unit_score = (0.55 * overlap) + (0.45 * max(0.0, float(chunk.similarity_score)))
                raw_candidates.append((is_clean, unit_score, overlap, chunk_pos, unit_idx, unit, chunk))

        # Prefer clean units; fall back to unfiltered units only if none are clean
        clean_only = [c for c in raw_candidates if c[0]]
        pool = clean_only if clean_only else raw_candidates

        # Sort longer/higher-scoring units first so substring dedup keeps the fuller sentence
        pool.sort(key=lambda item: (item[1], len(item[5]), -(item[3] * 100 + item[4])), reverse=True)

        deduped: List[tuple[float, float, int, int, str, RetrievedPassage]] = []
        kept_norms: List[str] = []
        for _, score, overlap, chunk_pos, unit_idx, unit, chunk in pool:
            norm = re.sub(r"\s+", " ", unit.lower()).strip()
            if any(norm == k or norm in k or k in norm for k in kept_norms):
                continue
            kept_norms.append(norm)
            deduped.append((score, overlap, chunk_pos, unit_idx, unit, chunk))

        return deduped

    def _select_ranked_evidence(
        self,
        query: str,
        chunks: List[RetrievedPassage],
        max_units: int = 3,
        require_overlap_if_available: bool = True,
    ) -> List[tuple[str, RetrievedPassage, float, int, int]]:
        """Select top relevant evidence units, dropping zero-overlap noise when direct matches exist."""
        candidates = self._collect_candidate_units(query, chunks)
        if require_overlap_if_available:
            direct = [c for c in candidates if c[1] > 0.0]
            if direct:
                candidates = direct

        return [(u, ch, sc, cpos, uidx) for sc, _, cpos, uidx, u, ch in candidates[:max_units]]

    def generate(
        self,
        prompt: str,
        query: str,
        query_type: QueryType,
        chunks: List[RetrievedPassage],
    ) -> str:
        if not chunks:
            return (
                "The knowledge base does not contain sufficient evidence to answer this query."
            )

        if query_type == QueryType.PROCEDURAL:
            return self._generate_procedural(query, chunks)
        if query_type == QueryType.COMPARATIVE:
            return self._generate_comparative(query, chunks)
        return self._generate_factual(query, chunks)

    def _generate_factual(self, query: str, chunks: List[RetrievedPassage]) -> str:
        selected = self._select_ranked_evidence(query, chunks, max_units=2, require_overlap_if_available=True)
        if not selected:
            top = chunks[0]
            return f"Based on the retrieved knowledge base context: {top.text.strip()} {self._format_citation_tag(top)}"

        lines = ["Based on the retrieved knowledge base documents:"]
        for unit, chunk, _, _, _ in selected:
            tag = self._format_citation_tag(chunk)
            punct = "" if unit.endswith((".", "!", "?")) else "."
            lines.append(f"- {unit}{punct} {tag}")
        return "\n".join(lines)

    def _generate_procedural(self, query: str, chunks: List[RetrievedPassage]) -> str:
        selected = self._select_ranked_evidence(query, chunks, max_units=4, require_overlap_if_available=True)
        # Preserve original document/chunk sequence so procedural steps stay in true operational order
        selected.sort(key=lambda item: (item[1].document_id, item[1].chunk_index, item[4]))
        lines = ["Based on the retrieved operational/procedural documentation, follow these documented details:"]
        for idx, (unit, chunk, _, _, _) in enumerate(selected, start=1):
            cleaned_step = re.sub(r"^\d+[\.\)]\s*", "", unit).strip()
            tag = self._format_citation_tag(chunk)
            punct = "" if cleaned_step.endswith((".", "!", "?")) else "."
            lines.append(f"{idx}. {cleaned_step}{punct} {tag}")
        return "\n".join(lines)

    @staticmethod
    def _extract_compared_sides(query: str) -> Optional[tuple[str, str]]:
        """Extract the two compared entities from 'X versus/vs Y' or 'between X and Y'."""
        vs_match = re.search(
            r"\b([a-zA-Z0-9][a-zA-Z0-9\-]*)\s+(?:versus|vs\.?)\s+([a-zA-Z0-9][a-zA-Z0-9\-]*)\b",
            query,
            flags=re.IGNORECASE,
        )
        if vs_match:
            return vs_match.group(1).strip(), vs_match.group(2).strip()

        between_match = re.search(
            r"\bbetween\s+([a-zA-Z0-9\-\s]{2,25}?)\s+and\s+([a-zA-Z0-9\-\s]{2,25}?)(?:\s+(?:in|for|on|with)|[\.\?\!,]|$)",
            query,
            flags=re.IGNORECASE,
        )
        if between_match:
            return between_match.group(1).strip(), between_match.group(2).strip()
        return None

    def _generate_comparative(self, query: str, chunks: List[RetrievedPassage]) -> str:
        candidates = self._collect_candidate_units(query, chunks)
        sides = self._extract_compared_sides(query)

        selected: List[tuple[str, RetrievedPassage]] = []
        selected_norms: Set[str] = set()
        missing_note: Optional[str] = None

        if sides:
            side_a, side_b = sides
            a_stems = {_stem_simple(t) for t in _tokenize_terms(side_a, min_len=2)}
            b_stems = {_stem_simple(t) for t in _tokenize_terms(side_b, min_len=2)}

            def _matches_side(unit_text: str, target_stems: Set[str]) -> bool:
                if not target_stems:
                    return False
                u_stems = {_stem_simple(t) for t in _tokenize_terms(unit_text, min_len=2)}
                return bool(u_stems & target_stems)

            a_matches = [c for c in candidates if _matches_side(c[4], a_stems)]
            b_matches = [c for c in candidates if _matches_side(c[4], b_stems)]

            # Ensure balanced entity coverage when both sides exist in retrieved context
            for group in (a_matches[:2], b_matches[:2]):
                for _, _, _, _, unit, chunk in group:
                    norm = unit.lower()
                    if norm not in selected_norms:
                        selected_norms.add(norm)
                        selected.append((unit, chunk))

            if a_matches and not b_matches:
                missing_note = (
                    f"Note: The retrieved context provides evidence regarding '{side_a}', "
                    f"but does not contain direct evidence for '{side_b}'."
                )
            elif b_matches and not a_matches:
                missing_note = (
                    f"Note: The retrieved context provides evidence regarding '{side_b}', "
                    f"but does not contain direct evidence for '{side_a}'."
                )

        # Fallback to top relevant units only if neither specific side matched
        if not selected:
            direct = [c for c in candidates if c[1] > 0.0] or candidates
            selected = [(c[4], c[5]) for c in direct[:3]]

        lines = ["Based on the retrieved knowledge base context, here are the documented points of comparison:"]
        for unit, chunk in selected:
            tag = self._format_citation_tag(chunk)
            punct = "" if unit.endswith((".", "!", "?")) else "."
            lines.append(f"- {unit}{punct} {tag}")
        if missing_note:
            lines.append(missing_note)
        return "\n".join(lines)


class ResponseGenerationAgent:
    """Milestone 2.3 Response Generation Agent.

    Synthesizes grounded, cited answers strictly from M2.2 retrieved passages,
    computes a transparent application-level confidence indicator, validates
    citations and lexical groundedness, and safely refuses insufficient evidence.
    """

    SYSTEM_PROMPT = (
        "You are the Response Generation Agent for an AI-Based Knowledge Retrieval Platform.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Answer ONLY using facts, values, and steps explicitly present in the supplied Retrieved Context.\n"
        "2. Do NOT invent information, extrapolate external facts, or add unsupported details.\n"
        "3. Clearly distinguish information supported by the retrieved context from any aspect that is missing.\n"
        "4. If the supplied context does not contain sufficient evidence to answer the query, state this clearly.\n"
        "5. Cite ONLY actual retrieved chunks using [Doc: <document_name>, Chunk: <chunk_index>]. Never fabricate citations."
    )

    QUERY_TYPE_PROMPTS: Dict[QueryType, str] = {
        QueryType.FACTUAL: (
            "Task Style (FACTUAL): Provide a direct, accurate factual answer stating exact definitions, "
            "metrics, thresholds, or roles strictly as documented in the retrieved context, with inline citations."
        ),
        QueryType.PROCEDURAL: (
            "Task Style (PROCEDURAL): Present a clear, ordered step-by-step response capturing the exact "
            "workflow, configuration steps, or clinical protocol documented in the retrieved context, with inline citations."
        ),
        QueryType.COMPARATIVE: (
            "Task Style (COMPARATIVE): Contrast the referenced items, technologies, or cohorts strictly using "
            "documented attributes from the retrieved context. Explicitly note if one side lacks supporting evidence."
        ),
        QueryType.AMBIGUOUS: (
            "Task Style (AMBIGUOUS): Do not guess intent or generate an unsupported answer; defer to clarification."
        ),
    }

    UNAVAILABLE_FALLBACK_TEXT = (
        "I cannot provide a grounded answer because the indexed knowledge base does not contain "
        "sufficiently relevant evidence to support a reliable response for this query."
    )

    def __init__(
        self,
        provider: Optional[ResponseGeneratorProvider] = None,
        min_relevance_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        min_grounding_overlap: float = 0.20,
    ):
        """Initialize ResponseGenerationAgent.

        Args:
            provider: Pluggable generation provider (defaults to offline GroundedExtractiveSynthesisProvider).
            min_relevance_threshold: Minimum cosine similarity score required for evidence chunks.
            min_grounding_overlap: Minimum lexical overlap ratio required to verify generated answers
                against supplied retrieved context (protects against hallucinating LLM providers).
        """
        self.provider: ResponseGeneratorProvider = provider or GroundedExtractiveSynthesisProvider()
        self.min_relevance_threshold = min_relevance_threshold
        self.min_grounding_overlap = min_grounding_overlap

    def build_prompt(
        self,
        query: str,
        query_type: QueryType,
        chunks: List[RetrievedPassage],
    ) -> str:
        """Build the auditable grounded generation prompt injecting retrieved context blocks."""
        style_instruction = self.QUERY_TYPE_PROMPTS.get(
            query_type,
            self.QUERY_TYPE_PROMPTS[QueryType.FACTUAL],
        )

        context_blocks: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            loc_bits = [
                f"Doc: {chunk.document_name}",
                f"DocID: {chunk.document_id}",
                f"ChunkID: {chunk.chunk_id}",
                f"ChunkIndex: {chunk.chunk_index}",
                f"Score: {chunk.similarity_score:.4f}",
            ]
            if chunk.page_number is not None:
                loc_bits.append(f"Page: {chunk.page_number}")
            if chunk.section:
                loc_bits.append(f"Section: {chunk.section}")
            header = f"[Source {idx} | " + " | ".join(loc_bits) + "]"
            context_blocks.append(f"{header}\n{chunk.text.strip()}")

        context_section = "\n\n".join(context_blocks) if context_blocks else "(No retrieved context available)"
        return (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"{style_instruction}\n\n"
            f"Retrieved Context:\n{context_section}\n\n"
            f"User Query: {query}\n"
            f"Grounded Answer:"
        )

    @staticmethod
    def _extract_content_tokens(text: str) -> Set[str]:
        return _tokenize_terms(text, min_len=3)

    @staticmethod
    def _build_citations(
        chunks: List[RetrievedPassage],
        source_metadata: Optional[List[SourceMetadata]] = None,
    ) -> List[SourceCitation]:
        """Construct verifiable citations strictly from actual retrieved chunks/metadata."""
        meta_by_chunk_id: Dict[str, SourceMetadata] = {}
        for m in source_metadata or []:
            meta_by_chunk_id[m.chunk_id] = m

        citations: List[SourceCitation] = []
        seen_chunk_ids: Set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)

            matched_meta = meta_by_chunk_id.get(chunk.chunk_id)
            page_num = chunk.page_number if chunk.page_number is not None else (
                matched_meta.page_number if matched_meta else None
            )
            section = chunk.section if chunk.section is not None else (
                matched_meta.section if matched_meta else None
            )
            citations.append(
                SourceCitation(
                    document_name=chunk.document_name,
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    page_number=page_num,
                    section=section,
                    relevance_score=round(float(chunk.similarity_score), 4),
                    domain=chunk.domain,
                )
            )
        return citations

    def calculate_confidence(
        self,
        query: str,
        supporting_chunks: List[RetrievedPassage],
        has_sufficient_evidence: bool,
    ) -> ConfidenceIndicator:
        """Compute transparent application-level confidence indicator.

        Formula (when sufficient evidence exists):
            score = 0.55 * top_score + 0.25 * mean_top3_score
                  + 0.10 * evidence_coverage + 0.10 * query_term_support

        Tiers:
            - HIGH:   score >= 0.65 and top_score >= 0.60
            - MEDIUM: score >= 0.45 (or top_score >= 0.45)
            - LOW:    score < 0.45 or insufficient evidence

        Explicitly marked as a heuristic application-level indicator (NOT a calibrated probability).
        """
        if not has_sufficient_evidence or not supporting_chunks:
            max_raw = max((float(c.similarity_score) for c in supporting_chunks), default=0.0)
            low_score = round(max(0.0, min(max_raw, 0.34)), 4)
            return ConfidenceIndicator(
                level=ConfidenceLevel.LOW,
                score=low_score,
                is_calibrated_probability=False,
                explanation=(
                    "Low application-level confidence: insufficient supporting evidence met the "
                    "minimum relevance threshold in the retrieved knowledge base context."
                ),
            )

        clamped_scores = [max(0.0, min(1.0, float(c.similarity_score))) for c in supporting_chunks]
        top_score = max(clamped_scores)
        top_three = sorted(clamped_scores, reverse=True)[:3]
        mean_top3 = sum(top_three) / len(top_three)
        evidence_coverage = min(len(supporting_chunks) / 3.0, 1.0)

        query_terms = self._extract_content_tokens(query)
        context_terms = self._extract_content_tokens(" ".join(c.text for c in supporting_chunks))
        query_term_support = (
            len(query_terms & context_terms) / len(query_terms)
            if query_terms
            else 0.5
        )

        composite = (
            0.55 * top_score
            + 0.25 * mean_top3
            + 0.10 * evidence_coverage
            + 0.10 * query_term_support
        )
        composite = round(max(0.0, min(1.0, composite)), 4)

        if composite >= 0.65 and top_score >= 0.60:
            level = ConfidenceLevel.HIGH
        elif composite >= 0.45 or top_score >= 0.45:
            level = ConfidenceLevel.MEDIUM
        else:
            level = ConfidenceLevel.LOW

        explanation = (
            f"{level.value.capitalize()} application-level confidence (score={composite:.4f}; "
            f"heuristic indicator, not a calibrated probability) derived from top similarity "
            f"({top_score:.4f}), mean top-3 similarity ({mean_top3:.4f}), "
            f"{len(supporting_chunks)} supporting chunk(s) (coverage={evidence_coverage:.2f}), "
            f"and query term support ({query_term_support:.2f})."
        )
        return ConfidenceIndicator(
            level=level,
            score=composite,
            is_calibrated_probability=False,
            explanation=explanation,
        )

    def _verify_generated_answer_grounding(
        self,
        answer: str,
        supporting_chunks: List[RetrievedPassage],
    ) -> tuple[bool, Optional[str]]:
        """Verify generated output against retrieved chunks and detect fabricated citations.

        Returns (is_grounded, failure_reason_or_None).
        """
        if not answer or not answer.strip():
            return False, "Generation provider returned an empty answer."

        # 1. Verify any inline [Doc: ..., Chunk: ...] citations refer strictly to retrieved chunks
        valid_pairs = {(c.document_name.lower(), c.chunk_index) for c in supporting_chunks}
        valid_doc_names = {c.document_name.lower() for c in supporting_chunks}

        inline_citations = re.findall(
            r"\[Doc:\s*([^,\]]+)(?:,\s*Chunk:\s*(\d+))?[^\]]*\]",
            answer,
            flags=re.IGNORECASE,
        )
        for doc_name, chunk_idx_str in inline_citations:
            clean_doc = doc_name.strip().lower()
            if chunk_idx_str:
                if (clean_doc, int(chunk_idx_str)) not in valid_pairs:
                    return (
                        False,
                        f"Blocked fabricated citation '[Doc: {doc_name.strip()}, Chunk: {chunk_idx_str}]' "
                        f"not present in retrieved chunks.",
                    )
            elif clean_doc not in valid_doc_names:
                return (
                    False,
                    f"Blocked fabricated document citation '[Doc: {doc_name.strip()}]' "
                    f"not present in retrieved chunks.",
                )

        # 2. Verify lexical overlap between generated body (excluding boilerplate/citations) and retrieved text
        stripped = re.sub(r"\[Doc:[^\]]+\]", " ", answer)
        stripped = re.sub(
            r"based on the retrieved[^:\n]*:|note:\s*the retrieved context[^\n]*",
            " ",
            stripped,
            flags=re.IGNORECASE,
        )
        answer_terms = self._extract_content_tokens(stripped)
        context_terms = self._extract_content_tokens(" ".join(c.text for c in supporting_chunks))

        if not answer_terms:
            return False, "Generated answer contained no substantive verifiable content."

        overlap_ratio = len(answer_terms & context_terms) / len(answer_terms)
        if overlap_ratio < self.min_grounding_overlap:
            return (
                False,
                f"Blocked potentially ungrounded answer: lexical grounding overlap "
                f"({overlap_ratio:.2f}) fell below required minimum ({self.min_grounding_overlap:.2f}).",
            )

        return True, None

    def _build_refusal_response(
        self,
        original_query: str,
        query_type: QueryType,
        generation_status: GenerationStatus,
        groundedness_status: GroundednessStatus,
        unavailable_message: str,
        confidence_explanation: str,
        confidence_score: float = 0.0,
        prompt_used: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            original_query=original_query,
            query_type=query_type,
            generated_answer=unavailable_message,
            citations=[],
            confidence=ConfidenceIndicator(
                level=ConfidenceLevel.LOW,
                score=round(max(0.0, min(1.0, confidence_score)), 4),
                is_calibrated_probability=False,
                explanation=confidence_explanation,
            ),
            groundedness_status=groundedness_status,
            generation_status=generation_status,
            has_sufficient_evidence=False,
            unavailable_message=unavailable_message,
            provider_name=self.provider.provider_name,
            prompt_used=prompt_used,
            session_id=session_id,
        )

    def generate_response(
        self,
        query: Any,
        query_type: QueryType | str = QueryType.FACTUAL,
        retrieved_chunks: Optional[List[RetrievedPassage]] = None,
        relevance_scores: Optional[List[float]] = None,
        source_metadata: Optional[List[SourceMetadata]] = None,
        has_sufficient_context: Optional[bool] = None,
        retrieval_status: Optional[RetrievalStatus | str] = None,
        retrieval_explanation: Optional[str] = None,
        min_relevance_threshold: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> ResponseGenerationResponse:
        """Generate a grounded, cited answer from M2.1 classification and M2.2 retrieval output."""
        threshold = (
            self.min_relevance_threshold
            if min_relevance_threshold is None
            else float(min_relevance_threshold)
        )

        # 1. Validate query_type
        try:
            parsed_qtype = (
                query_type if isinstance(query_type, QueryType) else QueryType(str(query_type).lower())
            )
        except ValueError:
            return self._build_refusal_response(
                original_query="" if query is None else str(query),
                query_type=QueryType.AMBIGUOUS,
                generation_status=GenerationStatus.INVALID_INPUT,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                unavailable_message=(
                    f"Invalid query_type '{query_type}'. Expected one of: factual, procedural, comparative, ambiguous."
                ),
                confidence_explanation="Low confidence: invalid query classification input.",
                session_id=session_id,
            )

        # 2. Validate query string
        if query is None or not isinstance(query, str) or not query.strip():
            return self._build_refusal_response(
                original_query="" if query is None else str(query),
                query_type=parsed_qtype,
                generation_status=GenerationStatus.INVALID_INPUT,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                unavailable_message="Invalid query input: query must be a non-empty natural-language string.",
                confidence_explanation="Low confidence: query was empty or non-string.",
                session_id=session_id,
            )

        if len(query) > MAX_QUERY_LENGTH:
            return self._build_refusal_response(
                original_query=query[:MAX_QUERY_LENGTH],
                query_type=parsed_qtype,
                generation_status=GenerationStatus.INVALID_INPUT,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                unavailable_message=f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters.",
                confidence_explanation="Low confidence: oversized query input rejected.",
                session_id=session_id,
            )

        # 3. Validate retrieval status if provided
        parsed_ret_status: Optional[RetrievalStatus] = None
        if retrieval_status is not None:
            try:
                parsed_ret_status = (
                    retrieval_status
                    if isinstance(retrieval_status, RetrievalStatus)
                    else RetrievalStatus(str(retrieval_status).lower())
                )
            except ValueError:
                parsed_ret_status = None

        # 4. Respect M2.1/M2.2 ambiguous boundary (Clarification is Milestone 3)
        if parsed_qtype == QueryType.AMBIGUOUS or parsed_ret_status == RetrievalStatus.CLARIFICATION_REQUIRED:
            msg = (
                retrieval_explanation
                or "This query is ambiguous and requires clarification before a grounded response can be generated."
            )
            return self._build_refusal_response(
                original_query=query,
                query_type=QueryType.AMBIGUOUS,
                generation_status=GenerationStatus.CLARIFICATION_REQUIRED,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                unavailable_message=msg,
                confidence_explanation="Low confidence: query is ambiguous and deferred to Milestone 3 clarification.",
                session_id=session_id,
            )

        # 5. Validate retrieved_chunks and filter by minimum relevance threshold
        chunks_in = list(retrieved_chunks or [])
        if has_sufficient_context is False or parsed_ret_status in (
            RetrievalStatus.UNAVAILABLE,
            RetrievalStatus.EMPTY_CORPUS,
            RetrievalStatus.INVALID_QUERY,
            RetrievalStatus.ERROR,
        ):
            msg = retrieval_explanation or self.UNAVAILABLE_FALLBACK_TEXT
            max_s = max((float(c.similarity_score) for c in chunks_in), default=0.0)
            return self._build_refusal_response(
                original_query=query,
                query_type=parsed_qtype,
                generation_status=GenerationStatus.UNAVAILABLE,
                groundedness_status=GroundednessStatus.INSUFFICIENT_EVIDENCE,
                unavailable_message=msg,
                confidence_explanation=(
                    "Low application-level confidence: upstream retrieval reported insufficient relevant context."
                ),
                confidence_score=min(max(0.0, max_s), 0.34),
                session_id=session_id,
            )

        supporting_chunks = sorted(
            [c for c in chunks_in if float(c.similarity_score) >= threshold],
            key=lambda c: float(c.similarity_score),
            reverse=True,
        )

        if not supporting_chunks:
            max_seen = max((float(c.similarity_score) for c in chunks_in), default=-1.0)
            if chunks_in:
                msg = (
                    f"{self.UNAVAILABLE_FALLBACK_TEXT} "
                    f"Highest retrieved similarity score ({max_seen:.4f}) is below the minimum evidence threshold ({threshold:.2f})."
                )
            else:
                msg = retrieval_explanation or (
                    f"{self.UNAVAILABLE_FALLBACK_TEXT} No retrieved chunks were supplied."
                )
            return self._build_refusal_response(
                original_query=query,
                query_type=parsed_qtype,
                generation_status=GenerationStatus.UNAVAILABLE,
                groundedness_status=GroundednessStatus.INSUFFICIENT_EVIDENCE,
                unavailable_message=msg,
                confidence_explanation=(
                    f"Low application-level confidence: 0 retrieved chunks met the minimum threshold ({threshold:.2f})."
                ),
                confidence_score=min(max(0.0, max_seen), 0.34) if chunks_in else 0.0,
                session_id=session_id,
            )

        # 6. Build grounded prompt & invoke modular generation provider
        prompt = self.build_prompt(query=query.strip(), query_type=parsed_qtype, chunks=supporting_chunks)
        try:
            raw_answer = self.provider.generate(
                prompt=prompt,
                query=query.strip(),
                query_type=parsed_qtype,
                chunks=supporting_chunks,
            )
        except Exception as exc:
            return self._build_refusal_response(
                original_query=query,
                query_type=parsed_qtype,
                generation_status=GenerationStatus.GENERATION_ERROR,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                unavailable_message=f"Response generation failed safely due to an internal provider error: {str(exc)}",
                confidence_explanation="Low confidence: generation provider raised an unexpected error.",
                prompt_used=prompt,
                session_id=session_id,
            )

        # 7. Enforce groundedness & citation integrity check
        is_grounded, block_reason = self._verify_generated_answer_grounding(raw_answer, supporting_chunks)
        if not is_grounded:
            refusal_msg = (
                f"Unable to deliver a verified grounded answer. {block_reason} "
                f"No unsupported claims or fabricated citations were returned."
            )
            return self._build_refusal_response(
                original_query=query,
                query_type=parsed_qtype,
                generation_status=GenerationStatus.UNAVAILABLE,
                groundedness_status=GroundednessStatus.UNSUPPORTED_BLOCKED,
                unavailable_message=refusal_msg,
                confidence_explanation=f"Low application-level confidence: {block_reason}",
                confidence_score=0.0,
                prompt_used=prompt,
                session_id=session_id,
            )

        # 8. Build verifiable citations & transparent confidence indicator
        citations = self._build_citations(supporting_chunks, source_metadata=source_metadata)
        confidence = self.calculate_confidence(
            query=query.strip(),
            supporting_chunks=supporting_chunks,
            has_sufficient_evidence=True,
        )

        return ResponseGenerationResponse(
            original_query=query,
            query_type=parsed_qtype,
            generated_answer=raw_answer.strip(),
            citations=citations,
            confidence=confidence,
            groundedness_status=GroundednessStatus.GROUNDED,
            generation_status=GenerationStatus.ANSWERED,
            has_sufficient_evidence=True,
            unavailable_message=None,
            provider_name=self.provider.provider_name,
            prompt_used=prompt,
            session_id=session_id,
        )

    def generate_from_retrieval(
        self,
        retrieval_response: RetrievalAgentResponse,
        min_relevance_threshold: Optional[float] = None,
    ) -> ResponseGenerationResponse:
        """Direct modular handoff accepting an M2.2 RetrievalAgentResponse."""
        if not isinstance(retrieval_response, RetrievalAgentResponse):
            return self._build_refusal_response(
                original_query="",
                query_type=QueryType.AMBIGUOUS,
                generation_status=GenerationStatus.INVALID_INPUT,
                groundedness_status=GroundednessStatus.NOT_APPLICABLE,
                unavailable_message="Invalid input: expected a RetrievalAgentResponse instance from M2.2.",
                confidence_explanation="Low confidence: invalid retrieval payload type.",
            )

        return self.generate_response(
            query=retrieval_response.original_query,
            query_type=retrieval_response.query_type,
            retrieved_chunks=retrieval_response.retrieved_chunks,
            relevance_scores=retrieval_response.relevance_scores,
            source_metadata=retrieval_response.source_metadata,
            has_sufficient_context=retrieval_response.has_sufficient_context,
            retrieval_status=retrieval_response.retrieval_status,
            retrieval_explanation=retrieval_response.explanation,
            min_relevance_threshold=(
                retrieval_response.similarity_threshold
                if min_relevance_threshold is None
                else min_relevance_threshold
            ),
            session_id=retrieval_response.session_id,
        )
