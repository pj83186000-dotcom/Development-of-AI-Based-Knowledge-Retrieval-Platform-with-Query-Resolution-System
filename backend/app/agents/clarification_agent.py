"""Clarification Agent (CA) module for Milestone 3.1.

Detects ambiguous, incomplete, multi-interpretation, context-dependent, or
unresolved multi-part queries, generates targeted follow-up questions, maintains
original query context while awaiting clarification, and merges the user's
clarification response into a refined query for downstream resolution.
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.app.agents.query_understanding import (
    QueryType,
    QueryUnderstandingAgent,
    QueryUnderstandingResult,
    extract_topic_terms as _extract_topic_terms,
    has_dangling_pronoun,
)


class AmbiguityReason(str, Enum):
    """Categorized reasons a query requires clarification."""
    NONE = "none"
    EMPTY_OR_INVALID = "empty_or_invalid"
    UNCLEAR_TERMINOLOGY = "unclear_terminology"
    MISSING_CONTEXT = "missing_context"
    MULTIPLE_INTERPRETATIONS = "multiple_interpretations"
    INCOMPLETE_REQUEST = "incomplete_request"
    UNRESOLVED_MULTIPART = "unresolved_multipart"


class PendingClarification(BaseModel):
    """Held query context while waiting for the user's clarification reply."""
    session_id: str
    original_query: str
    clarification_question: str
    ambiguity_reason: AmbiguityReason
    sub_queries: List[str] = Field(default_factory=list)
    suggested_options: List[str] = Field(default_factory=list)


class ClarificationAnalysis(BaseModel):
    """Structured output returned by ClarificationAgent.analyze_query()."""
    original_query: str
    requires_clarification: bool
    ambiguity_reason: AmbiguityReason = AmbiguityReason.NONE
    clarification_question: Optional[str] = None
    suggested_options: List[str] = Field(default_factory=list)
    is_multipart: bool = False
    sub_queries: List[str] = Field(default_factory=list)
    unresolved_parts: List[str] = Field(default_factory=list)
    can_resolve_together: bool = True
    diagnostic: str = ""


class ClarificationResolution(BaseModel):
    """Result of combining an original query with a user's clarification response."""
    original_query: str
    clarification_response: str
    refined_query: str
    still_requires_clarification: bool = False
    follow_up_question: Optional[str] = None
    reason: str = ""


class ClarificationRequest(BaseModel):
    """API request payload for POST /api/agents/clarify."""
    query: str = Field(..., description="Original user query or clarification reply")
    session_id: Optional[str] = Field(default=None)
    clarification_response: Optional[str] = Field(
        default=None,
        description="Optional clarification answer to refine a pending or supplied query",
    )
    available_domains: List[str] = Field(default_factory=list)


class ClarificationResponse(BaseModel):
    """API response payload for POST /api/agents/clarify."""
    session_id: Optional[str] = None
    original_query: str
    requires_clarification: bool
    ambiguity_reason: AmbiguityReason
    clarification_question: Optional[str] = None
    suggested_options: List[str] = Field(default_factory=list)
    is_multipart: bool = False
    sub_queries: List[str] = Field(default_factory=list)
    can_resolve_together: bool = True
    refined_query: Optional[str] = None
    diagnostic: str = ""


class ClarificationAgent:
    """Milestone 3.1 Clarification Agent.

    Time Complexity: O(L + M * P) where L is query length, M is number of sub-clauses
    in a multi-part query (typically <= 4), and P is the constant regex rule count.
    Space Complexity: O(L + S) where S is the number of active pending sessions.
    """

    _INCOMPLETE_PATTERNS = (
        re.compile(r"^\s*(?:compare|contrast)\s+[a-zA-Z0-9_\-\s]{1,40}$", re.IGNORECASE),
        re.compile(r"^\s*(?:difference|differences)\s+between\s+[a-zA-Z0-9_\-\s]{1,40}$", re.IGNORECASE),
        re.compile(r"^\s*(?:steps?|guide|instructions?|procedure|protocol)\s+(?:to|for)\s*$", re.IGNORECASE),
        re.compile(r"^\s*(?:how\s+(?:to|do\s+i|can\s+i)|what\s+(?:is|are))\s*[?\.]*$", re.IGNORECASE),
        re.compile(r".+\b(?:versus|vs\.?|compared\s+to|and)\s*[?\.]*$", re.IGNORECASE),
    )

    _GENERIC_MULTI_INTERP_TERMS = {
        "policy": ("network security policy", "expense reimbursement policy"),
        "policies": ("network security policy", "expense reimbursement policy"),
        "guidelines": ("hospital patient triage guidelines", "deployment pipeline guidelines"),
        "guideline": ("hospital patient triage guidelines", "deployment pipeline guidelines"),
        "protocol": ("clinical trial protocol", "network security / mTLS protocol"),
        "protocols": ("clinical trial protocol", "network security / mTLS protocol"),
        "metrics": ("server incident metrics", "quarterly budget variance metrics"),
        "ranges": ("vital signs reference ranges", "procurement spend ranges"),
        "range": ("vital signs reference ranges", "procurement spend ranges"),
        "setup": ("Kubernetes cluster setup", "vendor onboarding setup"),
        "configuration": ("Kubernetes rolling update configuration", "network security configuration"),
        "architecture": ("Kubernetes cluster architecture", "system architecture"),
        "schedule": ("pediatric vaccination schedule", "deployment schedule"),
        "levels": ("ESI triage levels", "clinical trial phases"),
        "approval": ("expense reimbursement approval thresholds", "vendor onboarding approval"),
        "audit": ("SOX financial audit controls", "security vulnerability audit"),
        "budget": ("quarterly budget variance", "department budget limits"),
    }

    _PRONOUN_RE = re.compile(r"\b(it|this|that|they|them|these|those|its|their)\b", re.IGNORECASE)
    _MULTIPART_CLAUSE_SPLIT_RE = re.compile(r"\s*[;?]+\s*")
    _AND_QUESTION_SPLIT_RE = re.compile(
        r"\s+\band\b\s+(?=(?:what|how|which|when|where|who|why|compare|explain|define|list|show|tell)\b)",
        re.IGNORECASE,
    )

    def __init__(self, understanding_agent: Optional[QueryUnderstandingAgent] = None):
        self.qua = understanding_agent or QueryUnderstandingAgent(use_embeddings=False)
        self._pending_by_session: Dict[str, PendingClarification] = {}

    def get_pending(self, session_id: Optional[str]) -> Optional[PendingClarification]:
        if not session_id:
            return None
        return self._pending_by_session.get(session_id)

    def set_pending(self, pending: PendingClarification) -> None:
        self._pending_by_session[pending.session_id] = pending

    def clear_pending(self, session_id: Optional[str]) -> None:
        if session_id:
            self._pending_by_session.pop(session_id, None)

    @classmethod
    def split_multipart_query(cls, query: str) -> List[str]:
        """Split a compound query into distinct sub-questions/requirements."""
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        parts: List[str] = []
        for segment in cls._MULTIPART_CLAUSE_SPLIT_RE.split(cleaned):
            seg = segment.strip()
            if not seg:
                continue
            sub_segs = [s.strip() for s in cls._AND_QUESTION_SPLIT_RE.split(seg) if s.strip()]
            parts.extend(sub_segs)
        return parts

    def _detect_incomplete(self, text: str) -> Optional[str]:
        stripped = text.strip()
        if not stripped:
            return "The request is empty."
        # Exclude valid "compare X vs Y" or "compare X and Y" or "difference between X and Y"
        has_pair = bool(
            re.search(r"\b(?:vs\.?|versus|and)\b\s+\S+", stripped, flags=re.IGNORECASE)
            and not re.search(r"\b(?:vs\.?|versus|and)\s*[?\.]*$", stripped, flags=re.IGNORECASE)
        )
        if re.match(r"^\s*(?:compare|contrast|difference|differences)\b", stripped, flags=re.IGNORECASE) and not has_pair:
            return "Your comparison request names only one item or is missing the second item to compare against."
        for pat in self._INCOMPLETE_PATTERNS:
            if pat.match(stripped):
                return "Your request appears incomplete and is missing the target topic or second comparison item."
        return None

    def _detect_generic_multi_interpretation(
        self,
        query: str,
        entities: List[str],
        available_domains: Optional[List[str]] = None,
    ) -> Optional[tuple[str, List[str]]]:
        """Detect underspecified generic requests like 'explain the policy' or 'show the guidelines'."""
        tokens = re.findall(r"[a-zA-Z0-9_\-]+", query.lower())
        content_tokens = [
            t for t in tokens
            if t not in {
                "what", "is", "are", "the", "a", "an", "tell", "me", "about", "explain",
                "show", "give", "get", "how", "do", "i", "check", "find", "please", "can", "you",
            }
        ]
        # Only flag if there are NO specific entities and <= 2 content words matching a generic ambiguous noun
        if not entities and 1 <= len(content_tokens) <= 2:
            for tok in content_tokens:
                if tok in self._GENERIC_MULTI_INTERP_TERMS:
                    options = list(self._GENERIC_MULTI_INTERP_TERMS[tok])
                    if available_domains and len(available_domains) > 1:
                        domain_note = f" across your uploaded domains ({', '.join(available_domains)})"
                    else:
                        domain_note = ""
                    question = (
                        f"Your query mentions '{tok}'{domain_note}, which can refer to several topics. "
                        f"Which specific {tok} do you mean (e.g., {options[0]} or {options[1]})?"
                    )
                    return question, options
        return None

    def analyze_query(
        self,
        query: Any,
        understanding: Optional[QueryUnderstandingResult] = None,
        has_resolved_context: bool = False,
        missing_prior_context: bool = False,
        available_domains: Optional[List[str]] = None,
    ) -> ClarificationAnalysis:
        """Inspect query and M2.1 understanding output to decide if clarification is needed."""
        if query is None or not isinstance(query, str) or not query.strip():
            return ClarificationAnalysis(
                original_query="" if query is None else str(query),
                requires_clarification=True,
                ambiguity_reason=AmbiguityReason.EMPTY_OR_INVALID,
                clarification_question="Please enter a specific question about your uploaded documents.",
                diagnostic="Query was empty or non-string.",
            )

        if not re.search(r"\w", query):
            return ClarificationAnalysis(
                original_query=query,
                requires_clarification=True,
                ambiguity_reason=AmbiguityReason.EMPTY_OR_INVALID,
                clarification_question="Your message contains only punctuation or symbols. What would you like to ask about the documents?",
                diagnostic="Query contained only punctuation.",
            )

        # If conversation memory explicitly flagged missing prior context for a follow-up pronoun
        if missing_prior_context:
            return ClarificationAnalysis(
                original_query=query,
                requires_clarification=True,
                ambiguity_reason=AmbiguityReason.MISSING_CONTEXT,
                clarification_question=(
                    "Your question refers to a previous topic or item ('it', 'this', or 'that'), "
                    "but there is no earlier conversation context in this session. "
                    "Which specific component, document, or topic are you referring to?"
                ),
                diagnostic="Follow-up query depends on unavailable prior conversation context.",
            )

        sub_queries = self.split_multipart_query(query)
        is_multipart = len(sub_queries) > 1

        # Evaluate multi-part queries part by part
        if is_multipart:
            unresolved: List[str] = []
            resolved_parts: List[str] = []
            compound_has_dangling = has_dangling_pronoun(query)
            lead_subject = " ".join(_extract_topic_terms(sub_queries[0])[:3])

            for part_idx, part in enumerate(sub_queries):
                eval_part = part
                if (
                    part_idx > 0
                    and not compound_has_dangling
                    and lead_subject
                    and self._PRONOUN_RE.search(part)
                ):
                    eval_part = self._PRONOUN_RE.sub(lead_subject, part, count=1)

                part_res = self.qua.understand_query(eval_part)
                incomplete_msg = self._detect_incomplete(eval_part)
                if (
                    part_res.query_type == QueryType.AMBIGUOUS
                    or part_res.requires_clarification
                    or incomplete_msg is not None
                ):
                    unresolved.append(part)
                else:
                    resolved_parts.append(eval_part)

            if unresolved:
                unresolved_str = "; ".join(f"'{u}'" for u in unresolved)
                return ClarificationAnalysis(
                    original_query=query,
                    requires_clarification=True,
                    ambiguity_reason=AmbiguityReason.UNRESOLVED_MULTIPART,
                    clarification_question=(
                        f"Your multi-part question has an unclear or incomplete requirement ({unresolved_str}). "
                        f"Could you clarify what specifically you need for {unresolved_str}?"
                    ),
                    is_multipart=True,
                    sub_queries=sub_queries,
                    unresolved_parts=unresolved,
                    can_resolve_together=False,
                    diagnostic=f"Multi-part query contains {len(unresolved)} unresolved part(s).",
                )

            return ClarificationAnalysis(
                original_query=query,
                requires_clarification=False,
                ambiguity_reason=AmbiguityReason.NONE,
                is_multipart=True,
                sub_queries=sub_queries,
                unresolved_parts=[],
                can_resolve_together=True,
                diagnostic=f"Multi-part query has {len(sub_queries)} clear sub-requirements that can be resolved together.",
            )

        # Single-part checks
        incomplete_msg = self._detect_incomplete(query)
        if incomplete_msg:
            return ClarificationAnalysis(
                original_query=query,
                requires_clarification=True,
                ambiguity_reason=AmbiguityReason.INCOMPLETE_REQUEST,
                clarification_question=(
                    f"{incomplete_msg} Please provide the missing detail or second item you want to include."
                ),
                sub_queries=[query.strip()],
                diagnostic=incomplete_msg,
            )

        u = understanding or self.qua.understand_query(query)

        # Check generic multi-interpretation queries (unless prior conversation resolved context)
        if not has_resolved_context:
            multi = self._detect_generic_multi_interpretation(
                query, u.key_entities, available_domains=available_domains
            )
            if multi is not None:
                question, options = multi
                return ClarificationAnalysis(
                    original_query=query,
                    requires_clarification=True,
                    ambiguity_reason=AmbiguityReason.MULTIPLE_INTERPRETATIONS,
                    clarification_question=question,
                    suggested_options=options,
                    sub_queries=[query.strip()],
                    diagnostic="Generic query matches multiple possible interpretations.",
                )

        # Check M2.1 ambiguity classification (skip if conversation memory already resolved context)
        if not has_resolved_context and (u.query_type == QueryType.AMBIGUOUS or u.requires_clarification):
            lower_reason = u.reason.lower()
            if "pronoun" in lower_reason:
                amb_reason = AmbiguityReason.MISSING_CONTEXT
                question = (
                    "Your question uses a pronoun ('it', 'this', or 'that') without naming the subject. "
                    "What specific topic, system, or document are you asking about?"
                )
            else:
                amb_reason = AmbiguityReason.UNCLEAR_TERMINOLOGY
                topic_hint = u.normalized_query or query.strip()
                question = (
                    f"'{topic_hint}' needs a bit more context. "
                    f"What specifically about '{topic_hint}' would you like (definition, steps, threshold values, or comparison)?"
                )

            options: List[str] = []
            if u.key_entities:
                options = [
                    f"Definition or role of {u.key_entities[0]}",
                    f"Step-by-step procedure for {u.key_entities[0]}",
                ]

            return ClarificationAnalysis(
                original_query=query,
                requires_clarification=True,
                ambiguity_reason=amb_reason,
                clarification_question=question,
                suggested_options=options,
                sub_queries=[query.strip()],
                diagnostic=u.reason,
            )

        return ClarificationAnalysis(
            original_query=query,
            requires_clarification=False,
            ambiguity_reason=AmbiguityReason.NONE,
            sub_queries=[query.strip()],
            diagnostic="Query is clear and ready for retrieval.",
        )

    def combine_clarification(
        self,
        original_query: str,
        clarification_response: Any,
        ambiguity_reason: AmbiguityReason = AmbiguityReason.UNCLEAR_TERMINOLOGY,
    ) -> ClarificationResolution:
        """Combine original query and user clarification reply into a refined query."""
        if (
            clarification_response is None
            or not isinstance(clarification_response, str)
            or not clarification_response.strip()
            or not re.search(r"\w", clarification_response)
        ):
            return ClarificationResolution(
                original_query=original_query,
                clarification_response="" if clarification_response is None else str(clarification_response),
                refined_query=original_query,
                still_requires_clarification=True,
                follow_up_question="Your clarification reply was empty. Please provide specific details to clarify your question.",
                reason="Empty or punctuation-only clarification response.",
            )

        reply = clarification_response.strip().rstrip("?.!")
        orig = original_query.strip()

        # If the user entered a full self-contained question as their clarification, use it directly
        reply_u = self.qua.understand_query(reply)
        if len(reply.split()) >= 5 and reply_u.query_type != QueryType.AMBIGUOUS and not self._PRONOUN_RE.search(reply):
            refined = reply if reply.endswith(("?", ".")) else f"{reply}?"
            return ClarificationResolution(
                original_query=orig,
                clarification_response=clarification_response.strip(),
                refined_query=refined,
                still_requires_clarification=False,
                reason="Clarification provided a complete refined question.",
            )

        # Merge based on ambiguity type
        if ambiguity_reason == AmbiguityReason.MISSING_CONTEXT and self._PRONOUN_RE.search(orig):
            # Replace first dangling pronoun with clarified subject
            refined = self._PRONOUN_RE.sub(reply, orig, count=1)
        elif ambiguity_reason == AmbiguityReason.INCOMPLETE_REQUEST:
            if re.match(r"^\s*(?:compare|contrast)\b", orig, flags=re.IGNORECASE):
                if re.match(r"^(?:versus|vs\.?|and|with)\b", reply, flags=re.IGNORECASE):
                    refined = f"{orig.rstrip('?.!')} {reply}?"
                else:
                    refined = f"{orig.rstrip('?.!')} versus {reply}?"
            else:
                refined = f"{orig.rstrip('?.!')} {reply}?"
        elif len(orig.split()) <= 2:
            # Isolated term like 'dosage' + 'pediatric hepatitis B' -> 'What is the dosage for pediatric hepatitis B?'
            clean_orig = orig.rstrip("?.!")
            refined = f"What is the {clean_orig} for {reply}?"
        else:
            clean_orig = orig.rstrip("?.!")
            refined = f"{clean_orig} regarding {reply}?"

        # Validate refined query isn't still ambiguous
        refined_check = self.analyze_query(refined, has_resolved_context=True)
        if refined_check.requires_clarification:
            return ClarificationResolution(
                original_query=orig,
                clarification_response=clarification_response.strip(),
                refined_query=refined,
                still_requires_clarification=True,
                follow_up_question=refined_check.clarification_question,
                reason="Refined query still requires additional clarification.",
            )

        return ClarificationResolution(
            original_query=orig,
            clarification_response=clarification_response.strip(),
            refined_query=refined,
            still_requires_clarification=False,
            reason="Successfully combined original query and clarification response.",
        )
