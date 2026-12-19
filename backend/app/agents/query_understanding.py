"""Query Understanding Agent (QUA) module for Milestone 2.1.

Interprets user intent, extracts domain entities, and classifies queries
into four categories: Factual, Procedural, Comparative, and Ambiguous.
Generates structured output and routes factual/procedural/comparative queries
to the Retrieval Agent and ambiguous queries to clarification.
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field

from backend.app.ingestion.cleaner import clean_text
from backend.app.ingestion.embedder import encode_query, get_embedding_model

_SHARED_ANCHOR_EMBEDDINGS: Optional[Dict["QueryType", np.ndarray]] = None

_PRONOUN_RE = re.compile(r"\b(it|this|that|they|them|these|those|its|their)\b", re.IGNORECASE)
_CLAUSE_JOIN_RE = re.compile(r"(?:[,;]|\b(?:and|where|when|while|because|after|before|so)\b)", re.IGNORECASE)
_FOLLOWUP_LEAD_RE = re.compile(
    r"^\s*(?:and|also|what about|how about|tell me more|more details|explain more|"
    r"can you elaborate|same for|compare that|what else|why|how)\b",
    re.IGNORECASE,
)
_TOPIC_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "its", "me", "more", "of", "on", "or",
    "tell", "that", "the", "their", "them", "these", "this", "those", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "you", "your", "about",
})
_TOPIC_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]*")


def extract_topic_terms(text: str) -> List[str]:
    """Extract ordered, deduplicated content terms from a query."""
    seen = set()
    terms: List[str] = []
    for tok in _TOPIC_TOKEN_RE.findall((text or "").lower()):
        if len(tok) >= 2 and tok not in _TOPIC_STOPWORDS and tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms


def has_dangling_pronoun(query: str) -> bool:
    """Return True if a pronoun likely refers to external/prior context rather than an earlier clause subject."""
    stripped = (query or "").strip()
    if not _PRONOUN_RE.search(stripped):
        return False

    clauses = [c.strip() for c in _CLAUSE_JOIN_RE.split(stripped) if c.strip()]
    if len(clauses) >= 2 and not _PRONOUN_RE.search(clauses[0]):
        if extract_topic_terms(clauses[0]) and not _FOLLOWUP_LEAD_RE.match(clauses[1]):
            return False
    return True


class QueryType(str, Enum):
    """Supported query taxonomy categories for Milestone 2.1."""
    FACTUAL = "factual"
    PROCEDURAL = "procedural"
    COMPARATIVE = "comparative"
    AMBIGUOUS = "ambiguous"


class RoutingTarget(str, Enum):
    """Downstream agent routing targets."""
    RETRIEVAL_AGENT = "retrieval_agent"
    CLARIFICATION_SYSTEM = "clarification_system"


class QueryUnderstandingRequest(BaseModel):
    """Input payload for Query Understanding Agent."""
    query: str = Field(..., description="Natural language query string")
    session_id: Optional[str] = Field(None, description="Optional session ID")
    domain_hint: Optional[str] = Field(None, description="Optional domain hint")


class QueryUnderstandingResult(BaseModel):
    """Structured output returned by the Query Understanding Agent."""
    original_query: str = Field(..., description="Original user query as submitted")
    query_type: QueryType = Field(..., description="Classified query category")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Classification confidence score [0.0, 1.0]")
    routing_target: RoutingTarget = Field(..., description="Target downstream workflow")
    reason: str = Field(..., description="Brief justification for the classification decision")
    requires_clarification: bool = Field(..., description="True when the query must be clarified before retrieval")
    clarification_message: Optional[str] = Field(
        default=None,
        description="Clear request for clarification when query is classified as ambiguous",
    )
    detected_domain: Optional[str] = Field(None, description="Inferred domain if recognized")
    key_entities: List[str] = Field(default_factory=list, description="Extracted domain keywords and entity phrases")
    normalized_query: str = Field(..., description="Cleaned, standardized search query text")
    intent_scores: Dict[str, float] = Field(default_factory=dict, description="Score distribution across all 4 intent classes")


class QueryUnderstandingAgent:
    """Front-door agent that validates, classifies, and routes user queries.

    Time Complexity per query: O(L * P + d) where L is query length, P is the constant
    count of pre-compiled regex rules, and d=384 is the MiniLM embedding dimension
    (anchor vectors and embedding model are cached once per process).
    Space Complexity: O(d) for the query vector and O(L) for normalized text.
    """

    COMPARATIVE_PATTERNS = [
        r"\b(?:compare|contrasting|contrasted|difference between|differences between)\b",
        r"\b(?:versus|vs\.?|v/s)\b",
        r"\bhow (?:does|do) .+ (?:differ|vary) from\b",
        r"\b(?:better|worse|faster|safer|higher|lower) than\b",
        r"\b(?:pros and cons|trade-offs|tradeoffs|advantages and disadvantages)\b",
        r"\b(?:distinguish between|distinction between)\b",
        r"\b(?:compared to|relative to)\b",
        r"\b(?:neither|either) .+ or\b",
    ]

    PROCEDURAL_PATTERNS = [
        r"\bhow (?:to|do i|can i|can we|should i|to correctly)\b",
        r"\bsteps? (?:to|for|in|involved in)\b",
        r"\b(?:step-by-step|walkthrough|walk me through|guide to|instructions for)\b",
        r"\b(?:procedure|protocol|workflow|guidelines?|checklist) for\b",
        r"\bhow (?:is|are) .+ (?:configured|deployed|installed|setup|managed|triage|administered|executed|calculated|onboarded|approved)\b",
        r"\b(?:setup|configure|deploy|install|restart|upgrade|scale|roll back|triage|onboard)\b",
        r"\bwhat (?:are the steps|is the process|is the procedure|action occurs|happens when|to do when)\b",
        r"\bwhat should be done\b",
    ]

    FACTUAL_PATTERNS = [
        r"\bwhat (?:is|are|was|were|does|do|did)\b",
        r"\bdefine\b|\bdefinition of\b|\bexplain\b|\bdescribe\b",
        r"\bwhat is the (?:role|purpose|function|meaning|definition|range|value|limit|cap|cutoff|threshold|retention)\b",
        r"\b(?:which port|what port|default port|port number)\b",
        r"\bhow (?:many|much|long|often)\b",
        r"\b(?:normal range|reference range|resting heart rate|safe dosage|cutoff threshold|approval threshold|per diem)\b",
        r"\bwho (?:is|are|developed|invented|approves)\b",
        r"\bwhen (?:was|is|does|do)\b",
        r"\bdoes .+ (?:support|have|contain|require)\b",
        r"\bis .+ (?:required|supported|allowed|safe|mandatory)\b",
    ]

    DANGLING_PRONOUNS = [
        r"\b(?:it|this|that|they|them|these|those)\b",
    ]

    CLOUD_ENTITIES = [
        "kubernetes", "k8s", "etcd", "pod", "pods", "kubelet", "kube-proxy", "ingress",
        "container", "docker", "ci/cd", "cluster", "zero trust", "helm", "devops",
        "prometheus", "grafana", "tls", "mtls", "control plane", "worker node",
        "load balancer", "microservice", "service mesh", "istio", "trivy", "vulnerability scan",
    ]

    HEALTHCARE_ENTITIES = [
        "heart rate", "resting heart rate", "bpm", "neonate", "adult", "pediatric",
        "clinical trial", "phase 1", "phase 2", "phase 3", "helsinki", "declaration of helsinki",
        "esi", "triage", "emergency severity index", "vital signs", "blood pressure",
        "adverse event", "informed consent", "respiratory rate", "body temperature",
        "pulse oximetry", "irb", "investigational new drug", "pharmacokinetics",
    ]

    FINANCE_COMPLIANCE_ENTITIES = [
        "expense", "reimbursement", "per diem", "lodging", "receipt", "vendor",
        "procurement", "purchase order", "invoice", "w-9", "w-8ben", "sox",
        "sarbanes-oxley", "audit", "segregation of duties", "journal entry",
        "budget", "variance", "cost center", "cfo", "controller", "erp", "compliance",
        "rfp", "micro-purchase",
    ]

    _ABBREVIATION_EXPANSIONS = {
        "k8s": "kubernetes",
        "mtls": "mutual tls",
        "po": "purchase order",
        "sox": "sarbanes-oxley sox",
        "rfp": "request for proposal rfp",
    }

    _CLOUD_ENTITY_SET = frozenset(CLOUD_ENTITIES)
    _HEALTHCARE_ENTITY_SET = frozenset(HEALTHCARE_ENTITIES)
    _FINANCE_ENTITY_SET = frozenset(FINANCE_COMPLIANCE_ENTITIES)
    _QUESTION_WORDS = frozenset(
        {"what", "how", "who", "when", "why", "which", "compare", "define", "steps", "explain", "describe"}
    )

    _COMPILED_COMPARATIVE = tuple(re.compile(p) for p in COMPARATIVE_PATTERNS)
    _COMPILED_PROCEDURAL = tuple(re.compile(p) for p in PROCEDURAL_PATTERNS)
    _COMPILED_FACTUAL = tuple(re.compile(p) for p in FACTUAL_PATTERNS)
    _COMPILED_PRONOUNS = tuple(re.compile(p) for p in DANGLING_PRONOUNS)
    _ENTITY_PATTERN = re.compile(
        r"\b(?:"
        + "|".join(
            re.escape(t)
            for t in sorted(
                CLOUD_ENTITIES + HEALTHCARE_ENTITIES + FINANCE_COMPLIANCE_ENTITIES,
                key=len,
                reverse=True,
            )
        )
        + r")\b"
    )

    MAX_QUERY_LENGTH = 1000

    CLASSIFICATION_PROMPTS: Dict[str, str] = {
        "system_prompt": (
            "You are the Query Understanding Agent for an AI-Based Knowledge Retrieval Platform. "
            "Classify the user's natural-language query into exactly one of four categories: "
            "factual, procedural, comparative, or ambiguous."
        ),
        QueryType.FACTUAL.value: (
            "Classify as FACTUAL when the user asks for an objective definition, specific metric, "
            "parameter value, threshold, port number, normal range, count, or role of a concept."
        ),
        QueryType.PROCEDURAL.value: (
            "Classify as PROCEDURAL when the user asks how to perform a task, requests step-by-step "
            "instructions, operational guidelines, workflows, troubleshooting sequences, or protocols."
        ),
        QueryType.COMPARATIVE.value: (
            "Classify as COMPARATIVE when the user explicitly compares, contrasts, benchmarks, or "
            "asks for differences, similarities, or trade-offs between two or more entities or protocols."
        ),
        QueryType.AMBIGUOUS.value: (
            "Classify as AMBIGUOUS when the query is empty, punctuation-only, an isolated keyword "
            "fragment without question intent, contains unresolved pronouns without a clear subject, "
            "or lacks sufficient context to retrieve reliably."
        ),
    }

    EXEMPLAR_ANCHORS = {
        QueryType.FACTUAL: [
            "What is the definition, role, or specification of this component?",
            "What is the normal numerical value, range, metric, or threshold for this parameter?",
            "What does this technical term stand for and what are its properties?",
            "Which port number, status code, or version is used by this system?",
        ],
        QueryType.PROCEDURAL: [
            "How do I execute the step-by-step procedure to configure, deploy, or setup this system?",
            "What are the operational steps, guidelines, and workflow protocol to follow?",
            "How can an engineer or clinician perform this technical task from start to finish?",
            "What is the exact sequence of troubleshooting actions to resolve this incident?",
        ],
        QueryType.COMPARATIVE: [
            "Compare and contrast the differences, advantages, and tradeoffs between technology A and technology B.",
            "What is the difference between these two protocols, drugs, architectural patterns, or methodologies?",
            "How does option X compare against option Y in performance, scalability, safety, and functionality?",
            "Compare the characteristics of cohort A versus cohort B.",
        ],
        QueryType.AMBIGUOUS: [
            "vague isolated keyword fragment with no question or actionable context",
            "fix it because it failed and does not work",
            "system issue help",
            "what about that thing?",
        ],
    }

    def __init__(self, use_embeddings: bool = True):
        self.use_embeddings = use_embeddings

    def _get_anchor_embeddings(self) -> Dict[QueryType, np.ndarray]:
        """Compute and cache normalized mean embeddings for category anchors once per process."""
        global _SHARED_ANCHOR_EMBEDDINGS
        if _SHARED_ANCHOR_EMBEDDINGS is None:
            model = get_embedding_model()
            anchors: Dict[QueryType, np.ndarray] = {}
            for qtype, texts in self.EXEMPLAR_ANCHORS.items():
                embs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
                mean_emb = np.mean(embs, axis=0).astype(np.float32)
                norm = float(np.linalg.norm(mean_emb))
                if norm > 0.0:
                    mean_emb = mean_emb / norm
                anchors[qtype] = mean_emb
            _SHARED_ANCHOR_EMBEDDINGS = anchors
        return _SHARED_ANCHOR_EMBEDDINGS

    def _extract_entities(self, text: str) -> List[str]:
        """Extract recognized domain entities in a single O(L) regex pass."""
        if not text:
            return []
        seen = set()
        extracted: List[str] = []
        for match in self._ENTITY_PATTERN.finditer(text.lower()):
            term = match.group(0)
            if term not in seen:
                seen.add(term)
                extracted.append(term)
        return extracted

    def _detect_domain(self, entities: List[str]) -> Optional[str]:
        """Infer knowledge domain in O(|entities|) using frozenset lookups."""
        counts = {
            "cloud_devops": sum(1 for e in entities if e in self._CLOUD_ENTITY_SET),
            "healthcare": sum(1 for e in entities if e in self._HEALTHCARE_ENTITY_SET),
            "finance_compliance": sum(1 for e in entities if e in self._FINANCE_ENTITY_SET),
        }
        best_domain = max(counts, key=lambda d: counts[d])
        best_count = counts[best_domain]
        if best_count == 0:
            return None
        ties = [d for d, c in counts.items() if c == best_count]
        return "general" if len(ties) > 1 else best_domain

    def _expand_query_abbreviations(self, text: str) -> str:
        """Expand known domain abbreviations to improve dense retrieval recall without altering normal text."""
        expanded = text
        for abbr, full in self._ABBREVIATION_EXPANSIONS.items():
            pat = re.compile(rf"\b{re.escape(abbr)}\b", re.IGNORECASE)
            if pat.search(expanded) and full not in expanded.lower():
                expanded = pat.sub(full, expanded)
        return expanded

    def _check_ambiguity_heuristics(
        self,
        raw_query: str,
        cleaned_query: str,
        entities: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Evaluate structural ambiguity heuristics and return clarification prompts."""
        if not raw_query or not raw_query.strip():
            return {
                "reason": "Query is empty or contains only whitespace characters.",
                "clarification": "Please enter a clear question about your uploaded documents.",
                "confidence": 1.0,
            }

        if not re.search(r"\w", raw_query):
            return {
                "reason": "Query consists entirely of punctuation or symbols without semantic content.",
                "clarification": "Your input contains only punctuation or symbols. Please rephrase with a specific question.",
                "confidence": 1.0,
            }

        tokens = cleaned_query.split()
        num_tokens = len(tokens)

        if num_tokens == 1:
            return {
                "reason": f"Query contains only a single isolated token ('{tokens[0]}') without actionable question intent.",
                "clarification": f"'{tokens[0]}' is too brief to determine what you want to know. Please specify your question about '{tokens[0]}'.",
                "confidence": 0.95,
            }

        if num_tokens <= 2:
            has_question_word = any(
                w.lower().strip("?!.,;:") in self._QUESTION_WORDS for w in tokens
            )
            if not has_question_word:
                return {
                    "reason": f"Query is an underspecified fragment ('{cleaned_query}') lacking question phrasing or context.",
                    "clarification": f"Please clarify what you would like to know about '{cleaned_query}' (for example, a definition, steps, or comparison).",
                    "confidence": 0.90,
                }

        # 5. Dangling pronoun without clear subject in the query
        lower_q = cleaned_query.lower()
        has_pronoun = any(p.search(lower_q) for p in self._COMPILED_PRONOUNS)
        if has_pronoun and not entities and num_tokens <= 5:
            return {
                "reason": "Query uses dangling pronouns ('it', 'that', 'this') without specifying the referenced subject.",
                "clarification": "Your question refers to 'it', 'this', or 'that' without naming the subject. Please specify the component, policy, or topic.",
                "confidence": 0.88,
            }

        return None

    def get_classification_prompt(self, query: str) -> str:
        """Render the structured classification prompt for auditing."""
        return (
            f"{self.CLASSIFICATION_PROMPTS['system_prompt']}\n\n"
            f"Category Rules:\n"
            f"- FACTUAL: {self.CLASSIFICATION_PROMPTS[QueryType.FACTUAL.value]}\n"
            f"- PROCEDURAL: {self.CLASSIFICATION_PROMPTS[QueryType.PROCEDURAL.value]}\n"
            f"- COMPARATIVE: {self.CLASSIFICATION_PROMPTS[QueryType.COMPARATIVE.value]}\n"
            f"- AMBIGUOUS: {self.CLASSIFICATION_PROMPTS[QueryType.AMBIGUOUS.value]}\n\n"
            f"User Query: {query}"
        )

    def _build_fallback_result(
        self,
        raw_query: str,
        reason: str,
        clarification_message: str,
        confidence: float = 0.0,
        domain_hint: Optional[str] = None,
        normalized_query: str = "",
    ) -> QueryUnderstandingResult:
        """Construct a safe ambiguous fallback result for invalid inputs or failures."""
        return QueryUnderstandingResult(
            original_query=raw_query,
            query_type=QueryType.AMBIGUOUS,
            confidence_score=confidence,
            routing_target=RoutingTarget.CLARIFICATION_SYSTEM,
            reason=reason,
            requires_clarification=True,
            clarification_message=clarification_message,
            detected_domain=domain_hint,
            key_entities=[],
            normalized_query=normalized_query,
            intent_scores={
                QueryType.FACTUAL.value: 0.05,
                QueryType.PROCEDURAL.value: 0.05,
                QueryType.COMPARATIVE.value: 0.05,
                QueryType.AMBIGUOUS.value: 0.85,
            },
        )

    def understand_query(
        self,
        query: Any,
        session_id: Optional[str] = None,
        domain_hint: Optional[str] = None,
    ) -> QueryUnderstandingResult:
        """Validate, classify, and route a natural-language query."""
        if query is None:
            return self._build_fallback_result(
                raw_query="",
                reason="Query is empty or contains only whitespace characters.",
                clarification_message="Please enter a non-empty question to search the knowledge base.",
                confidence=1.0,
                domain_hint=domain_hint,
            )

        if not isinstance(query, str):
            return self._build_fallback_result(
                raw_query=str(query),
                reason=f"Invalid query input type '{type(query).__name__}'; expected a natural-language string.",
                clarification_message="Invalid query format. Please submit a plain-text question.",
                confidence=1.0,
                domain_hint=domain_hint,
            )

        if len(query) > self.MAX_QUERY_LENGTH:
            return self._build_fallback_result(
                raw_query=query[:self.MAX_QUERY_LENGTH],
                reason=f"Query exceeds maximum allowed length of {self.MAX_QUERY_LENGTH} characters and requires refinement.",
                clarification_message=f"Please shorten your question to under {self.MAX_QUERY_LENGTH} characters.",
                confidence=0.95,
                domain_hint=domain_hint,
            )

        try:
            return self._classify_valid_string(query, session_id=session_id, domain_hint=domain_hint)
        except Exception as exc:
            return self._build_fallback_result(
                raw_query=query,
                reason=f"Classification fallback triggered due to internal error: {str(exc)}",
                clarification_message="Unable to interpret your query cleanly. Please rephrase your question.",
                confidence=0.0,
                domain_hint=domain_hint,
            )

    def _classify_valid_string(
        self,
        raw_query: str,
        session_id: Optional[str] = None,
        domain_hint: Optional[str] = None,
    ) -> QueryUnderstandingResult:
        """Execute rule + embedding classification on a validated query string."""
        cleaned = clean_text(raw_query) if raw_query.strip() else ""
        search_normalized = self._expand_query_abbreviations(cleaned) if cleaned else ""
        entities = self._extract_entities(search_normalized) if search_normalized else []
        detected_domain = domain_hint or (self._detect_domain(entities) if entities else None)

        ambiguity_info = self._check_ambiguity_heuristics(raw_query, cleaned, entities)
        if ambiguity_info is not None:
            return QueryUnderstandingResult(
                original_query=raw_query,
                query_type=QueryType.AMBIGUOUS,
                confidence_score=ambiguity_info["confidence"],
                routing_target=RoutingTarget.CLARIFICATION_SYSTEM,
                reason=ambiguity_info["reason"],
                requires_clarification=True,
                clarification_message=ambiguity_info["clarification"],
                detected_domain=detected_domain,
                key_entities=entities,
                normalized_query=cleaned,
                intent_scores={
                    QueryType.FACTUAL.value: 0.05,
                    QueryType.PROCEDURAL.value: 0.05,
                    QueryType.COMPARATIVE.value: 0.05,
                    QueryType.AMBIGUOUS.value: 0.85,
                },
            )

        lower_query = cleaned.lower()
        rule_scores = {q: 0.0 for q in QueryType}
        matched_rules: Dict[QueryType, List[str]] = {q: [] for q in QueryType}

        for pat in self._COMPILED_COMPARATIVE:
            if pat.search(lower_query):
                rule_scores[QueryType.COMPARATIVE] += 1.2
                matched_rules[QueryType.COMPARATIVE].append(pat.pattern)

        for pat in self._COMPILED_PROCEDURAL:
            if pat.search(lower_query):
                rule_scores[QueryType.PROCEDURAL] += 1.0
                matched_rules[QueryType.PROCEDURAL].append(pat.pattern)

        for pat in self._COMPILED_FACTUAL:
            if pat.search(lower_query):
                rule_scores[QueryType.FACTUAL] += 1.0
                matched_rules[QueryType.FACTUAL].append(pat.pattern)

        semantic_scores = {q: 0.25 for q in QueryType}
        if self.use_embeddings:
            try:
                q_emb = encode_query(cleaned)
                anchors = self._get_anchor_embeddings()
                for qtype, anchor_vec in anchors.items():
                    sim = float(np.dot(q_emb, anchor_vec))
                    semantic_scores[qtype] = max(0.0, (sim + 1.0) / 2.0)
            except Exception:
                semantic_scores = {q: 0.25 for q in QueryType}

        combined_scores: Dict[QueryType, float] = {}
        for qtype in QueryType:
            score = (rule_scores[qtype] * 0.65) + (semantic_scores[qtype] * 0.35)
            combined_scores[qtype] = max(0.001, score)

        if matched_rules[QueryType.COMPARATIVE]:
            combined_scores[QueryType.COMPARATIVE] += 0.8

        total_score = sum(combined_scores.values())
        norm_scores = {q.value: round(v / total_score, 4) for q, v in combined_scores.items()}

        best_type = max(combined_scores, key=lambda k: combined_scores[k])
        best_confidence = norm_scores[best_type.value]

        if matched_rules[best_type]:
            calibrated_confidence = min(0.99, max(0.85, best_confidence))
        else:
            calibrated_confidence = min(0.95, max(0.65, best_confidence))

        reason = self._build_classification_reason(best_type, entities)

        if best_type in (QueryType.FACTUAL, QueryType.PROCEDURAL, QueryType.COMPARATIVE):
            routing_target = RoutingTarget.RETRIEVAL_AGENT
            requires_clarification = False
            clarification_msg = None
        else:
            routing_target = RoutingTarget.CLARIFICATION_SYSTEM
            requires_clarification = True
            clarification_msg = (
                "Your query is ambiguous or lacks specific context. "
                "Please clarify the topic, document, or specific question you want answered."
            )

        return QueryUnderstandingResult(
            original_query=raw_query,
            query_type=best_type,
            confidence_score=round(calibrated_confidence, 4),
            routing_target=routing_target,
            reason=reason,
            requires_clarification=requires_clarification,
            clarification_message=clarification_msg,
            detected_domain=detected_domain,
            key_entities=entities,
            normalized_query=search_normalized,
            intent_scores=norm_scores,
        )

    @staticmethod
    def _build_classification_reason(best_type: QueryType, entities: List[str]) -> str:
        entity_str = f" referencing domain entities: {', '.join(entities)}" if entities else ""
        if best_type == QueryType.COMPARATIVE:
            return (
                f"Classified as Comparative: Query explicitly requests comparison, contrasting, or differentiation "
                f"between components or protocols{entity_str}."
            )
        if best_type == QueryType.PROCEDURAL:
            return (
                f"Classified as Procedural: Query seeks step-by-step instructions, operational workflow, or configuration "
                f"methodology{entity_str}."
            )
        if best_type == QueryType.FACTUAL:
            return (
                f"Classified as Factual: Query seeks objective factual specifications, definitions, metrics, or parameter "
                f"ranges{entity_str}."
            )
        return (
            "Classified as Ambiguous: Query lacks sufficient detail or contains underspecified references "
            "that require user clarification."
        )
