"""Query Understanding Agent (QUA) module for Milestone 2.1.

Interprets user intent, extracts domain entities, and classifies queries
into exactly four categories: Factual, Procedural, Comparative, and Ambiguous.
Generates structured output and applies deterministic routing toward the
Retrieval Agent or the Clarification System.
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field

from backend.app.ingestion.cleaner import clean_text
from backend.app.ingestion.embedder import encode_query, get_embedding_model

# Module-level cached anchor embeddings (computed once per process)
_SHARED_ANCHOR_EMBEDDINGS: Optional[Dict["QueryType", np.ndarray]] = None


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
    session_id: Optional[str] = Field(None, description="Optional multi-turn session ID")
    domain_hint: Optional[str] = Field(None, description="Optional domain hint (cloud_devops or healthcare)")


class QueryUnderstandingResult(BaseModel):
    """Structured output returned by the Query Understanding Agent."""
    original_query: str = Field(..., description="Original user query as submitted")
    query_type: QueryType = Field(..., description="Classified query category")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Classification confidence score between 0.0 and 1.0")
    routing_target: RoutingTarget = Field(..., description="Target downstream workflow (retrieval_agent or clarification_system)")
    reason: str = Field(..., description="Brief justification for the classification decision")
    requires_clarification: bool = Field(..., description="Flag indicating if the query must be routed for clarification")
    detected_domain: Optional[str] = Field(None, description="Inferred domain (cloud_devops, healthcare, or general)")
    key_entities: List[str] = Field(default_factory=list, description="Extracted domain keywords and entity phrases")
    normalized_query: str = Field(..., description="Cleaned, standardized search query text")
    intent_scores: Dict[str, float] = Field(default_factory=dict, description="Relative probability distribution across all 4 intent classes")


class QueryUnderstandingAgent:
    """Analytical front door agent that interprets user natural-language queries.
    
    Combines rule-based linguistic pattern matching with dense semantic exemplar
    embeddings from all-MiniLM-L6-v2 to classify queries with high precision and
    output structured routing metadata.
    """

    # --- Rule-Based Syntactic & Lexical Patterns ---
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
        r"\b(?:step-by-step|walkthrough|guide to|instructions for)\b",
        r"\b(?:procedure|protocol|workflow|guidelines?|checklist) for\b",
        r"\bhow (?:is|are) .+ (?:configured|deployed|installed|setup|managed|triage|administered|executed|calculated)\b",
        r"\b(?:setup|configure|deploy|install|restart|upgrade|scale|roll back|triage)\b",
        r"\bwhat (?:are the steps|is the process|is the procedure|action occurs|to do when)\b",
        r"\bwhat should be done\b",
    ]

    FACTUAL_PATTERNS = [
        r"\bwhat (?:is|are|was|were|does|do|did)\b",
        r"\bdefine\b|\bdefinition of\b",
        r"\bwhat is the (?:role|purpose|function|meaning|definition|range|value|limit|cutoff)\b",
        r"\b(?:which port|what port|default port|port number)\b",
        r"\bhow (?:many|much|long|often)\b",
        r"\b(?:normal range|reference range|resting heart rate|safe dosage|cutoff threshold)\b",
        r"\bwho (?:is|are|developed|invented)\b",
        r"\bwhen (?:was|is|does)\b",
        r"\bdoes .+ (?:support|have|contain|require)\b",
        r"\bis .+ (?:required|supported|allowed|safe)\b",
    ]

    # --- Ambiguity & Underspecification Heuristics ---
    DANGLING_PRONOUNS = [
        r"\b(?:it|this|that|they|them|these|those)\b",
    ]

    CLOUD_ENTITIES = [
        "kubernetes", "k8s", "etcd", "pod", "pods", "kubelet", "kube-proxy", "ingress",
        "container", "docker", "ci/cd", "cluster", "zero trust", "helm", "devops",
        "prometheus", "grafana", "tls", "mtls", "control plane", "worker node",
        "load balancer", "microservice", "service mesh", "istio", "trivy", "vulnerability scan"
    ]

    HEALTHCARE_ENTITIES = [
        "heart rate", "resting heart rate", "bpm", "neonate", "adult", "pediatric",
        "clinical trial", "phase 1", "phase 2", "phase 3", "helsinki", "declaration of helsinki",
        "esi", "triage", "emergency severity index", "vital signs", "blood pressure",
        "adverse event", "informed consent", "respiratory rate", "body temperature",
        "pulse oximetry", "irb", "investigational new drug", "pharmacokinetics"
    ]

    _CLOUD_ENTITY_SET = frozenset(CLOUD_ENTITIES)
    _HEALTHCARE_ENTITY_SET = frozenset(HEALTHCARE_ENTITIES)
    _QUESTION_WORDS = frozenset(
        {"what", "how", "who", "when", "why", "which", "compare", "define", "steps", "explain"}
    )

    # Pre-compiled patterns for O(L) single-pass entity & intent matching
    _COMPILED_COMPARATIVE = tuple(re.compile(p) for p in COMPARATIVE_PATTERNS)
    _COMPILED_PROCEDURAL = tuple(re.compile(p) for p in PROCEDURAL_PATTERNS)
    _COMPILED_FACTUAL = tuple(re.compile(p) for p in FACTUAL_PATTERNS)
    _COMPILED_PRONOUNS = tuple(re.compile(p) for p in DANGLING_PRONOUNS)
    _ENTITY_PATTERN = re.compile(
        r"\b(?:" + "|".join(re.escape(t) for t in sorted(CLOUD_ENTITIES + HEALTHCARE_ENTITIES, key=len, reverse=True)) + r")\b"
    )

    # --- Formal Classification Prompts & Category Rubrics (M2.1) ---
    MAX_QUERY_LENGTH = 1000

    CLASSIFICATION_PROMPTS: Dict[str, str] = {
        "system_prompt": (
            "You are the Query Understanding Agent for an AI-Based Knowledge Retrieval Platform. "
            "Classify the user's natural-language query into exactly one of four categories: "
            "factual, procedural, comparative, or ambiguous. Return the category, a confidence "
            "score between 0.0 and 1.0, routing target (retrieval_agent for factual/procedural/"
            "comparative; clarification_system for ambiguous), and a brief justification."
        ),
        QueryType.FACTUAL.value: (
            "Classify as FACTUAL when the user asks for an objective definition, specific metric, "
            "parameter value, threshold, port number, normal range, count, or role of a single "
            "concept or entity (e.g., 'What is...', 'How many...', 'Define...')."
        ),
        QueryType.PROCEDURAL.value: (
            "Classify as PROCEDURAL when the user asks how to perform a task, requests step-by-step "
            "instructions, operational guidelines, workflows, troubleshooting sequences, setups, "
            "or clinical/engineering protocols (e.g., 'How do I...', 'Steps to...', 'Protocol for...')."
        ),
        QueryType.COMPARATIVE.value: (
            "Classify as COMPARATIVE when the user explicitly compares, contrasts, benchmarks, or "
            "asks for differences, similarities, or trade-offs between two or more entities, "
            "technologies, cohorts, or protocols (e.g., 'Compare X vs Y', 'Difference between...')."
        ),
        QueryType.AMBIGUOUS.value: (
            "Classify as AMBIGUOUS when the query is empty, punctuation-only, an isolated keyword "
            "fragment without question intent, contains unresolved pronouns ('it', 'that', 'this') "
            "without a clear subject, or lacks sufficient context to retrieve reliably."
        ),
    }

    # --- Canonical Semantic Exemplar Anchors ---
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
        """Initialize Query Understanding Agent."""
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
        """Extract domain-specific entities in a single O(L) regex pass."""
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
        """Infer the knowledge domain in O(|entities|) using frozenset lookups."""
        cloud_count = sum(1 for e in entities if e in self._CLOUD_ENTITY_SET)
        health_count = sum(1 for e in entities if e in self._HEALTHCARE_ENTITY_SET)

        if cloud_count > health_count:
            return "cloud_devops"
        if health_count > cloud_count:
            return "healthcare"
        if cloud_count > 0:
            return "general"
        return None

    def _check_ambiguity_heuristics(
        self,
        raw_query: str,
        cleaned_query: str,
        entities: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Evaluate structural ambiguity heuristics."""
        # 1. Empty or whitespace-only
        if not raw_query or not raw_query.strip():
            return {
                "reason": "Query is empty or contains only whitespace characters.",
                "confidence": 1.0,
            }

        # 2. Punctuation or special symbols only
        if not re.search(r"\w", raw_query):
            return {
                "reason": "Query consists entirely of punctuation or symbols without semantic content.",
                "confidence": 1.0,
            }

        tokens = cleaned_query.split()
        num_tokens = len(tokens)

        # 3. Single isolated token without actionable question intent
        if num_tokens == 1:
            return {
                "reason": f"Query contains only a single isolated token ('{tokens[0]}') without actionable question intent.",
                "confidence": 0.95,
            }

        # 4. Two-word fragment lacking a question/action keyword (case-insensitive)
        if num_tokens <= 2:
            has_question_word = any(
                w.lower().strip("?!.,;:") in self._QUESTION_WORDS for w in tokens
            )
            if not has_question_word:
                return {
                    "reason": f"Query is an underspecified fragment ('{cleaned_query}') lacking question phrasing or context.",
                    "confidence": 0.90,
                }

        # 5. Dangling pronoun without clear domain subject
        lower_q = cleaned_query.lower()
        has_pronoun = any(p.search(lower_q) for p in self._COMPILED_PRONOUNS)
        if has_pronoun and not entities and num_tokens <= 5:
            return {
                "reason": "Query uses dangling pronouns ('it', 'that', 'this') without specifying the referenced subject.",
                "confidence": 0.88,
            }

        return None

    def get_classification_prompt(self, query: str) -> str:
        """Render the structured classification prompt for auditing or future LLM usage."""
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
        """Analyze, classify, and route a natural language user query.
        
        Handles empty queries, invalid non-string inputs, oversized inputs,
        and unexpected internal classification failures safely.
        """
        # Step 0: Input validation (None / invalid types / length cap)
        if query is None:
            return self._build_fallback_result(
                raw_query="",
                reason="Query is empty or contains only whitespace characters.",
                confidence=1.0,
                domain_hint=domain_hint,
            )

        if not isinstance(query, str):
            return self._build_fallback_result(
                raw_query=str(query),
                reason=f"Invalid query input type '{type(query).__name__}'; expected a natural-language string.",
                confidence=1.0,
                domain_hint=domain_hint,
            )

        if len(query) > self.MAX_QUERY_LENGTH:
            return self._build_fallback_result(
                raw_query=query[:self.MAX_QUERY_LENGTH],
                reason=f"Query exceeds maximum allowed length of {self.MAX_QUERY_LENGTH} characters and requires refinement.",
                confidence=0.95,
                domain_hint=domain_hint,
            )

        try:
            return self._classify_valid_string(query, session_id=session_id, domain_hint=domain_hint)
        except Exception as exc:
            return self._build_fallback_result(
                raw_query=query,
                reason=f"Classification fallback triggered due to internal error: {str(exc)}",
                confidence=0.0,
                domain_hint=domain_hint,
            )

    def _classify_valid_string(
        self,
        raw_query: str,
        session_id: Optional[str] = None,
        domain_hint: Optional[str] = None,
    ) -> QueryUnderstandingResult:
        """Execute the neuro-symbolic classification pipeline on a validated query string."""
        cleaned = clean_text(raw_query) if raw_query.strip() else ""
        entities = self._extract_entities(cleaned) if cleaned else []
        detected_domain = domain_hint or (self._detect_domain(entities) if entities else None)

        # Step 1: Structural Ambiguity Pre-Check
        ambiguity_info = self._check_ambiguity_heuristics(raw_query, cleaned, entities)
        if ambiguity_info is not None:
            return QueryUnderstandingResult(
                original_query=raw_query,
                query_type=QueryType.AMBIGUOUS,
                confidence_score=ambiguity_info["confidence"],
                routing_target=RoutingTarget.CLARIFICATION_SYSTEM,
                reason=ambiguity_info["reason"],
                requires_clarification=True,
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

        # Step 2: Rule-based Pattern Matching Scores (pre-compiled regexes)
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

        # Step 3: Semantic Embedding Similarity (uses shared LRU query encoder)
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

        # Step 5: Neuro-Symbolic Fusion
        # Comparative has highest syntactic precedence when explicit contrast markers exist
        combined_scores: Dict[QueryType, float] = {}
        for qtype in QueryType:
            r = rule_scores[qtype]
            s = semantic_scores[qtype]
            # Rule matches provide strong categorical boost
            score = (r * 0.65) + (s * 0.35)
            combined_scores[qtype] = max(0.001, score)

        # Special priority: explicit comparative markers override factual "what is the difference"
        if matched_rules[QueryType.COMPARATIVE]:
            combined_scores[QueryType.COMPARATIVE] += 0.8

        # Normalize combined scores to a valid probability distribution [0.0, 1.0]
        total_score = sum(combined_scores.values())
        norm_scores = {q.value: round(v / total_score, 4) for q, v in combined_scores.items()}

        # Identify winning classification
        best_type = max(combined_scores, key=lambda k: combined_scores[k])
        best_confidence = norm_scores[best_type.value]

        # Ensure confidence is well-calibrated (scale between 0.70 and 0.99 for clear rule matches)
        if matched_rules[best_type]:
            calibrated_confidence = min(0.99, max(0.85, best_confidence))
        else:
            calibrated_confidence = min(0.95, max(0.65, best_confidence))

        # Generate human-readable classification reason
        reason = self._build_classification_reason(best_type, matched_rules, entities, cleaned)

        # Step 6: Determine Routing Target
        if best_type in [QueryType.FACTUAL, QueryType.PROCEDURAL, QueryType.COMPARATIVE]:
            routing_target = RoutingTarget.RETRIEVAL_AGENT
            requires_clarification = False
        else:
            routing_target = RoutingTarget.CLARIFICATION_SYSTEM
            requires_clarification = True

        return QueryUnderstandingResult(
            original_query=raw_query,
            query_type=best_type,
            confidence_score=round(calibrated_confidence, 4),
            routing_target=routing_target,
            reason=reason,
            requires_clarification=requires_clarification,
            detected_domain=detected_domain,
            key_entities=entities,
            normalized_query=cleaned,
            intent_scores=norm_scores,
        )

    def _build_classification_reason(
        self,
        best_type: QueryType,
        matched_rules: Dict[QueryType, List[str]],
        entities: List[str],
        query: str,
    ) -> str:
        """Construct an informative explanation for the classification outcome."""
        entity_str = f" referencing domain entities: {', '.join(entities)}" if entities else ""

        if best_type == QueryType.COMPARATIVE:
            return (
                f"Classified as Comparative: Query explicitly requests comparison, contrasting, or differentiation "
                f"between components or protocols{entity_str}."
            )
        elif best_type == QueryType.PROCEDURAL:
            return (
                f"Classified as Procedural: Query seeks step-by-step instructions, operational workflow, or configuration "
                f"methodology{entity_str}."
            )
        elif best_type == QueryType.FACTUAL:
            return (
                f"Classified as Factual: Query seeks objective factual specifications, definitions, metrics, or parameter "
                f"ranges{entity_str}."
            )
        else:
            return (
                f"Classified as Ambiguous: Query lacks sufficient technical detail, exhibits multi-intent ambiguity, "
                f"or contains underspecified references that require user clarification."
            )
