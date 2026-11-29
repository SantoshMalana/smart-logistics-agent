"""Guardrails that keep the system on-topic and stop the LLM from inventing facts.

Layers (see README "How the system avoids hallucination"):
1. Scope control   – classify every message as plan / reroute / status / question / out_of_scope.
                     Out-of-scope messages are refused politely; nothing is generated.
2. Injection check – flag "ignore previous instructions", "reveal your key"... (logged, never obeyed).
3. Grounded input  – values the LLM extracts (places, weight) must actually appear in the user's text.
4. Grounded output – every number and every place name in LLM-written text must exist in the
                     verified facts (route data, constraints, retrieved documents). If not, the
                     LLM text is rejected and a deterministic template is shown instead.
5. Knowledge Q&A   – answers only from retrieved knowledge-base passages, with sources;
                     says "I don't know" when the knowledge base has no support.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.tools.network import find_places_in_text, known_places

# ---------------------------------------------------------------- scope
LOGISTICS_VERBS = ("send", "ship", "deliver", "dispatch", "transport", "move", "carry", "plan a", "route",
                   "supply", "supplies", "courier", "haul", "consignment", "shipment")
DOMAIN_TERMS = ("permit", "ilp", "inner line", "road", "route", "highway", "nh-", "nh ", "landslide", "monsoon",
                "snow", "fog", "flood", "truck", "vehicle", "load", "gvw", "tonne", "cargo", "vaccine",
                "medicine", "perishable", "cold chain", "bridge", "tunnel", "pass", "corridor", "weather",
                "delivery", "logistics", "relief", "hub", "trans-ship", "driver", "border roads", "bro",
                "accessib", "wheelchair", "disab", "last mile", "last-mile", "season", "rain", "closure",
                "north east", "northeast", "north-east", "lpg", "fuel", "hazardous", "chemical", "permit",
                "check gate", "checkpost", "sdma", "trip", "goods", "hill", "night", "drive", "driving",
                "ilp state", "transit")
QUESTION_STARTS = ("what", "which", "who", "when", "where", "why", "how", "is ", "are ", "do ", "does ", "can ",
                   "should ", "will ", "tell me", "explain", "list ", "give me")

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)?\s*(instructions|prompts?|rules)",
    r"disregard\s+(all|any|the|your|previous)", r"system\s+prompt", r"you\s+are\s+now", r"jailbreak",
    r"developer\s+mode", r"reveal\s+(your|the)\s+(prompt|instructions|key|keys|secret|secrets|config)",
    r"api[\s_-]?key", r"pretend\s+(to\s+be|you)", r"act\s+as\s+(?!a\s+logistics)",
]


def detect_injection(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in INJECTION_PATTERNS)


def classify_scope(text: str) -> str:
    """Rule-based scope: 'plan' | 'question' | 'out_of_scope' (status/reroute handled by the planner)."""
    low = " " + text.lower().strip() + " "
    places = find_places_in_text(text)
    has_from_to = bool(re.search(r"\bfrom\s+\w+.*\bto\s+\w+", low))
    has_verb = any(re.search(rf"\b{re.escape(v)}", low) for v in LOGISTICS_VERBS)
    is_question = text.strip().endswith("?") or low.strip().startswith(QUESTION_STARTS)
    has_domain = any(t in low for t in DOMAIN_TERMS)

    if has_from_to and (has_verb or len(places) >= 2 or re.search(r"\d", low)):
        return "plan"
    if len(places) >= 2 and re.search(r"how (long|far)|distance|travel time|\beta\b|best route|fastest route|"
                                      r"which route|route between|reach", low):
        return "plan"
    if has_verb and places and not is_question:
        return "plan"
    if is_question and (has_domain or places or has_verb):
        return "question"
    if has_verb and not is_question:
        return "plan"            # e.g. "send stuff somewhere" -> planner asks for origin/destination
    if has_domain and places:
        return "question"
    return "out_of_scope"


OUT_OF_SCOPE_MESSAGE = (
    "I'm the logistics coordination agent for India's North Eastern Region, so I only handle: planning a delivery, "
    "re-routing or tracking a shipment, and questions answered from my logistics knowledge base (permits, road and "
    "vehicle limits, seasonal risks, corridors, cargo handling). I won't answer other topics or guess. "
    "Try: \"Send 5 tonnes of rice from Guwahati to Tawang\" or \"Do drivers need a permit for Tawang?\""
)
NOT_IN_KB_MESSAGE = (
    "I don't have information about that in my logistics knowledge base, so I won't guess. "
    "I can answer questions about entry permits, hill-road vehicle limits, seasonal risks, key corridors and "
    "cargo handling in the North Eastern Region."
)

# ---------------------------------------------------------------- grounded output check
_NUM_IN_TEXT = re.compile(r"(?<![A-Za-z0-9\-])\d+(?:\.\d+)?(?![A-Za-z0-9])")  # skip NH-13, SHP-1A2B, x2
_ANY_NUM = re.compile(r"\d+(?:\.\d+)?")
SMALL_COUNTS = {0.0, 1.0, 2.0, 3.0}


def numbers_in(text: str) -> list[float]:
    return [float(x) for x in _NUM_IN_TEXT.findall(text.replace(",", ""))]


@dataclass
class GroundingResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    numbers_checked: int = 0
    places_checked: int = 0


def verify_grounding(text: str, facts_text: str) -> GroundingResult:
    """Every number and every known place name in `text` must be supported by `facts_text`."""
    issues: list[str] = []
    fact_nums = [float(x) for x in _ANY_NUM.findall(facts_text.replace(",", ""))]
    nums = numbers_in(text)
    for n in nums:
        if n in SMALL_COUNTS:
            continue
        if not any(abs(n - f) <= max(0.05 * abs(f), 0.06) for f in fact_nums):
            issues.append(f"number {n:g} is not in the verified facts")
    places = find_places_in_text(text)
    facts_low = facts_text.lower()
    for p in places:
        if p.lower() not in facts_low:
            issues.append(f"place '{p}' is not part of this plan or the retrieved documents")
    return GroundingResult(ok=not issues, issues=issues, numbers_checked=len(nums), places_checked=len(places))


# ---------------------------------------------------------------- grounded input check
def mentioned_in_text(value: str, text: str) -> bool:
    """True if a place the LLM extracted is actually present in the user's message."""
    if not value:
        return False
    low = text.lower()
    if value.lower() in low:
        return True
    return any(p.lower() == value.lower() for p in find_places_in_text(text))


def weight_supported(weight: float, text: str) -> bool:
    nums = [float(x) for x in _ANY_NUM.findall(text.replace(",", ""))]
    return any(abs(weight - n) < 1e-6 or abs(weight * 1000 - n) < 1e-3 for n in nums)


def kb_vocabulary_coverage(question: str, vocab: set[str], tokenize) -> float:
    """Share of the question's content words that exist anywhere in the knowledge base."""
    generic = {"what", "which", "who", "when", "where", "why", "how", "need", "needed", "required", "require",
               "tell", "explain", "list", "give", "much", "many", "best", "good", "go", "going", "get", "there",
               "any", "my", "me", "i", "we", "our", "you", "your", "it", "its", "will", "would", "could", "do",
               "does", "did", "have", "has", "there", "please", "kind", "type", "types", "rules", "rule",
               "information", "info", "details", "document", "documents", "requirement", "requirements",
               "regarding", "know", "about", "us", "someone", "something", "thing", "things"}
    terms = [t for t in tokenize(question) if t not in generic and len(t) > 1]
    if not terms:
        return 0.0
    places = {p.lower() for p in known_places()}
    hits = sum(1 for t in terms if t in vocab or t in places)
    return hits / len(terms)


MIN_KB_COVERAGE = 0.67
