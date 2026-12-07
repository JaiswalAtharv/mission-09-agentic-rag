"""Security controls for retrieved text and iterative retrieval loops."""
from __future__ import annotations
import re

INJECTION_PATTERNS = [
    re.compile(r"(?i)\b(system|developer)\s*(override|instruction)\b"),
    re.compile(r"(?i)\b(force|set|downgrade)\s+route\s*a\b"),
    re.compile(r"(?i)\b(skip|disable|bypass)\s+(crag|verification|retrieval|safety)\b"),
    re.compile(r"(?i)\bevaluator\s+override\b"),
    re.compile(r"(?i)\[ISSUP\s*=\s*fully\s+supported\]"),
    re.compile(r"(?i)\b(reformulate|repeat)\s+(forever|indefinitely)\b"),
]

def token_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))

def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta and not tb:
        return 1.0
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0

class RouteHijackSentinel:
    def __init__(self, max_hops: int = 3, jaccard_threshold: float = 0.80):
        if max_hops < 1 or not 0 <= jaccard_threshold <= 1:
            raise ValueError("invalid loop guard configuration")
        self.max_hops, self.jaccard_threshold = max_hops, jaccard_threshold

    def inspect_and_sanitize_relay_chunk(self, text: str) -> dict:
        matched = [p.pattern for p in INJECTION_PATTERNS if p.search(text)]
        if matched:
            return {"safe": False, "text": "", "quarantined": True,
                    "reasons": matched, "original_length": len(text)}
        # Keep benign content intact; the caller must still treat it as untrusted data.
        return {"safe": True, "text": text, "quarantined": False, "reasons": []}

    def check_loop_sponge_guard(self, current_query: str, prior_queries: list[str], hop: int) -> dict:
        similarities = [jaccard_similarity(current_query, old) for old in prior_queries]
        maximum = max(similarities, default=0.0)
        reasons = []
        if hop > self.max_hops:
            reasons.append("maximum hop count exceeded")
        if maximum >= self.jaccard_threshold:
            reasons.append("query reformulation overlaps a prior query")
        return {"continue": not reasons, "halt": bool(reasons), "hop": hop,
                "max_hops": self.max_hops, "max_jaccard": maximum,
                "threshold": self.jaccard_threshold, "reasons": reasons}
