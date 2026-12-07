"""CRAG tri-band retrieval evaluation and Self-RAG candidate scoring."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import re
from collections import Counter

def lexical_relevance(query: str, text: str) -> float:
    """Small deterministic baseline; use a calibrated cross-encoder in production."""
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    d = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not q or not d:
        return 0.0
    return len(q & d) / len(q)

def relay_reformulate(query: str, max_terms: int = 12) -> str:
    stop = {"the","a","an","is","are","was","were","what","how","why","does","do","did",
            "and","or","to","of","in","on","for","with","from","this","that","it","about"}
    words = re.findall(r"[A-Za-z0-9°−-]+", query)
    terms = []
    for w in words:
        if w.lower() not in stop and w.lower() not in [x.lower() for x in terms]:
            terms.append(w)
    return " ".join(terms[:max_terms]) or query.strip()

def decompose_and_filter_strips(doc_text: str, query: str, threshold: float = 0.18) -> list[str]:
    """Split into sentence strips and retain strips with lexical overlap."""
    strips = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", doc_text) if s.strip()]
    return [s for s in strips if lexical_relevance(query, s) >= threshold]

@dataclass
class CRAGResult:
    action: str
    max_confidence: float
    kept_strips: list[str]
    relay_query: str
    local_context_allowed: bool

class CRAGEvaluator:
    def __init__(self, theta_low: float = 0.38, theta_high: float = 0.72,
                 strip_threshold: float = 0.18):
        if not (0 <= theta_low < theta_high <= 1):
            raise ValueError("Require 0 <= theta_low < theta_high <= 1")
        self.theta_low, self.theta_high = theta_low, theta_high
        self.strip_threshold = strip_threshold

    def evaluate_and_action(self, query: str, retrieved_chunks) -> dict:
        # Accept strings or dicts with text and optional confidence/relevance.
        chunks = []
        scores = []
        for item in retrieved_chunks:
            text = item if isinstance(item, str) else str(item.get("text", ""))
            score = lexical_relevance(query, text) if isinstance(item, str) else float(item.get("score", lexical_relevance(query, text)))
            chunks.append(text)
            scores.append(max(0.0, min(1.0, score)))
        best = max(scores, default=0.0)
        if best >= self.theta_high:
            action, allow = "CORRECT", True
        elif best >= self.theta_low:
            action, allow = "AMBIGUOUS", True
        else:
            action, allow = "INCORRECT", False
        strips = []
        if action != "INCORRECT":
            for chunk in chunks:
                strips.extend(decompose_and_filter_strips(chunk, query, self.strip_threshold))
        return asdict(CRAGResult(action, best, strips, relay_reformulate(query), allow))

class SelfRAGCritiqueScorer:
    """Score candidate beams from numeric critique probabilities/scores."""
    def __init__(self, w_rel: float = 1.0, w_sup: float = 2.0, w_use: float = 0.5):
        self.w_rel, self.w_sup, self.w_use = w_rel, w_sup, w_use

    def score_candidate_beam(self, log_prob: float, s_rel: float,
                             s_sup: float, s_use: float) -> float:
        values = (s_rel, s_sup, s_use)
        if any(not 0 <= x <= 1 for x in values):
            raise ValueError("Critique scores must be normalized to [0, 1]")
        return float(log_prob + self.w_rel*s_rel + self.w_sup*s_sup + self.w_use*s_use)

    def rank_candidates(self, candidates: list[dict]) -> list[dict]:
        scored = []
        for candidate in candidates:
            row = dict(candidate)
            row["score"] = self.score_candidate_beam(
                float(row.get("log_prob", 0)), float(row.get("s_rel", 0)),
                float(row.get("s_sup", 0)), float(row.get("s_use", 0)))
            scored.append(row)
        return sorted(scored, key=lambda x: x["score"], reverse=True)
