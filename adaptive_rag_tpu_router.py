"""Hardware-aware Adaptive RAG routing for Mission 09."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import re
from typing import Any

def get_compute_device() -> tuple[Any, str]:
    """Return (torch.device, backend name), probing torch_tpu -> CUDA -> CPU."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for device dispatch") from exc

    try:
        import torch_tpu  # noqa: F401
        device = torch.device("tpu")
        # A device constructor alone may succeed even when runtime support is absent.
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "is_available"):
            if not torch.tpu.is_available():
                raise RuntimeError("torch_tpu imported but TPU runtime is unavailable")
        return device, "tpu"
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    return torch.device("cpu"), "cpu"

@dataclass
class RouteDecision:
    route: str
    complexity_score: float
    reasons: list[str]
    sub_queries: list[str]
    device: str
    estimated_latency_ms: float
    estimated_retrieval_savings: float

class AdaptiveRAGRouter:
    """Transparent heuristic router; replace scoring with a trained classifier as needed."""
    def __init__(self, tau_param: float = 0.25, tau_agent: float = 0.62,
                 device: str | None = None):
        if not (0 <= tau_param < tau_agent <= 1):
            raise ValueError("Require 0 <= tau_param < tau_agent <= 1")
        self.tau_param, self.tau_agent = tau_param, tau_agent
        if device is None:
            _, device = get_compute_device()
        if device not in {"tpu", "cuda", "cpu"}:
            raise ValueError("device must be tpu, cuda, or cpu")
        self.device = device

    @staticmethod
    def decompose_multihop_query(query: str) -> list[str]:
        q = query.strip().rstrip("?.!")
        # Split explicit causal/comparative clauses while preserving order.
        parts = re.split(r"\s+(?:and then|then|whereas|while|and|but|versus|vs\.?|compare(?:d)?\s+with)\s+", q, flags=re.I)
        parts = [p.strip(" ,;:") for p in parts if p.strip(" ,;:")]
        if len(parts) < 2:
            # Fallback to entity/fact subquestions without inventing answers.
            entities = re.findall(r"\b(?:SN\s*1987A|Sanduleak\s*[-−]69°?\s*202|R136|Tarantula Nebula)\b", q, re.I)
            if len(entities) >= 2:
                return [f"What is the relevant state or evidence for {e}?" for e in dict.fromkeys(entities)] + [f"How do these findings relate to: {q}?"]
            return [q] if q else []
        return [p[0].upper() + p[1:] + ("?" if not p.endswith("?") else "") for p in parts]

    @staticmethod
    def _complexity(query: str) -> tuple[float, list[str]]:
        q = query.strip()
        words = re.findall(r"\b[\w'-]+\b", q.lower())
        reasons = []
        score = 0.08
        if len(words) > 18:
            score += min(0.18, (len(words)-18)*0.008); reasons.append("long query")
        if re.search(r"\b(compare|why|how does|relationship|impact|verify|reconcile|contradict|versus|vs\.?|across|both)\b", q, re.I):
            score += 0.26; reasons.append("comparative or reasoning cue")
        if len(re.findall(r"\b(?:and|then|because|while|whereas)\b", q, re.I)) >= 2:
            score += 0.18; reasons.append("multiple clauses")
        if len(re.findall(r"\b(?:SN\s*1987A|Sanduleak|R136|Tarantula|LMC)\b", q, re.I)) >= 2:
            score += 0.22; reasons.append("multiple domain entities")
        if re.search(r"\b(current|latest|today|recent|source|evidence|cite|unknown|uncertain)\b", q, re.I):
            score += 0.12; reasons.append("freshness or evidence requirement")
        if re.search(r"\b(what is|who is|when did|where is|how far|define|identify)\b", q, re.I) or re.search(r"\b(?:SN\s*1987A|Sanduleak|R136|Tarantula Nebula)\b", q, re.I):
            score += 0.22; reasons.append("factual lookup cue")
        return min(score, 1.0), reasons or ["short self-contained query"]

    def route_query(self, query: str) -> dict:
        if not query or not query.strip():
            raise ValueError("query must not be empty")
        score, reasons = self._complexity(query)
        if score < self.tau_param:
            route = "NO_RETRIEVAL"
            subs = []
        elif score < self.tau_agent:
            route = "SINGLE_HOP_RAG"
            subs = [query.strip()]
        else:
            route = "MULTI_HOP_AGENTIC"
            subs = self.decompose_multihop_query(query)
        # Estimates are planning heuristics, not measured benchmark results.
        estimates = {
            "tpu": {"NO_RETRIEVAL": 8.0, "SINGLE_HOP_RAG": 22.0, "MULTI_HOP_AGENTIC": 22.0 * max(2, len(subs))},
            "cuda": {"NO_RETRIEVAL": 12.0, "SINGLE_HOP_RAG": 35.0, "MULTI_HOP_AGENTIC": 35.0 * max(2, len(subs))},
            "cpu": {"NO_RETRIEVAL": 25.0, "SINGLE_HOP_RAG": 90.0, "MULTI_HOP_AGENTIC": 90.0 * max(2, len(subs))}
        }
        baseline = max(1, len(re.findall(r"\w+", query)))
        savings = 1.0 if route == "NO_RETRIEVAL" else 0.0
        result = RouteDecision(route, round(score, 3), reasons, subs, self.device,
                               estimates[self.device][route], savings)
        return asdict(result)
