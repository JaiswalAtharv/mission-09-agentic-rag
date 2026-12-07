
"""Portable dense/ColBERT MaxSim indexer and temporal contradiction resolver."""
from __future__ import annotations

from dataclasses import dataclass
import math


def get_compute_device():
    """Select a usable TPU, CUDA, or CPU device.

    Importing torch_tpu alone does not guarantee TPU availability.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required") from exc

    # Prefer TPU only when the backend is registered and usable.
    try:
        import torch_tpu  # noqa: F401

        if torch._C._get_privateuse1_backend_name() == "tpu":
            device = torch.device("tpu")
            test = torch.ones(1, device=device)
            del test
            return device, "tpu"
    except Exception:
        pass

    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"

    return torch.device("cpu"), "cpu"


class TorchTPUHBMIndexer:
    """Dense token-vector index with ColBERT-style MaxSim scoring.

    Args:
        device: Explicit device such as "cpu", "cuda", or "tpu".
        dtype: Optional embedding dtype.

    Mask convention:
        padding_mask=True means that position is padding and is ignored.
        padding_mask=False means that position contains a valid document token.
        When no mask is supplied, all tokens are considered valid.
    """

    def __init__(self, device=None, dtype=None):
        import torch

        if device is None:
            selected_device, name = get_compute_device()
            self.device = selected_device
            self.device_name = name
        else:
            self.device = torch.device(device)
            self.device_name = str(self.device)

        self.dtype = dtype or (
            torch.bfloat16
            if self.device_name == "tpu"
            else torch.float32
        )
        self.documents = None
        self.mask = None

    def index(self, document_token_embeddings, padding_mask=None):
        """Index normalized document embeddings.

        document_token_embeddings must have shape
        [num_docs, doc_tokens, embedding_dim].
        """
        import torch

        docs = torch.as_tensor(
            document_token_embeddings,
            device=self.device,
            dtype=self.dtype,
        )

        if docs.ndim != 3:
            raise ValueError(
                "documents must have shape [num_docs, doc_tokens, dim]"
            )

        if docs.shape[0] == 0 or docs.shape[1] == 0 or docs.shape[2] == 0:
            raise ValueError("documents dimensions must be non-empty")

        # Normalize in float32 for numerical stability.
        norms = torch.linalg.vector_norm(
            docs.float(), dim=-1, keepdim=True
        ).clamp_min(1e-12)

        self.documents = (docs.float() / norms).to(self.dtype)

        if padding_mask is None:
            # True means a valid token internally.
            self.mask = torch.ones(
                docs.shape[:2],
                dtype=torch.bool,
                device=self.device,
            )
        else:
            padding = torch.as_tensor(
                padding_mask,
                device=self.device,
                dtype=torch.bool,
            )

            if padding.shape != docs.shape[:2]:
                raise ValueError(
                    "padding_mask must have shape [num_docs, doc_tokens]"
                )

            # Public API: True means padding. Internal mask: True means valid.
            self.mask = ~padding

        return self

    def compute_maxsim(self, query_token_embeddings):
        """Return one ColBERT-style MaxSim score per indexed document."""
        import torch

        if self.documents is None:
            raise RuntimeError("Call index() before compute_maxsim()")

        q = torch.as_tensor(
            query_token_embeddings,
            device=self.device,
            dtype=self.dtype,
        )

        if q.ndim != 2 or q.shape[-1] != self.documents.shape[-1]:
            raise ValueError(
                "query must have shape [query_tokens, embedding_dim]"
            )

        if q.shape[0] == 0:
            raise ValueError("query must contain at least one token")

        q_float = q.float()
        q_norms = torch.linalg.vector_norm(
            q_float, dim=-1, keepdim=True
        ).clamp_min(1e-12)
        q_normalized = q_float / q_norms

        docs_float = self.documents.float()

        # q_normalized: [query_tokens, dim]
        # docs_float:    [num_docs, doc_tokens, dim]
        # sim:           [num_docs, query_tokens, doc_tokens]
        sim = torch.einsum(
            "id,mjd->mij",
            q_normalized,
            docs_float,
        )

        # Ignore padded document tokens.
        sim = sim.masked_fill(
            ~self.mask[:, None, :],
            float("-inf"),
        )

        # An all-padding document receives a score of zero.
        max_per_query = sim.amax(dim=-1)
        max_per_query = torch.where(
            torch.isfinite(max_per_query),
            max_per_query,
            torch.zeros_like(max_per_query),
        )

        return max_per_query.sum(dim=-1)


@dataclass
class Claim:
    entity: str
    attribute: str
    value: str
    year: int
    source: str
    authority: float = 0.8
    corroborations: int = 0


class EpistemicContradictionResolver:
    """Rank claims and detect structured contradictions.

    Two claims conflict only when they refer to the same entity and
    attribute but state different values. This is structured conflict
    detection, not natural-language semantic entailment.
    """

    def __init__(
        self,
        current_year: int = 2026,
        alpha: float = 0.55,
        beta: float = 0.30,
        gamma: float = 0.15,
        decay: float = 0.002,
    ):
        self.current_year = current_year
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.decay = decay

    def authority_score(self, claim: Claim) -> float:
        authority = max(0.0, min(1.0, claim.authority))

        recency = math.exp(
            -self.decay * max(0, self.current_year - claim.year)
        )

        corroboration = min(
            1.0,
            max(0, claim.corroborations) / 3.0,
        )

        return (
            self.alpha * authority
            + self.beta * recency
            + self.gamma * corroboration
        )

    def resolve(self, claims: list[Claim]) -> dict:
        """Rank claims and flag differing values for matching entity/attribute."""
        if not claims:
            raise ValueError("claims cannot be empty")

        ranked = sorted(
            claims,
            key=self.authority_score,
            reverse=True,
        )
        winner = ranked[0]

        # Compare every pair. This catches conflicts even when neither
        # conflicting claim is the highest-ranked claim.
        conflict = any(
            left.entity == right.entity
            and left.attribute == right.attribute
            and left.value != right.value
            for i, left in enumerate(ranked)
            for right in ranked[i + 1:]
        )

        return {
            "selected": winner,
            "selected_score": self.authority_score(winner),
            "conflict_detected": conflict,
            "historical_context": ranked[1:],
            "scores": [
                {
                    "claim": claim,
                    "score": self.authority_score(claim),
                }
                for claim in ranked
            ],
        }
