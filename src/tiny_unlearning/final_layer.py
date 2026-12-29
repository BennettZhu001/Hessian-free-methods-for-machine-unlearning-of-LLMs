"""Final-layer softmax tuning on top of a frozen language model.

The logits are ``base_logits + features @ W``. Only ``W`` is trained, so the
ridge-regularized cross-entropy is strictly convex and its Hessian equals its
Gauss-Newton matrix. The loss is a sum over tokens with a fixed ridge: deleting
rows then subtracts exactly their own curvature, which an average would not do.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class FinalLayerData:
    features: torch.Tensor  # (tokens, width)
    base_logits: torch.Tensor  # (tokens, vocabulary)
    targets: torch.Tensor  # (tokens,)
    record_ids: torch.Tensor  # (tokens,), which training record a token is from

    @property
    def dimension(self) -> int:
        return self.features.shape[1] * self.base_logits.shape[1]

    def select(self, mask: torch.Tensor) -> FinalLayerData:
        return FinalLayerData(
            self.features[mask],
            self.base_logits[mask],
            self.targets[mask],
            self.record_ids[mask],
        )

    def without(self, record: int) -> FinalLayerData:
        return self.select(self.record_ids != record)

    def only(self, record: int) -> FinalLayerData:
        return self.select(self.record_ids == record)


def load_final_layer(path: str | Path) -> FinalLayerData:
    """Load the file written by scripts/extract_final_layer_features.py."""
    return FinalLayerData(**torch.load(path, weights_only=True))


def make_synthetic_final_layer(
    *,
    records: int = 30,
    tokens_per_record: int = 8,
    width: int = 12,
    vocabulary: int = 6,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
) -> FinalLayerData:
    """Small ill-conditioned problem that needs no download."""
    generator = torch.Generator().manual_seed(seed)
    tokens = records * tokens_per_record
    features = torch.randn(tokens, width, generator=generator, dtype=dtype)
    features = features * torch.logspace(0, -1.5, width, dtype=dtype)
    truth = 2.0 * torch.randn(width, vocabulary, generator=generator, dtype=dtype)
    base = 0.3 * torch.randn(tokens, vocabulary, generator=generator, dtype=dtype)
    probabilities = torch.softmax(base + features @ truth, dim=1)
    targets = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
    record_ids = torch.arange(records).repeat_interleave(tokens_per_record)
    return FinalLayerData(features, base, targets, record_ids)


class FinalLayerProblem:
    """Summed cross-entropy plus ridge/2 ||W||^2, linearized at a chosen W."""

    def __init__(self, data: FinalLayerData, ridge: float) -> None:
        if ridge <= 0:
            raise ValueError("ridge must be positive")
        self.data = data
        self.ridge = ridge
        self.shape = (data.features.shape[1], data.base_logits.shape[1])
        self.products = 0.0
        self.probabilities = torch.softmax(data.base_logits, dim=1)

    @property
    def tokens(self) -> int:
        return self.data.targets.shape[0]

    def logits(self, weights: torch.Tensor) -> torch.Tensor:
        return self.data.base_logits + self.data.features @ weights.view(self.shape)

    def objective(self, weights: torch.Tensor) -> float:
        loss = torch.nn.functional.cross_entropy(
            self.logits(weights), self.data.targets, reduction="sum"
        )
        return float(loss + 0.5 * self.ridge * weights.square().sum())

    def linearize(self, weights: torch.Tensor) -> torch.Tensor:
        """Fix the curvature at ``weights`` and return the exact gradient there."""
        self.probabilities = torch.softmax(self.logits(weights), dim=1)
        residual = self.probabilities.clone()
        residual[torch.arange(self.tokens), self.data.targets] -= 1.0
        gradient = self.data.features.T @ residual
        return gradient.reshape(-1) + self.ridge * weights

    def data_matvec(
        self, vector: torch.Tensor, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Curvature product without the ridge, on all rows or a scaled sample."""
        features, probabilities, scale = self.data.features, self.probabilities, 1.0
        if rows is not None:
            features, probabilities = features[rows], probabilities[rows]
            scale = self.tokens / rows.shape[0]
        self.products += 1.0 / scale
        change = features @ vector.view(self.shape)
        centered = change - (probabilities * change).sum(dim=1, keepdim=True)
        return scale * (features.T @ (probabilities * centered)).reshape(-1)

    def matvec(
        self, vector: torch.Tensor, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.data_matvec(vector, rows) + self.ridge * vector

    def diagonal(self) -> torch.Tensor:
        """Exact Gauss-Newton diagonal, without the ridge."""
        variance = self.probabilities * (1.0 - self.probabilities)
        return (self.data.features.square().T @ variance).reshape(-1)

    def sampled_diagonal(
        self, rows: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        """Gauss-Newton-Bartlett estimate: squared gradients at sampled labels."""
        probabilities = self.probabilities[rows]
        labels = torch.multinomial(probabilities, 1, generator=generator)[:, 0]
        residual = probabilities.clone()
        residual[torch.arange(rows.shape[0]), labels] -= 1.0
        estimate = self.data.features[rows].square().T @ residual.square()
        return (self.tokens / rows.shape[0]) * estimate.reshape(-1)

    def curvature_factor(self) -> torch.Tensor:
        """Matrix U with U U' equal to the ridge-free curvature. Small problems only."""
        root = self.probabilities.sqrt()
        identity = torch.eye(self.shape[1], dtype=root.dtype, device=root.device)
        projector = identity - root[:, :, None] * root[:, None, :]
        factor = root[:, :, None] * projector
        blocks = torch.einsum("ti,tjk->ijtk", self.data.features, factor)
        return blocks.reshape(self.data.dimension, -1)

    def dense_hessian(self) -> torch.Tensor:
        """Explicit Hessian. Small problems only."""
        factor = self.curvature_factor()
        identity = torch.eye(factor.shape[0], dtype=factor.dtype, device=factor.device)
        return factor @ factor.T + self.ridge * identity
