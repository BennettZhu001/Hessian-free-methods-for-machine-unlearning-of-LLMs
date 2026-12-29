"""Preconditioned conjugate gradients and the preconditioners used for deletion.

All vectors are flat. A "product" is one application of the full-data operator,
the cost unit used throughout the final-layer experiments.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

LinearMap = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class PCGResult:
    solution: torch.Tensor
    iterations: int
    products: int
    residual_norm: float
    converged: bool
    # Decrease of the squared operator-norm error at each iteration.
    energy_decreases: list[float] = field(repr=False)
    # Search directions p and products Ap, both scaled so that p'Ap = 1.
    directions: list[torch.Tensor] = field(repr=False)
    direction_products: list[torch.Tensor] = field(repr=False)


def preconditioned_cg(
    matvec: LinearMap,
    rhs: torch.Tensor,
    *,
    preconditioner: LinearMap | None = None,
    initial: torch.Tensor | None = None,
    initial_product: torch.Tensor | None = None,
    tolerance: float,
    max_iter: int = 1000,
    keep_directions: bool = False,
) -> PCGResult:
    """Solve Ax=b for symmetric positive-definite A until ||b-Ax|| <= tolerance.

    ``initial_product`` is A @ initial. Passing it avoids recomputing a product
    that the caller has already paid for.
    """
    if rhs.ndim != 1:
        raise ValueError("rhs must be a flat vector")
    apply = (lambda vector: vector) if preconditioner is None else preconditioner
    products = 0
    if initial is None:
        solution = torch.zeros_like(rhs)
        residual = rhs.clone()
    else:
        solution = initial.clone()
        if initial_product is None:
            initial_product = matvec(initial)
            products += 1
        residual = rhs - initial_product

    energy: list[float] = []
    directions: list[torch.Tensor] = []
    direction_products: list[torch.Tensor] = []
    scaled = apply(residual)
    direction = scaled.clone()
    rho = torch.dot(residual, scaled)
    norm = float(torch.linalg.vector_norm(residual))
    iteration = 0
    while norm > tolerance and iteration < max_iter:
        product = matvec(direction)
        products += 1
        curvature = torch.dot(direction, product)
        if not torch.isfinite(curvature) or float(curvature) <= 0.0:
            break
        step = rho / curvature
        solution = solution + step * direction
        residual = residual - step * product
        energy.append(float(step * rho))
        if keep_directions:
            scale = curvature.sqrt()
            directions.append(direction / scale)
            direction_products.append(product / scale)
        iteration += 1
        norm = float(torch.linalg.vector_norm(residual))
        scaled = apply(residual)
        new_rho = torch.dot(residual, scaled)
        direction = scaled + new_rho / rho * direction
        rho = new_rho

    return PCGResult(
        solution,
        iteration,
        products,
        norm,
        norm <= tolerance,
        energy,
        directions,
        direction_products,
    )


def products_to_error(
    result: PCGResult, rhs: torch.Tensor, target: float, *, extra: float = 0.0
) -> float:
    """Products needed until the relative operator-norm error is at most ``target``.

    The squared error after iteration j is the sum of the later energy decreases,
    so no reference solution is needed. The run must have been solved well past
    ``target``. ``extra`` is work done before CG started.
    """
    scale = float(torch.dot(rhs, result.solution))
    remaining = sum(result.energy_decreases)
    before = result.products - result.iterations
    for iteration, decrease in enumerate([*result.energy_decreases, 0.0]):
        if math.sqrt(max(remaining, 0.0) / scale) <= target:
            return extra + before + iteration
        remaining -= decrease
    return math.inf


class DiagonalPreconditioner:
    """Inverse of (diagonal + ridge) ** power."""

    def __init__(self, diagonal: torch.Tensor, ridge: float, power: float) -> None:
        self.scale = (diagonal + ridge) ** power

    def __call__(self, vector: torch.Tensor) -> torch.Tensor:
        return vector / self.scale


class LowRankPreconditioner:
    """Inverse of U diag(values) U' + ridge I, rescaled on the complement of U.

    ``basis`` must have orthonormal columns. Directions outside the basis are
    treated as if their curvature were the smallest retained value.
    """

    def __init__(self, basis: torch.Tensor, values: torch.Tensor, ridge: float) -> None:
        self.basis = basis
        self.weights = (values.min() + ridge) / (values + ridge) - 1.0

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    def __call__(self, vector: torch.Tensor) -> torch.Tensor:
        return vector + self.basis @ (self.weights * (self.basis.T @ vector))


def nystrom_preconditioner(
    data_matvec: LinearMap,
    dimension: int,
    rank: int,
    ridge: float,
    *,
    generator: torch.Generator,
    dtype: torch.dtype = torch.float32,
) -> LowRankPreconditioner:
    """Randomized low-rank approximation of the ridge-free curvature.

    This costs ``rank`` products. See Frangella, Tropp and Udell (2023),
    "Randomized Nystrom Preconditioning".
    """
    test = torch.randn(dimension, rank, generator=generator, dtype=dtype)
    test = torch.linalg.qr(test)[0]
    sketch = torch.stack([data_matvec(column) for column in test.T], dim=1).double()
    test = test.double()
    shift = 1e-6 * torch.linalg.matrix_norm(sketch)
    sketch = sketch + shift * test
    core = test.T @ sketch
    core_values, core_vectors = torch.linalg.eigh((core + core.T) / 2)
    factor = sketch @ (core_vectors / core_values.clamp_min(shift).sqrt())
    basis, singular, _ = torch.linalg.svd(factor, full_matrices=False)
    values = (singular.square() - shift).clamp_min(0.0)
    return LowRankPreconditioner(basis.to(dtype), values.to(dtype), ridge)


def recycled_preconditioner(
    directions: list[torch.Tensor],
    direction_products: list[torch.Tensor],
    ridge: float,
    *,
    rank_tolerance: float = 1e-4,
) -> LowRankPreconditioner | None:
    """Reuse the curvature that earlier CG solves have already measured.

    CG computed Ap for every search direction p, so the restriction of A to
    their span is known and costs no new product. ``directions`` and
    ``direction_products`` are the fields of ``PCGResult``. Rounding makes the stored
    directions nearly dependent. The basis is therefore truncated first, and
    only Ritz values above the ridge are kept. Skipping either step made CG
    stall in the Qwen3 experiment.
    """
    if not directions:
        return None
    dtype = directions[0].dtype
    vectors = torch.stack(directions, dim=1).double()
    products = torch.stack(direction_products, dim=1).double()
    norms = torch.linalg.vector_norm(vectors, dim=0)
    vectors, products = vectors / norms, products / norms
    gram_values, gram_vectors = torch.linalg.eigh(vectors.T @ vectors)
    keep = gram_values > rank_tolerance * gram_values[-1]
    mix = gram_vectors[:, keep] / gram_values[keep].sqrt()
    basis = vectors @ mix
    core = basis.T @ (products @ mix) - ridge * torch.eye(
        basis.shape[1], dtype=torch.float64, device=basis.device
    )
    values, rotation = torch.linalg.eigh((core + core.T) / 2)
    keep = values > ridge
    if not bool(keep.any()):
        return None
    return LowRankPreconditioner(
        (basis @ rotation[:, keep]).to(dtype), values[keep].to(dtype), ridge
    )
