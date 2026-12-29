"""Three Newton-PCG algorithms for a sequence of deletion requests.

Algorithm 1: the inverse Hessian at the original solution preconditions CG and is
             downdated exactly (Woodbury) after each deletion. ``LowRankInverse``
             replaces the inverse when it does not fit in memory.
Algorithm 2: CG on the full-data Gauss-Newton system, preconditioned by a power of
             the exact or sampled Gauss-Newton diagonal.
Algorithm 3: a mini-batch solve predicts the step, a full-data solve corrects it,
             and curvature measured by earlier solves preconditions both.

Every algorithm uses the exact retained-data gradient and stops at the same gate,
so the choice of algorithm changes the cost and not the target.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from .final_layer import FinalLayerData, FinalLayerProblem
from .pcg import (
    DiagonalPreconditioner,
    LinearMap,
    LowRankPreconditioner,
    PCGResult,
    nystrom_preconditioner,
    preconditioned_cg,
    recycled_preconditioner,
)


class PlainCG:
    """Zero-start CG without a preconditioner: the baseline."""

    name = "plain CG"

    def start(self, problem: FinalLayerProblem) -> None:
        """Set up at the original solution, where ``problem`` is linearized."""

    def delete(self, removed: FinalLayerProblem) -> None:
        """Observe a request. ``removed`` is linearized at the original solution."""

    def solve(
        self,
        problem: FinalLayerProblem,
        gradient: torch.Tensor,
        tolerance: float,
        max_iter: int = 1000,
    ) -> PCGResult:
        return preconditioned_cg(
            problem.matvec, gradient, tolerance=tolerance, max_iter=max_iter
        )


class WoodburyInverse(PlainCG):
    """Algorithm 1 with the explicit inverse. Needs dimension ** 2 memory."""

    name = "Algorithm 1, exact inverse"

    def __init__(self, *, warm_start: bool = True) -> None:
        self.warm_start = warm_start
        self.inverse = torch.empty(0)

    def start(self, problem: FinalLayerProblem) -> None:
        self.inverse = torch.linalg.inv(problem.dense_hessian())

    def delete(self, removed: FinalLayerProblem) -> None:
        factor = removed.curvature_factor()
        product = self.inverse @ factor
        identity = torch.eye(factor.shape[1], dtype=factor.dtype, device=factor.device)
        core = identity - factor.T @ product
        self.inverse = self.inverse + product @ torch.linalg.solve(core, product.T)

    def solve(
        self,
        problem: FinalLayerProblem,
        gradient: torch.Tensor,
        tolerance: float,
        max_iter: int = 1000,
    ) -> PCGResult:
        def apply(vector: torch.Tensor) -> torch.Tensor:
            return self.inverse @ vector

        return preconditioned_cg(
            problem.matvec,
            gradient,
            preconditioner=apply,
            initial=apply(gradient) if self.warm_start else None,
            tolerance=tolerance,
            max_iter=max_iter,
        )


class LowRankInverse(PlainCG):
    """Algorithm 1 with a low-rank inverse, built once with ``rank`` products."""

    def __init__(self, rank: int, *, seed: int = 0) -> None:
        self.name = f"Algorithm 1, rank {rank}"
        self.rank = rank
        self.seed = seed
        self.preconditioner: LowRankPreconditioner | None = None

    def start(self, problem: FinalLayerProblem) -> None:
        self.preconditioner = nystrom_preconditioner(
            problem.data_matvec,
            problem.data.dimension,
            self.rank,
            problem.ridge,
            generator=torch.Generator().manual_seed(self.seed),
            dtype=problem.data.features.dtype,
        )

    def solve(
        self,
        problem: FinalLayerProblem,
        gradient: torch.Tensor,
        tolerance: float,
        max_iter: int = 1000,
    ) -> PCGResult:
        return preconditioned_cg(
            problem.matvec,
            gradient,
            preconditioner=self.preconditioner,
            tolerance=tolerance,
            max_iter=max_iter,
        )


class DiagonalGaussNewton(PlainCG):
    """Algorithm 2.

    ``sample_fraction=None`` uses the exact diagonal. The warm start is safeguarded:
    the previous step is rescaled to minimize the error, so it cannot be worse than
    starting from zero, and it costs one product.
    """

    def __init__(
        self,
        *,
        power: float = 0.75,
        sample_fraction: float | None = None,
        warm_start: bool = True,
        seed: int = 0,
    ) -> None:
        self.power = power
        self.sample_fraction = sample_fraction
        self.warm_start = warm_start
        self.generator = torch.Generator().manual_seed(seed)
        self.previous: torch.Tensor | None = None
        kind = "exact" if sample_fraction is None else "sampled"
        start = "" if warm_start else ", zero start"
        self.name = f"Algorithm 2, {kind} diagonal, power {power}{start}"

    def solve(
        self,
        problem: FinalLayerProblem,
        gradient: torch.Tensor,
        tolerance: float,
        max_iter: int = 1000,
    ) -> PCGResult:
        if self.sample_fraction is None:
            diagonal = problem.diagonal()
        else:
            rows = _sample_rows(problem, self.sample_fraction, self.generator)
            diagonal = problem.sampled_diagonal(rows, self.generator)
        initial = initial_product = None
        if self.warm_start and self.previous is not None:
            initial, initial_product = safeguarded_start(
                problem.matvec, gradient, self.previous
            )
        result = preconditioned_cg(
            problem.matvec,
            gradient,
            preconditioner=DiagonalPreconditioner(diagonal, problem.ridge, self.power),
            initial=initial,
            initial_product=initial_product,
            tolerance=tolerance,
            max_iter=max_iter,
        )
        self.previous = result.solution
        return result


class PredictorCorrector(PlainCG):
    """Algorithm 3.

    The predictor solves the system with curvature from ``predictor_fraction`` of
    the tokens; ``None`` skips it. With ``recycle``, the search directions of
    earlier solves are pooled, up to ``max_directions``, and their curvature
    becomes the preconditioner of the next solve.
    """

    def __init__(
        self,
        *,
        predictor_fraction: float | None = 0.1,
        predictor_max_iter: int = 60,
        predictor_tolerance: float = 0.05,
        recycle: bool = True,
        max_directions: int = 300,
        seed: int = 0,
    ) -> None:
        self.predictor_fraction = predictor_fraction
        self.predictor_max_iter = predictor_max_iter
        self.predictor_tolerance = predictor_tolerance
        self.recycle = recycle
        self.max_directions = max_directions
        self.generator = torch.Generator().manual_seed(seed)
        self.directions: list[torch.Tensor] = []
        self.direction_products: list[torch.Tensor] = []
        self.preconditioner: LowRankPreconditioner | None = None
        parts = []
        if predictor_fraction is not None:
            parts.append(f"predictor on {predictor_fraction:.0%} of tokens")
        if recycle:
            parts.append("recycled curvature")
        self.name = "Algorithm 3, " + (" + ".join(parts) or "corrector only")

    def solve(
        self,
        problem: FinalLayerProblem,
        gradient: torch.Tensor,
        tolerance: float,
        max_iter: int = 1000,
    ) -> PCGResult:
        initial = None
        if self.predictor_fraction is not None:
            rows = _sample_rows(problem, self.predictor_fraction, self.generator)
            initial = preconditioned_cg(
                lambda vector: problem.matvec(vector, rows),
                gradient,
                preconditioner=self.preconditioner,
                tolerance=self.predictor_tolerance
                * float(torch.linalg.vector_norm(gradient)),
                max_iter=self.predictor_max_iter,
            ).solution
        result = preconditioned_cg(
            problem.matvec,
            gradient,
            preconditioner=self.preconditioner,
            initial=initial,
            tolerance=tolerance,
            max_iter=max_iter,
            keep_directions=self.recycle,
        )
        self.observe(result, problem.ridge)
        return result

    def observe(self, result: PCGResult, ridge: float) -> None:
        """Add the directions of a finished solve to the recycled curvature."""
        room = self.max_directions - len(self.directions)
        if not self.recycle or room <= 0 or not result.directions:
            return
        self.directions += result.directions[:room]
        self.direction_products += result.direction_products[:room]
        self.preconditioner = recycled_preconditioner(
            self.directions, self.direction_products, ridge
        )


def safeguarded_start(
    matvec: LinearMap, gradient: torch.Tensor, previous: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best multiple of ``previous`` for the new system, and its product."""
    product = matvec(previous)
    scale = torch.dot(gradient, previous) / torch.dot(previous, product)
    return scale * previous, scale * product


def _sample_rows(
    problem: FinalLayerProblem, fraction: float, generator: torch.Generator
) -> torch.Tensor:
    size = max(1, int(fraction * problem.tokens))
    return torch.randperm(problem.tokens, generator=generator)[:size]


@dataclass(frozen=True)
class FitResult:
    weights: torch.Tensor
    newton_steps: int
    products: float
    scaled_gradient_norm: float
    converged: bool


def newton_fit(
    problem: FinalLayerProblem,
    weights: torch.Tensor,
    solver: PlainCG,
    *,
    gate: float,
    max_newton_steps: int = 30,
) -> FitResult:
    """Newton-PCG until ||gradient|| / sqrt(ridge) <= gate.

    That quantity bounds the Newton decrement because the Hessian is at least
    ridge * I. CG stops at gate / 8, or at 5% of the gradient while still far away.
    """
    root = math.sqrt(problem.ridge)
    before = problem.products
    gradient = problem.linearize(weights)
    norm = float(torch.linalg.vector_norm(gradient)) / root
    steps = 0
    while norm > gate and steps < max_newton_steps:
        tolerance = max(gate / 8, 0.05 * norm if norm > 10 * gate else 0.0) * root
        step = solver.solve(problem, gradient, tolerance).solution
        size, current = 1.0, problem.objective(weights)
        slack = 1e-5 * abs(current)
        while problem.objective(weights - size * step) > current + slack:
            size /= 2
            if size < 1e-3:
                break
        weights = weights - size * step
        gradient = problem.linearize(weights)
        norm = float(torch.linalg.vector_norm(gradient)) / root
        steps += 1
    return FitResult(
        weights, steps, problem.products - before, norm, bool(norm <= gate)
    )


@dataclass(frozen=True)
class DeletionRecord:
    record: int
    newton_steps: int
    products: float
    scaled_gradient_norm: float
    converged: bool
    seconds: float


@dataclass(frozen=True)
class SequenceResult:
    weights: torch.Tensor
    setup_products: float
    deletions: list[DeletionRecord]


def unlearn_sequence(
    data: FinalLayerData,
    weights: torch.Tensor,
    requests: list[int],
    solver: PlainCG,
    *,
    ridge: float,
    gate: float,
) -> SequenceResult:
    """Process deletion requests one at a time, starting from the full-data fit."""
    original = weights
    problem = FinalLayerProblem(data, ridge)
    problem.linearize(original)
    solver.start(problem)
    setup = problem.products
    records = []
    for record in requests:
        began = time.perf_counter()
        removed = FinalLayerProblem(data.only(record), ridge)
        if removed.tokens == 0:
            raise ValueError(f"record {record} is not in the retained data")
        removed.linearize(original)
        solver.delete(removed)
        data = data.without(record)
        fit = newton_fit(FinalLayerProblem(data, ridge), weights, solver, gate=gate)
        weights = fit.weights
        records.append(
            DeletionRecord(
                record,
                fit.newton_steps,
                fit.products,
                fit.scaled_gradient_norm,
                fit.converged,
                time.perf_counter() - began,
            )
        )
    return SequenceResult(weights, setup, records)
