import math

import pytest
import torch

from tiny_unlearning.deletion_solvers import (
    DiagonalGaussNewton,
    LowRankInverse,
    PlainCG,
    PredictorCorrector,
    WoodburyInverse,
    newton_fit,
    safeguarded_start,
    unlearn_sequence,
)
from tiny_unlearning.final_layer import FinalLayerProblem, make_synthetic_final_layer
from tiny_unlearning.pcg import (
    preconditioned_cg,
    products_to_error,
    recycled_preconditioner,
)

RIDGE = 0.1
GATE = 1e-8


@pytest.fixture(scope="module")
def fitted():
    data = make_synthetic_final_layer()
    problem = FinalLayerProblem(data, RIDGE)
    start = torch.zeros(data.dimension, dtype=torch.float64)
    fit = newton_fit(problem, start, PlainCG(), gate=GATE)
    assert fit.converged
    return data, fit.weights


def test_gradient_and_curvature_match_autograd() -> None:
    data = make_synthetic_final_layer(records=4, tokens_per_record=3)
    problem = FinalLayerProblem(data, RIDGE)
    generator = torch.Generator().manual_seed(1)
    weights = torch.randn(data.dimension, generator=generator, dtype=torch.float64)

    def objective(flat: torch.Tensor) -> torch.Tensor:
        logits = data.base_logits + data.features @ flat.view(problem.shape)
        loss = torch.nn.functional.cross_entropy(logits, data.targets, reduction="sum")
        return loss + 0.5 * RIDGE * flat.square().sum()

    gradient = torch.autograd.functional.jacobian(objective, weights)
    hessian = torch.autograd.functional.hessian(objective, weights)
    assert torch.allclose(problem.linearize(weights), gradient, atol=1e-10)
    assert torch.allclose(problem.dense_hessian(), hessian, atol=1e-10)
    assert torch.allclose(problem.matvec(weights), hessian @ weights, atol=1e-10)
    ridge = RIDGE * torch.ones(data.dimension, dtype=torch.float64)
    assert torch.allclose(problem.diagonal() + ridge, hessian.diagonal(), atol=1e-10)


def test_sampled_diagonal_is_unbiased() -> None:
    data = make_synthetic_final_layer(records=4, tokens_per_record=3)
    problem = FinalLayerProblem(data, RIDGE)
    generator = torch.Generator().manual_seed(2)
    rows = torch.arange(problem.tokens)
    draws = [problem.sampled_diagonal(rows, generator) for _ in range(4000)]
    error = torch.stack(draws).mean(dim=0) - problem.diagonal()
    assert float(error.abs().max() / problem.diagonal().max()) < 0.03


def test_woodbury_downdate_is_exact(fitted) -> None:
    data, weights = fitted
    full = FinalLayerProblem(data, RIDGE)
    full.linearize(weights)
    solver = WoodburyInverse()
    solver.start(full)
    removed = FinalLayerProblem(data.only(3), RIDGE)
    removed.linearize(weights)
    solver.delete(removed)
    retained = FinalLayerProblem(data.without(3), RIDGE)
    retained.linearize(weights)
    expected = torch.linalg.inv(retained.dense_hessian())
    assert torch.allclose(solver.inverse, expected, atol=1e-9)


def test_products_to_error_matches_reference(fitted) -> None:
    data, weights = fitted
    problem = FinalLayerProblem(data.without(0), RIDGE)
    gradient = problem.linearize(weights)
    hessian = problem.dense_hessian()
    exact = torch.linalg.solve(hessian, gradient)
    result = preconditioned_cg(problem.matvec, gradient, tolerance=1e-12)
    count = int(products_to_error(result, gradient, 1e-3))

    def relative_error(iterations: int) -> float:
        error = exact - (
            preconditioned_cg(
                problem.matvec, gradient, tolerance=0.0, max_iter=iterations
            ).solution
        )
        return math.sqrt(float(error @ hessian @ error / (exact @ hessian @ exact)))

    assert relative_error(count) <= 1e-3 < relative_error(count - 1)


def test_safeguarded_start_never_increases_the_error(fitted) -> None:
    data, weights = fitted
    problem = FinalLayerProblem(data.without(0), RIDGE)
    gradient = problem.linearize(weights)
    hessian = problem.dense_hessian()
    exact = torch.linalg.solve(hessian, gradient)
    generator = torch.Generator().manual_seed(3)
    for _ in range(20):
        previous = torch.randn(
            gradient.shape, generator=generator, dtype=gradient.dtype
        )
        start, product = safeguarded_start(problem.matvec, gradient, previous)
        error = exact - start
        assert torch.allclose(product, hessian @ start, atol=1e-9)
        assert float(error @ hessian @ error) <= float(exact @ hessian @ exact) + 1e-12


def test_recycled_curvature_reduces_products(fitted) -> None:
    data, weights = fitted
    first = FinalLayerProblem(data.without(0), RIDGE)
    gradient = first.linearize(weights)
    solved = preconditioned_cg(
        first.matvec, gradient, tolerance=1e-10, keep_directions=True
    )
    recycled = recycled_preconditioner(
        solved.directions, solved.direction_products, RIDGE
    )
    assert recycled is not None
    basis = recycled.basis
    identity = torch.eye(recycled.rank, dtype=basis.dtype)
    assert torch.allclose(basis.T @ basis, identity, atol=1e-8)

    second = FinalLayerProblem(data.without(0).without(1), RIDGE)
    gradient = second.linearize(weights - solved.solution)
    tolerance = 1e-6 * float(gradient.norm())
    plain = preconditioned_cg(second.matvec, gradient, tolerance=tolerance)
    reused = preconditioned_cg(
        second.matvec, gradient, preconditioner=recycled, tolerance=tolerance
    )
    assert plain.converged and reused.converged
    assert reused.products < plain.products


@pytest.mark.parametrize(
    "make_solver",
    [
        PlainCG,
        WoodburyInverse,
        lambda: LowRankInverse(20),
        DiagonalGaussNewton,
        lambda: DiagonalGaussNewton(sample_fraction=0.5),
        PredictorCorrector,
        lambda: PredictorCorrector(predictor_fraction=None),
        lambda: PredictorCorrector(recycle=False),
    ],
)
def test_sequence_matches_exact_refit(fitted, make_solver) -> None:
    data, weights = fitted
    requests = [5, 11, 2, 20]
    result = unlearn_sequence(
        data, weights, requests, make_solver(), ridge=RIDGE, gate=GATE
    )
    assert all(deletion.converged for deletion in result.deletions)
    retained = data
    for record in requests:
        retained = retained.without(record)
    refit = newton_fit(
        FinalLayerProblem(retained, RIDGE),
        torch.zeros_like(weights),
        PlainCG(),
        gate=GATE,
    )
    # ||W - W*|| <= ||gradient|| / ridge <= gate / sqrt(ridge) for each solution.
    distance = float(torch.linalg.vector_norm(result.weights - refit.weights))
    assert distance <= 2 * GATE / math.sqrt(RIDGE)


def test_unknown_record_is_rejected(fitted) -> None:
    data, weights = fitted
    with pytest.raises(ValueError, match="not in the retained data"):
        unlearn_sequence(data, weights, [1, 1], PlainCG(), ridge=RIDGE, gate=GATE)
