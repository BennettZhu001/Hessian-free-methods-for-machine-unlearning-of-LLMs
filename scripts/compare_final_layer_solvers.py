#!/usr/bin/env python3
"""Cost of one Newton system, for each solver, at the second deletion of a sequence.

All solvers get the same matrix and right-hand side. The first deletion is solved
with plain CG, and its search directions are what recycling and the warm start use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tiny_unlearning.deletion_solvers import (
    DiagonalGaussNewton,
    LowRankInverse,
    PlainCG,
    PredictorCorrector,
    newton_fit,
    safeguarded_start,
)
from tiny_unlearning.final_layer import (
    FinalLayerProblem,
    load_final_layer,
    make_synthetic_final_layer,
)
from tiny_unlearning.pcg import preconditioned_cg, products_to_error

TARGETS = (1e-1, 1e-2, 1e-3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", help="omit to use a small synthetic problem")
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ranks", type=int, nargs="*", default=[100, 200])
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.features:
        data = load_final_layer(args.features)
    else:
        data = make_synthetic_final_layer()
    records = data.record_ids.unique()
    generator = torch.Generator().manual_seed(args.seed)
    first, second = records[torch.randperm(len(records), generator=generator)[:2]]

    gate = 1e-2
    full = FinalLayerProblem(data, args.ridge)
    zero = torch.zeros(data.dimension, dtype=data.features.dtype)
    fit = newton_fit(full, zero, PlainCG(), gate=gate)
    original = fit.weights

    problem = FinalLayerProblem(data.without(int(first)), args.ridge)
    gradient = problem.linearize(original)
    tight = 3e-5
    previous = preconditioned_cg(
        problem.matvec,
        gradient,
        tolerance=tight * float(gradient.norm()),
        keep_directions=True,
    )
    weights = original - previous.solution
    weights = newton_fit(problem, weights, PlainCG(), gate=gate).weights

    data_after = data.without(int(first)).without(int(second))
    problem = FinalLayerProblem(data_after, args.ridge)
    gradient = problem.linearize(weights)
    tolerance = tight * float(gradient.norm())
    rows = []

    def report(name: str, result, *, extra: float = 0.0, setup: float = 0.0) -> None:
        costs = [products_to_error(result, gradient, t, extra=extra) for t in TARGETS]
        rows.append({"solver": name, "products": costs, "setup_products": setup})
        cells = "".join(f"{cost:9.1f}" for cost in costs)
        print(f"{name:58s}{cells}{setup:9.0f}", flush=True)

    print(
        f"ridge {args.ridge}, {len(records)} records, {full.tokens} tokens, "
        f"{data.dimension} parameters, full fit {fit.products:.0f} products"
    )
    header = "".join(f"{f'to {t:g}':>9s}" for t in TARGETS)
    print(f"{'products until the relative error is at most':58s}{header}{'setup':>9s}")

    plain = PlainCG().solve(problem, gradient, tolerance)
    report("plain CG", plain)
    start, product = safeguarded_start(problem.matvec, gradient, previous.solution)
    cosine = float(
        torch.dot(gradient, previous.solution)
        / torch.sqrt(torch.dot(gradient, plain.solution))
        / torch.sqrt(torch.dot(previous.solution, problem.matvec(previous.solution)))
    )
    warm = preconditioned_cg(
        problem.matvec,
        gradient,
        initial=start,
        initial_product=product,
        tolerance=tolerance,
    )
    report("plain CG, previous solution as warm start", warm, extra=1)

    for power in (0.5, 0.75, 1.0):
        solver = DiagonalGaussNewton(power=power, warm_start=False)
        report(solver.name, solver.solve(problem, gradient, tolerance))
    solver = DiagonalGaussNewton(sample_fraction=0.1, warm_start=False)
    report(solver.name, solver.solve(problem, gradient, tolerance))

    for fraction, recycle in ((0.1, False), (None, True), (0.1, True)):
        solver = PredictorCorrector(predictor_fraction=fraction, recycle=recycle)
        solver.observe(previous, args.ridge)
        before = problem.products
        result = solver.solve(problem, gradient, tolerance)
        predictor = problem.products - before - result.products
        report(solver.name, result, extra=predictor)

    full.linearize(original)
    for rank in args.ranks:
        solver = LowRankInverse(rank)
        before = full.products
        solver.start(full)
        setup = full.products - before
        report(solver.name, solver.solve(problem, gradient, tolerance), setup=setup)

    if args.output:
        summary = {
            "ridge": args.ridge,
            "seed": args.seed,
            "records": len(records),
            "tokens": full.tokens,
            "parameters": data.dimension,
            "full_fit_products": fit.products,
            "cosine_with_previous_solution": cosine,
            "error_targets": list(TARGETS),
            "solvers": rows,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
