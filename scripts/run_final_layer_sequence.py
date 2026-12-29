#!/usr/bin/env python3
"""Delete records one at a time with each algorithm and compare with exact refitting."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from tiny_unlearning.deletion_solvers import (
    DiagonalGaussNewton,
    LowRankInverse,
    PlainCG,
    PredictorCorrector,
    WoodburyInverse,
    newton_fit,
    unlearn_sequence,
)
from tiny_unlearning.final_layer import (
    FinalLayerData,
    FinalLayerProblem,
    load_final_layer,
    make_synthetic_final_layer,
)

SOLVERS = {
    "plain": PlainCG,
    "algorithm1-exact": WoodburyInverse,
    "algorithm1-lowrank": lambda: LowRankInverse(200),
    "algorithm2": DiagonalGaussNewton,
    "algorithm3": PredictorCorrector,
    "algorithm3-no-predictor": lambda: PredictorCorrector(predictor_fraction=None),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", help="omit to use a small synthetic problem")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=["plain"])
    parser.add_argument("--deletions", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument(
        "--gate", type=float, default=1e-3, help="on ||gradient|| / sqrt(ridge)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output")
    return parser.parse_args()


def mean_kl(
    data: FinalLayerData, reference: torch.Tensor, other: torch.Tensor
) -> float:
    """Mean over tokens of KL(reference || other)."""
    shape = (data.features.shape[1], data.base_logits.shape[1])
    base, features = data.base_logits.double(), data.features.double()
    p = torch.log_softmax(base + features @ reference.double().view(shape), dim=1)
    q = torch.log_softmax(base + features @ other.double().view(shape), dim=1)
    return float((p.exp() * (p - q)).sum(dim=1).mean())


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
    order = torch.randperm(len(records), generator=generator)[: args.deletions]
    requests = [int(record) for record in records[order]]
    mask = torch.isin(data.record_ids, records[order])
    deleted, retained = data.select(mask), data.select(~mask)

    zero = torch.zeros(data.dimension, dtype=data.features.dtype)
    full = FinalLayerProblem(data, args.ridge)
    fit = newton_fit(full, zero, PlainCG(), gate=args.gate)
    refit_problem = FinalLayerProblem(retained, args.ridge)
    refit = newton_fit(refit_problem, zero, PlainCG(), gate=args.gate)
    # Retraining may use the better solver too, so its cost is reported both ways.
    recycling = PredictorCorrector(predictor_fraction=None)
    fast_refit = newton_fit(refit_problem, zero, recycling, gate=args.gate)
    if not (fit.converged and refit.converged and fast_refit.converged):
        raise SystemExit("the reference fits did not reach the gate")
    summary = {
        "ridge": args.ridge,
        "gate": args.gate,
        "seed": args.seed,
        "tokens": full.tokens,
        "parameters": data.dimension,
        "requests": requests,
        "refit_from_zero_products": {
            "plain CG": refit.products,
            "recycled curvature": fast_refit.products,
        },
        "kl_if_nothing_is_deleted": {
            "deleted": mean_kl(deleted, refit.weights, fit.weights),
            "retained": mean_kl(retained, refit.weights, fit.weights),
        },
        "solvers": [],
    }
    print(json.dumps(summary, indent=2), flush=True)
    for key in args.solvers:
        solver = SOLVERS[key]()
        began = time.perf_counter()
        result = unlearn_sequence(
            data, fit.weights, requests, solver, ridge=args.ridge, gate=args.gate
        )
        row = {
            "solver": solver.name,
            "setup_products": result.setup_products,
            "products_per_deletion": [d.products for d in result.deletions],
            "all_converged": all(d.converged for d in result.deletions),
            "kl_to_refit": {
                "deleted": mean_kl(deleted, refit.weights, result.weights),
                "retained": mean_kl(retained, refit.weights, result.weights),
            },
            "seconds": time.perf_counter() - began,
            "deletions": [asdict(deletion) for deletion in result.deletions],
        }
        summary["solvers"].append(row)
        shown = {name: value for name, value in row.items() if name != "deletions"}
        print(json.dumps(shown), flush=True)

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
