#!/usr/bin/env python3
"""Save the last hidden states of a frozen causal LM on question-answer pairs.

The trainable part of the experiment is the final softmax layer only. The LM is
therefore run once, and its hidden states and logits at the answer tokens are kept.
Needs the ``qwen`` extra. See docs/final_layer_algorithms.md for the downloads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local model directory or id")
    parser.add_argument(
        "--qa", required=True, help='JSON lines with "question" and "answer"'
    )
    parser.add_argument("--records", type=int, default=400)
    parser.add_argument(
        "--vocabulary",
        type=int,
        default=256,
        help="most common answer tokens kept, plus one token for all others",
    )
    parser.add_argument("--max-answer-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", default="artifacts/final_layer_features.pt")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model = model.to(device).eval()

    lines = Path(args.qa).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    if len(rows) < args.records:
        raise SystemExit(f"only {len(rows)} question-answer pairs in {args.qa}")
    rows = rows[:: len(rows) // args.records][: args.records]
    pairs = []
    for row in rows:
        prompt = tokenizer(f"Question: {row['question']}\nAnswer:").input_ids
        answer = tokenizer(" " + row["answer"]).input_ids[: args.max_answer_tokens]
        pairs.append((prompt, answer))

    all_targets = torch.tensor([token for _, answer in pairs for token in answer])
    counts = torch.bincount(all_targets, minlength=model.config.vocab_size)
    kept = counts.argsort(descending=True, stable=True)[: args.vocabulary - 1]
    other = args.vocabulary - 1
    to_reduced = torch.full((model.config.vocab_size,), other)
    to_reduced[kept] = torch.arange(other)

    features: list[torch.Tensor] = [torch.empty(0)] * len(pairs)
    logits: list[torch.Tensor] = [torch.empty(0)] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i])))
    for begin in range(0, len(order), args.batch_size):
        batch = order[begin : begin + args.batch_size]
        sequences = [pairs[i][0] + pairs[i][1] for i in batch]
        tokens = torch.zeros(len(batch), max(map(len, sequences)), dtype=torch.long)
        for line, sequence in enumerate(sequences):
            tokens[line, : len(sequence)] = torch.tensor(sequence)
        # Padding is on the right, so a causal model never sees it at real positions.
        hidden = model.model(tokens.to(device)).last_hidden_state
        for line, i in enumerate(batch):
            prompt, answer = pairs[i]
            first = len(prompt) - 1  # this position predicts the first answer token
            states = hidden[line, first : first + len(answer)]
            log_probs = torch.log_softmax(model.lm_head(states).double(), dim=1).cpu()
            top = log_probs[:, kept]
            rest = torch.log1p(-top.exp().sum(dim=1).clamp(max=1 - 1e-12))
            logits[i] = torch.cat([top, rest[:, None]], dim=1).float()
            features[i] = states.cpu()
        print(f"{begin + len(batch)}/{len(order)} records", flush=True)

    stacked = torch.cat(features)
    # Rescale so that the mean squared row norm is one, which fixes the ridge's unit.
    stacked = stacked / stacked.square().sum(dim=1).mean().sqrt()
    record_ids = torch.tensor([i for i, (_, a) in enumerate(pairs) for _ in a])
    targets = to_reduced[all_targets]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": stacked,
            "base_logits": torch.cat(logits),
            "targets": targets,
            "record_ids": record_ids,
        },
        output,
    )
    share = float((targets == other).float().mean())
    print(
        f"{len(pairs)} records, {len(targets)} answer tokens, "
        f"{share:.0%} of them mapped to the 'other' token; saved to {output}"
    )


if __name__ == "__main__":
    main()
