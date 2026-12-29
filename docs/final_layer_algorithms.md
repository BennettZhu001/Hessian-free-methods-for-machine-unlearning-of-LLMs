# Sequential deletion from the final layer

This track compares three Newton-PCG algorithms on a real language model in the
simplest setting where the retrained model is unique: a public model is frozen, and
only a correction to its final softmax layer is trained on the data that may have to
be deleted.

## Model

The frozen model maps each answer token to a hidden vector $h$ and logits $a_0(h)$.
The trained logits are $a_0(h)+W^\top h$, starting from $W=0$. After the records in
$S$ are deleted, the objective is

$$
F_{\backslash S}(W)=\sum_{i\notin S}\ell_i(W)+\frac{\lambda}{2}\|W\|_F^2 .
$$

It is strictly convex, so exact retraining has one answer $W^*_{\backslash S}$, and
$\|W-W^*_{\backslash S}\|_F\le\|\nabla F_{\backslash S}(W)\|_F/\lambda$ bounds the
distance to it. All algorithms stop when $\|\nabla F\|_F/\sqrt\lambda$ is at most the
gate.

The loss is a **sum** with a fixed ridge. Deleting a record then subtracts exactly
that record's curvature, which is what makes a Woodbury downdate low-rank. With an
average over the remaining records, each deletion would rescale the whole matrix.

For this model the Gauss-Newton matrix and the Hessian are the same matrix.

## Algorithms

Each request takes Newton steps $H d=g$ with the exact retained-data gradient $g$ and
full-data products $Hv$. The algorithms differ only in how CG is started and
preconditioned (`src/tiny_unlearning/deletion_solvers.py`).

| | Preconditioner | Start |
|---|---|---|
| Algorithm 1, `WoodburyInverse` | Inverse Hessian at the original solution, downdated exactly for each deletion | $P g$ |
| Algorithm 1, `LowRankInverse` | Randomized Nystrom approximation of that inverse, built once | zero |
| Algorithm 2, `DiagonalGaussNewton` | $(\mathrm{diag}\,G+\lambda)^{0.75}$, exact or sampled (Gauss-Newton-Bartlett) | previous solution, rescaled so that it cannot hurt |
| Algorithm 3, `PredictorCorrector` | Curvature recycled from the search directions of earlier solves | solution of the same system on a mini-batch |

Two points are interpretations and may change:

- **Predictor and corrector.** The predictor solves with curvature from a random 10%
  of the tokens, and the corrector solves with all of them.
- **Recycling.** CG has already computed $Hp$ for every earlier search direction $p$.
  The large Ritz pairs on their span give a low-rank preconditioner at no extra
  product. The earlier *solution* is a different object and is used in Algorithm 2.

The ingredients are standard. The diagonal with power 0.75 and the warm start are from
Martens (2010), the sampled diagonal from Sophia (Liu et al., 2023), the low-rank
preconditioner from Frangella, Tropp and Udell (2023), and recycling for sequences of
linear systems from Parks et al. (2006).

Algorithm 1 and recycled curvature keep information computed from records that are
later deleted. That state must stay private, and it rules both out when nothing but
the released model may be kept between requests.

## Reproduce

Without any download, on a small synthetic problem:

```bash
python scripts/compare_final_layer_solvers.py --ridge 0.1 --ranks 20
python scripts/run_final_layer_sequence.py --ridge 0.1 \
  --solvers plain algorithm1-exact algorithm2 algorithm3
```

On Qwen3-0.6B and the TOFU question-answer pairs (about 1.5 GB of downloads):

```bash
python -m pip install -e '.[qwen]'
mkdir -p artifacts/qwen3-0.6b
for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
         model.safetensors; do
  curl -L -o artifacts/qwen3-0.6b/$f \
    https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f
done
curl -L -o artifacts/tofu_full.json \
  https://huggingface.co/datasets/locuslab/TOFU/resolve/main/full.json

python scripts/extract_final_layer_features.py \
  --model artifacts/qwen3-0.6b --qa artifacts/tofu_full.json
python scripts/compare_final_layer_solvers.py \
  --features artifacts/final_layer_features.pt --ridge 1
python scripts/run_final_layer_sequence.py \
  --features artifacts/final_layer_features.pt --ridge 1 \
  --solvers plain algorithm1-lowrank algorithm2 algorithm3-no-predictor algorithm3
```

The features come from 400 question-answer pairs, 12,192 answer tokens. The vocabulary
is reduced to the 255 most common answer tokens plus one token for all others, which
covers 36% of the answer tokens. $W$ then has 1,024 × 256 = 262,144 entries.

## Results

All numbers are from CPU runs in float32, and the raw output is in `results/`. The
unit is one **product**: one application of the curvature to all retained tokens.
Mini-batch work is counted in proportion to its size.

**One Newton system** (`final_layer_solvers_*.json`): products until the relative
error in the Hessian norm is at most 0.1 / 0.01 / 0.001, for the second deletion of a
sequence, seed 0.

| Solver | Ridge 1 | Ridge 0.1 |
|---|---|---|
| Plain CG | 15 / 27 / 38 | 43 / 80 / 116 |
| Plain CG, warm start from the previous solution | 16 / 28 / 39 | 43 / 80 / 118 |
| Algorithm 2, exact diagonal, power 0.75, zero start | 10 / 33 / 58 | 28 / 97 / 169 |
| Algorithm 2, sampled diagonal, power 0.75, zero start | 10 / 33 / 60 | 29 / 104 / 179 |
| Algorithm 3, mini-batch predictor only | 11 / 25 / 37 | 43 / 79 / 117 |
| Algorithm 3, recycled curvature only | 6 / 11 / 16 | 16 / 29 / 42 |
| Algorithm 3, both | 6 / 11 / 16 | 17 / 30 / 45 |
| Algorithm 1, rank 100 (100 set-up products) | 5 / 9 / 13 | 14 / 26 / 38 |
| Algorithm 1, rank 200 (200 set-up products) | 4 / 7 / 10 | 10 / 19 / 28 |

- The diagonal helps only at low accuracy and costs more than plain CG at high accuracy.
- The previous solution is a useless start, because each request removes a different
  record and consecutive solutions are nearly orthogonal in the Hessian norm.
- Recycled curvature cuts the work by more than half without any extra product.
- A second random seed at ridge 1 gives the same ranking.

**Five deletions in a row** (`final_layer_sequence_*.json`): products per request, to
the gate $\|\nabla F\|_F/\sqrt\lambda\le10^{-3}$, seed 0.

| Solver | Ridge 1: first, later mean, total | Ridge 0.1: first, later mean, total |
|---|---|---|
| Plain CG (warm-started exact refitting) | 61, 63, 314 | 182, 226, 1,085 |
| Algorithm 1, rank 200, total with set-up | 14, 16, 277 | 44, 53, 456 |
| Algorithm 2 | 85, 98, 478 | 285, 330, 1,607 |
| Algorithm 3, recycled curvature only | 40, 22, 127 | 111, 57, 339 |
| Algorithm 3, predictor and recycling | 38, 24, 133 | 137, 74, 434 |

Refitting once from $W=0$ takes 113 products at ridge 1 and 542 at ridge 0.1 with
plain CG, or 105 and 433 when it recycles curvature between its own Newton steps.

After the fifth deletion, every algorithm agrees with a refit from $W=0$: the mean
KL divergence of the next-token distributions is below $10^{-12}$ on deleted and on
retained tokens. With nothing deleted it is 0.0045 on the deleted tokens at ridge 1
and 0.056 at ridge 0.1.

## Limitations

- One model, one dataset, a reduced vocabulary, one or two random seeds, and products
  instead of wall-clock time on a GPU.
- Only the final layer is trained. For LoRA the Jacobian involves the whole network,
  and the ranking of the preconditioners may change.
- The agreement with refitting is numerical. No noise is added, so nothing here is a
  certificate of removal, and the guarantee would not cover the frozen model's own
  pretraining data.
- At ridge 1 the fit barely moves the public model, so deleting a record changes
  little. The ridge 0.1 results are the more demanding test.

## References

- Martens (2010), [Deep learning via Hessian-free
  optimization](https://www.cs.utoronto.ca/~jmartens/docs/Deep_HessianFree.pdf).
- Parks, de Sturler, Mackey, Johnson and Maiti (2006), [Recycling Krylov subspaces for
  sequences of linear
  systems](https://vtechworks.lib.vt.edu/items/590c07fe-a0c8-49b2-9494-be5061f5fbf7).
- Frangella, Tropp and Udell (2023), [Randomized Nystrom
  preconditioning](https://arxiv.org/abs/2110.02820).
- Liu et al. (2023), [Sophia: a scalable stochastic second-order optimizer for language
  model pre-training](https://arxiv.org/abs/2305.14342).
- Shang, Zou, Zhu and Maleki (2026), [Error accumulation in second-order sequential
  machine unlearning](https://arxiv.org/abs/2611.03445).
- Maini et al. (2024), [TOFU: a task of fictitious unlearning for
  LLMs](https://arxiv.org/abs/2401.06121).
