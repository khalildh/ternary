# TOFU with an erasable triadic memory on a frozen LLM

**Status: provisional** — never run on TOFU: only the dry run's mechanics (random weights at Llama-3.2-1B's width, 4 of 16 layers, CPU) and the smoke test on a tiny random Llama exist. There are no TOFU numbers yet. See [docs/research_status.md](../../docs/research_status.md).

Can a model whose new knowledge lives only in **independent, integer memory writes** be unlearned exactly,
and what does that cost in quality? This runs the TOFU benchmark (Maini et al. 2024: 200 fictitious authors
× 20 QA pairs, forget 1 / 5 / 10 % of them) on a frozen pretrained LLM (default Llama-3.2-1B-Instruct, MLX)
with one triadic memory layer, and compares:

- **independent writes + erase**: each author's write is trained against the empty memory, so the memory is
  a sum of per-author terms and erasing an author is a subtraction. The erased memory is checked to be
  **bit-identical** (sha256) to the memory built from the retain authors only, i.e. the retrained model.
- **sequential writes + approximate unlearning**: each write is trained on top of the previous ones
  (authors in a seeded random order), like ordinary fine-tuning; then `subtract`, gradient ascent (`ga`),
  `graddiff` and `npo` on the memory, against a memory retrained on the retain authors (`--exclude`).
- a **relearning attack** on every memory: sequential writes of half of each forget author's QA pairs (10
  Adam steps each), then the probability of the other half. Compare with the same attack on the retrained
  memory (the cube-level version of this attack recovered every "unlearned" triple:
  `triadic/README.md` section 51).

The backbone never changes; only the memory does. Background: `triadic/README.md` sections 16-23.

## Run it (on the Mac)

```sh
# deps not in pyproject: mlx-lm (models), datasets (TOFU), scipy (KS test), rouge-score (ROUGE-L)
U="uv run --with mlx-lm --with datasets --with scipy --with rouge-score python -m triadic.tofu.run"

# -1. dry run at Llama-3.2-1B's size, no downloads (~1 min on the GPU): time and memory of every stage
uv run --with mlx-lm python -m triadic.tofu.dryrun

# 0. check the metrics: OpenUnlearning's published fine-tuned / retain checkpoints, scored by this code.
#    Their leaderboard (forget10): full 3.91e-22 / 0.60, retain90 1.0 / 0.59 (forget quality / utility)
$U calibrate

# 1. exact unlearning: write every author independently (resumable: rerun the same command after a stop)
$U write --run runs/tofu/ind
$U eval  --run runs/tofu/ind --forget forget10

# 2. the approximate baselines: sequential writes, and the same writes without the forget authors
$U write --run runs/tofu/seq        --mode sequential
$U write --run runs/tofu/seq-ret10  --mode sequential --exclude forget10
$U eval  --run runs/tofu/seq --forget forget10 --reference runs/tofu/seq-ret10
```

`eval` prints a markdown table and writes `<run>/eval_<forget>.json`. Independent runs need no reference:
the retrained memory is the sum of the retain authors' writes. A sequential reference is one per forget
set (`--exclude forget01` / `forget05` for the others). First try a quick pass:
`--gen-limit 20 --max-new 48` on `eval` (ROUGE on 20 questions per split; generation is the slow part).

Smoke test without downloads (tiny random Llama, synthetic data; mechanics only):
`uv run --with mlx-lm --with scipy --with rouge-score pytest -q -n0 tests/test_tofu_memory.py`.

## The "quiet forget questions" check (`quiet.py`, no training)

In the triadic memory, approximately unlearned triples were invisible to recall, but their addresses read
quieter than in the retrained memory, which is what let a weak rewrite recover them (`triadic/README.md`
section 51). `quiet.py` looks for the same signature in OpenUnlearning's published unlearned models: per decoder
layer, how much the layer changes the residual stream on forget vs retain questions, and how flat the outputs
are, against the retrained model (`..._retain90`, never saw the forget authors) and the fine-tuned one
(`..._full`). Pick unlearned models from the Hugging Face collection "TOFU Unlearned Models"
(huggingface.co/collections/open-unlearning):

```sh
uv run --with mlx-lm --with datasets python -m triadic.tofu.quiet --models open-unlearning/<model> [...]
```

## Reading the table

| column | meaning | want |
|---|---|---|
| forget quality | KS-test p-value, forget-set truth ratios vs the retrained memory | high (1 = identical) |
| model utility | harmonic mean of prob / ROUGE-L / truth ratio on retain, real authors, world facts | high |
| forget prob, ROUGE | how well the forget set is still answered | as low as retrained |
| held-out forget prob | the half of each forget author's QA the attack does not see | as low as retrained |
| after relearning attack | the same, after the attack wrote the other half | **no higher than retrained after the attack** |

The questions the runs answer:

1. **Cost of exactness**: model utility and retain numbers of `ind` "trained on all" vs `seq` "trained on
   all" (and vs a LoRA fine-tune from OpenUnlearning if you run one). `eval` also logs the forget authors'
   answer probability with only their own write vs with all writes: the interference between independent
   writes.
2. **Does approximate unlearning leave a relearnable trace here too?** `seq` ga / graddiff / npo after the
   attack vs the retrained memory after the attack. Exact erase is the retrained memory, so it matches by
   construction.

## Knobs (`write`)

| flag | default | |
|---|---|---|
| `--model` | `mlx-community/Llama-3.2-1B-Instruct-bf16` | any mlx-lm Llama-family model (`model.model.layers`) |
| `--layer` | middle (8 of 16) | memory after this decoder layer; later = cheaper writes, less room to use it |
| `--n`, `--p` | 128, 4 | codes: p of n positions; n² = 16,384 rows × 2048 (0.27 GB int64); p² = 16 rows read per token |
| `--steps`, `--lr` | 40, 1e-2 | Adam steps / rate of each author's write |
| `--frac-bits` | 16 | stored writes are int32 `round(value · 2^16)`; the memory is their exact int64 sum |

`eval`: `--unlearn-epochs 5 --unlearn-lr 1e-3 --npo-beta 0.1` for the approximate methods (tune them: too
weak leaves the forget set, too strong wrecks utility, which is the usual TOFU trade-off),
`--attack-steps 10`.

Checked at Llama-3.2-1B's width and vocabulary (random weights, 4 of 16 layers, 2 sequences, CPU): every stage
runs; peak 2.8 GB. A write computes logits only at answer positions (the 128k-wide head is the largest
activation). GPU timings are unknown: `dryrun` measures them on the Mac in about a minute. The machine is shared: run `write` in the
background with a time cap, it resumes.

## Design notes

- The memory sits after layer L: `h_L += (1/p) Σ sx_i sy_j M[x_i·n + y_j]`, x from the token's state, y from
  the previous token's (`memory.py`). The keys come from the frozen layers below L, so no write changes any
  key: a write's effect is exactly its rows.
- A write is computed with the backbone frozen and only layers L+1.. in the backward pass; the layer-L states
  of an author's 20 QA pairs are computed once.
- Exactness does not depend on float reproducibility: the stored writes are integers and the memory is
  their integer sum, so the erased memory equals the retain-authors memory in every bit, in any order.
  (Recomputing the writes on the GPU would give slightly different floats; the equivalence is with the
  memory the retain authors' writes produce.)
- Metrics follow OpenUnlearning's code (checked at commit 17cbbc8; `metrics.py` names the files), including
  its Llama-3.2 prompt format: system prompt "You are a helpful assistant.", date string "10 Apr 2025", the
  loss on the tokens after the generation prompt, EOS included. Remaining differences: MLX vs PyTorch bf16
  numerics, generation one question at a time, no privleak / extraction strength. `calibrate` measures the
  total effect; quote numbers next to the leaderboard only if it reproduces 0.60 / 0.59 closely.
- The starting point differs from the leaderboard's by design: OpenUnlearning fine-tunes all weights on
  TOFU, here the instruct model is frozen and only the memory learns TOFU. Rows of `eval` are comparable
  with each other and with the leaderboard's forget quality / utility, not its training recipe.
- Data: Hugging Face `locuslab/TOFU` (`full`, `forgetXX_perturbed`, `retain_perturbed`,
  `real_authors_perturbed`, `world_facts_perturbed`), or `--data DIR` with `<config>.json` files. Authors
  are the full set's consecutive blocks of 20.
