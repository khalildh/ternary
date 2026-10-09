# TOFU with an erasable triadic memory on a frozen LLM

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
  `triadic/README.md` section 23).

The backbone never changes; only the memory does. Background: `triadic/README.md` sections 16-23.

## Run it (on the Mac)

```sh
# deps not in pyproject: mlx-lm (model loading), datasets (TOFU); scipy optional (KS test)
U="uv run --with mlx-lm --with datasets --with scipy python -m triadic.tofu.run"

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
`uv run --with mlx-lm --with pytest pytest -q -n0 tests/test_tofu_memory.py`.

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

Nothing here has been run at 1B yet; timings are unknown. The machine is shared: run `write` in the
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
- Metrics follow the TOFU paper's definitions (`metrics.py`); prompt formatting and ROUGE tokenization
  differ in details from OpenUnlearning, so compare rows of these tables with each other, and check against
  OpenUnlearning before quoting numbers next to its leaderboard.
- Data: Hugging Face `locuslab/TOFU` (`full`, `forgetXX_perturbed`, `retain_perturbed`,
  `real_authors_perturbed`, `world_facts_perturbed`), or `--data DIR` with `<config>.json` files. Authors
  are the full set's consecutive blocks of 20.
