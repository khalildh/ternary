# Merging ternary forks (branch-train-merge with TIES on trits)

Question: two latent-free ternary models are forked from one base and fine-tuned on different
knowledge. Can their weights be merged into one model that knows both, and does ternary make
merging easier or harder?

Script: `phase2/ties_merge.py`. Merge functions are unit-tested in `tests/test_ties_merge.py`.

## Procedure

| model | how |
|---|---|
| base | latent-free ternary model (`ternary-latentfree` settings from `phase0.train`) trained on general text |
| fork A / fork B | base fine-tuned on general text plus facts about entity set A / B (sets are disjoint); `--fact-frac` of the rows are facts |
| joint | base fine-tuned on facts A ∪ B for the steps of both forks combined: the upper bound a merge is compared with |
| merge | A and B merged by one of the methods below |
| merge+heal | the merge fine-tuned for `--heal-steps` on **general text only**. The heal never sees a fact, so any recall after healing comes from the merged weights |

Every fine-tune starts with fresh optimizer state (zero latent-free accumulators).

Facts are templated sentences about invented names, one per (name, relation), using four
relations (color, pet, food, place) with 10 common values each:
`Zubor likes to eat cake .`. **Recall** counts a fact as known when every value token is the
argmax after the prompt. **NLL** is the mean negative log-likelihood of the value tokens.
Chance recall is about 10%, the level of a model that knows the relation's values but not the
entity's.

## Merge methods

BitLinear weights are trit codes in {−1, 0, +1} with one float scale per tensor. Everything
else is float: embeddings, norms and the scales.

- **avg**: average the dequantized weights `codes × scale` of the forks, then re-ternarize with
  absmean (`ternary_codes`). This naive merge ignores the base.
- **task**: task arithmetic, `base + Σ (fork − base)`. Trits are rounded and clipped back to
  {−1, 0, +1}.
- **ties**: TIES-merging (Yadav et al. 2023) on the deltas from the base.
  - Floats: keep the top `--density` fraction of each delta by magnitude, elect a sign per
    weight from the sum of the kept deltas, then average the deltas that agree with that sign.
  - Trits: a trit delta lies in {−2, …, +2} and is already sparse, so there is no trimming.
  - Sign election, set by `--elect`. With `sum` (the default) the summed deltas decide. With
    `count`, a majority vote of the forks that moved the weight decides; this only differs from
    `sum` with three or more forks.
  - The result is `round_half_away(base + mean agreeing delta)`, clipped to {−1, 0, +1}.
  - A trit that only one fork moved takes that fork's value. If both forks moved it the same
    way, both agree. If they moved it equally far in opposite directions, the base trit stays.

The script also reports how far the forks moved the trits: the fraction of trits each fork
changed, the fraction both forks changed, and the fraction where they disagree. This is the
ternary-specific quantity that decides how much TIES has to arbitrate.

## Running

```sh
uv run python -m phase0.data                           # once: TinyStories tokens in data/ (else synthetic)
uv run python -m phase2.ties_merge --name tm-small --preset small \
    --base-steps 4000 --fork-steps 1500 --heal-steps 300 --entities 50
uv run python -m phase2.ties_merge --name tm-smoke --synthetic   # CPU-sized check of the pipeline
```

Results go to `runs/<name>/results.json` (plus the trit statistics) and `runs/<name>/results.md`.
Without `data/tokenizer.json`, `train.bin` and `valid.bin` (or with `--synthetic`), the
general text is a generated corpus with a word-level tokenizer.

## Results

Synthetic corpus, CPU (MLX CPU backend, Linux), `--preset tiny`: dim 64, 2 layers, 100k
trits. Batch 16 × 64 tokens. The base is 1000 steps of general text with the default
`ternary-latentfree` settings. Each fork gets 10 invented names, so 40 facts; the joint model
sees 80. Fork settings: 1000 steps, `--fact-frac 0.75`, `--heal-steps 150`. Everything is
seeded and deterministic: rerunning a configuration reproduces its table exactly.

```sh
B="--preset tiny --batch-size 16 --seq-len 64 --entities 10 --eval-tokens 16384"
uv run python -m phase2.ties_merge --name tm-base $B --base-steps 1000 --methods ties --heal-steps 0
F="$B --fork-steps 1000 --fact-frac 0.75 --heal-steps 150 --base runs/tm-base/base.safetensors --set lr=0.01"
uv run python -m phase2.ties_merge --name tm-tau05 $F                 # table 1, tau 0.05
uv run python -m phase2.ties_merge --name tm-tau20 $F --set tau=0.2   # table 1, tau 0.2
uv run python -m phase2.ties_merge --name tm-tau20 $F --set tau=0.2 --reuse --heal-steps 0 \
    --methods a/base,base/a,ties/a,a/ties@1,a/avg,ties/avg   # table 2
```

### Table 1: merges of two forks that each know their own facts

Recall is the fraction of each fork's 40 facts recalled exactly; chance is about 10%.

| model | tau 0.05: general loss | recall A | recall B | tau 0.2: general loss | recall A | recall B |
|---|---|---|---|---|---|---|
| base | 1.239 | 10.0% | 12.5% | 1.239 | 10.0% | 12.5% |
| fork A | 1.266 | **100%** | 10.0% | 1.260 | **97.5%** | 10.0% |
| fork B | 1.258 | 5.0% | **100%** | 1.260 | 15.0% | **100%** |
| joint (upper bound) | 1.244 | **100%** | **100%** | 1.247 | **100%** | **100%** |
| avg | 1.817 | 10.0% | 10.0% | 1.405 | 15.0% | 12.5% |
| avg + heal | 1.246 | 7.5% | 17.5% | 1.243 | 15.0% | 17.5% |
| task | 4.550 | 7.5% | 10.0% | 2.201 | 7.5% | 10.0% |
| task + heal | 1.259 | 12.5% | 10.0% | 1.244 | 20.0% | 17.5% |
| ties | 4.648 | 2.5% | 12.5% | 7.664 | 0.0% | 0.0% |
| ties + heal | 1.249 | 12.5% | 17.5% | 1.245 | 15.0% | 15.0% |
| trits moved by fork A / fork B | 50.6% / 49.4% | | | 5.2% / 7.2% | | |
| trits moved by both / in conflict | 27.0% / 13.1% | | | 1.8% / 0.38% | | |

### Table 2: which half breaks (tau 0.2 forks, no heal)

`TRIT/FLOAT`: how the trit codes and the float tensors were combined. `a` = fork A's
tensors, `base` = the base's.

| merge | general loss | recall A | recall B | reading |
|---|---|---|---|---|
| a/base | 1.254 | 12.5% | 12.5% | A's trits on the base floats: language intact, facts gone |
| base/a | 1.363 | 17.5% | 7.5% | A's floats on the base trits: facts gone too |
| ties/a | 1.377 | 35.0% | 7.5% | merging only the trits keeps a third of A's facts |
| a/avg | 1.539 | 10.0% | 12.5% | averaging only the floats loses all of them |
| a/ties@1 | 9.086 | 5.0% | 0.0% | TIES on the floats (untrimmed) breaks the model |
| ties/avg | 1.461 | 12.5% | 12.5% | |

With tau 0.05, mixing halves is far worse: `a/base` has general loss 15.8 and `base/a` 11.5.
There the trits and floats each fork moved are tied to each other.

### Findings

1. **No merge kept the facts.** In every configuration the merged model, healed or not,
   recalls each fork's facts at chance (≤ 20%). The joint model, trained on both fact sets for
   the same total steps, recalls 100% of both. TIES, task arithmetic and averaging all fail;
   healing on general text repairs the language (general loss back to ≈ 1.245) but not the
   facts.
2. **Latent-free fine-tuning churns trits.** At the default `tau=0.05`, `gamma=0.01`, a fork
   flips about half of all trits while its general loss barely moves. The accumulator's noise
   alone, std ≈ √(γ/2) ≈ 0.07, exceeds tau, so most flips are a random walk, and 13% of the
   trits end up in conflict between the forks. Raising tau to 0.2 during fine-tuning cuts the
   moved trits to 5–7% and conflicts to 0.4%, with the same fork quality. These are sparse,
   nearly disjoint trit task vectors, the case TIES is designed for. This is the useful
   ternary-specific result: flip threshold during fine-tuning controls how mergeable the trits
   are.
3. **Sparse trit deltas aren't enough, because the facts live in the trits and the floats
   together.** Fork A's trits need fork A's embeddings and scales, and vice versa (table 2).
   Even with A's floats kept intact, adding B's 7% of trit moves (only 0.4% conflicting)
   leaves 35% of A's facts. Merging the floats is worse than merging the trits: the floats
   (embeddings, norms, scales) moved far under AdamW at `lr=0.01`, and TIES' per-coordinate
   sign election makes vectors that belong to neither fork.
4. **Freezing the floats doesn't help at this size.** Fine-tuning only the trits (`--set lr=0`,
   with tau 0.05, 0.2, or 0.1 + gamma 0.03) can't store the facts. Recall stalls at 22.5%,
   about what knowing each relation's value distribution gets you. At the default float
   `lr=1.5e-3`, forks stall at 22–28% too, which is why the runs above use `lr=0.01`.

### Caveats and next steps

These are tiny models with a short base run, so the fine-tunes move the weights a lot, which
is the regime where merging is known to fail. Float LLM merging works on top of strongly
pretrained bases, where fine-tuning deltas are small. Other caveats:

- Each invented name is one new token of the synthetic word-level tokenizer, unseen by the
  base, so its embedding row starts untrained.
- Recall is measured on 40 facts per fork, so one fact is 2.5 points.

The real test is the TinyStories run on the Mac with these changes:

- `--preset small` or larger, and a base trained for many more steps;
- BPE names, which share subword tokens;
- forks at a lower float `lr` and `--set tau=0.2`, with deltas measured;
- `--elect count` with three or more forks.

If facts still don't survive:

- merge with fact replay during the heal (a distillation-style heal from the forks' outputs);
- keep the merged trits but distill the floats.
