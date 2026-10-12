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
4. **Freezing the floats (`--set lr=0`) was confounded.** In those runs the trits learned
   nothing (recall 22.5%), but the shared embedding didn't separate the names. The invented
   names never appear as inputs during base training, and the tied output head pushed all
   their rows the same way, so their mean cosine is 0.997. The trits had no way to tell one name
   from another. Table 3 redoes the test with the forks sharing one frozen embedding that does
   separate the names (`--distinct-names --freeze-embed`).

### Table 3: forks sharing one frozen embedding with distinct names

`--distinct-names` gives the names random embedding rows at the mean norm of the other tokens,
before forking; it costs the base 0.003 of general loss. `--freeze-embed` keeps that embedding
fixed in every fork, the joint model and the heals. Recall is shown as A / B.

| | norms + scales learn (`lr=0.01`), tau 0.2 | trits only (`lr=0`), tau 0.2 | `lr=0.01`, tau 0.05 |
|---|---|---|---|
| fork A / fork B, own facts | 97.5% / 85.0% | 25.0% / 40.0% | 77.5% / 82.5% |
| joint | 100% / 100% | 70.0% / 82.5% | 50.0% / 62.5% |
| trits moved (each fork) / in conflict | 13% / 1.2% | 12–14% / 1.2% | 49% / 12.8% |
| avg | 22.5% / 22.5% | 22.5% / 27.5% | 22.5% / 17.5% |
| task | 0% / 0% | 12.5% / 25.0% | 15.0% / 17.5% |
| ties | 0% / 2.5% | 15.0% / 37.5% | 5.0% / 10.0% |
| best after heal | 20.0% / 32.5% (task) | 17.5% / 35.0% (ties/a) | 30.0% / 27.5% (avg) |

- **A shared, name-separating embedding is what lets the forks learn.** The forks reach 85–97.5%
  with only norms, scales and trits learning, against 22.5% with the collapsed embedding. Trits
  alone learn some of the facts (25% / 40%).
- **Merging still loses most of the facts** whenever norms and scales also moved: ≤ 35% after
  merging, with or without a heal.
- **With trits as the only difference, TIES keeps more.** Fork B's recall goes from 40% to 37.5%
  after TIES; fork A's from 25% to 15%. That is the best retention of any configuration, but
  the forks know too little for it to mean much (40 facts per fork, 2.5 points each).

### Table 4: disjoint trit halves (`--partition`)

Before forking, the trits are split at random into two halves. Fork A may only flip trits in
its half and fork B only in the other, so the forks' trit deltas never overlap and every merge
is an exact integer union: `base + d_A + d_B`, with no conflicts. Same settings as table 3
(shared frozen name-separating embedding, tau 0.2). Recall is shown as A / B.

| | norms + scales learn (`lr=0.01`) | trits only (`lr=0`) |
|---|---|---|
| fork A / fork B, own facts | 67.5% / 35.0% | 22.5% / 27.5% |
| trits moved (each fork) / overlapping | 9–14% / 0% | 10–11% / 0% |
| task (= the union) | 2.5% / 2.5%, general loss 12.0 | 2.5% / 2.5%, general loss 1.54 |
| avg | 2.5% / 2.5%, general loss 13.5 | 17.5% / 25.0%, general loss 1.28 |
| best after heal | 12.5% / 12.5% (avg) | 20.0% / 20.0% (task) |

- **No overlap, and the merge still fails.** With trits as the only difference, the exact union
  of the two forks' trit changes recalls 2.5% of each fork's facts and raises general loss from
  1.24 to 1.54. That is worse than TIES on unconstrained forks (table 3: 15% / 37.5%). B's
  changes don't overwrite A's weights; they change the activations that A's changes rely on,
  and vice versa.
- Restricting each fork to half the trits also makes the forks learn less (67.5% / 35% vs
  97.5% / 85% in table 3).
- Adding the float deltas (norms, scales) of both forks is catastrophic (general loss 12–13.5).

### Caveats and next steps

These are tiny models with a short base run, so the fine-tunes move the weights a lot, which
is the regime where merging is known to fail. Float LLM merging works on top of strongly
pretrained bases, where fine-tuning deltas are small. Other caveats:

- Each invented name is one new token of the synthetic word-level tokenizer, unseen by the
  base as input, so its embedding row is nearly the same as every other name's (table 3).
- Recall is measured on 40 facts per fork, so one fact is 2.5 points.

The real test is the TinyStories run on the Mac with these changes:

- `--preset small` or larger, and a base trained for many more steps;
- BPE names, which share subword tokens;
- forks at a lower float `lr` and `--set tau=0.2`, with deltas measured;
- `--elect count` with three or more forks.

If facts still don't survive:

- merge with fact replay during the heal (a distillation-style heal from the forks' outputs);
- keep the merged trits but distill the floats.

## Merging through a memory instead (`phase2/memory_merge.py`)

The alternative that does merge: the forks never change the model. Each fork's facts go into a
triadic memory read after a middle layer of one frozen backbone (the design of `triadic/tofu` on
the `unlearning` branch). Every entity's facts are one write, computed against the empty memory
and stored as int32 fixed point. A fork's memory is the integer sum of its writes, the merged
memory is A + B, and merged − A equals B bit for bit. Writes are either trained (`adam`: Adam on
the rows the answer positions read) or `plain` (no training: add the answer token's
output-embedding direction to those rows). The script also measures the loss on general sentences
with each memory.

```sh
uv run --with mlx-lm python -m phase2.memory_merge --model mlx-community/SmolLM2-135M-Instruct
uv run --with mlx-lm python -m phase2.memory_merge --model tiny-random --entities 10   # mechanics
```

The pretrained run needs Hugging Face access, which the cloud session where this was written did
not have. On a randomly initialized 4-layer Llama (meaningless language, mechanics only), recall
of fork A / fork B's facts:

| facts per fork | writes | each entity alone | memory A / memory B | merged A + B | general loss: empty → merged |
|---|---|---|---|---|---|
| 40 | adam | 100% | 95.0% / 80.0% | 72.5% / 75.0% | 5.62 → 6.00 |
| 40 | plain | 100% | 90.0% / 82.5% | 70.0% / 65.0% | 5.62 → 6.61 |
| 200 | adam | 100% | 52.5% / 60.5% | 42.0% / 38.5% | 6.06 → 6.30 |
| 200 | plain | 100% | 76.5% / 69.5% | 54.0% / 56.5% | 6.06 → 6.68 |

The merge itself is exact; what it loses is the memory's capacity. The merged memory holds both
forks' facts, so it carries twice the load, and independent writes interfere more as the load
grows. The memory also raises the loss on unrelated text, because every token reads it.
