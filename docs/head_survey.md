# Head survey: which attention heads could be decompiled

`lens/head_survey.py` measures every attention head of a trained integer model over a sample of real text and sorts
the heads into the decompilation strategies of
[wire_transformer_programs.md](wire_transformer_programs.md#soft-attention-decompiling-it-exactly) (harden / fixed
blend / function of the inputs / transcription). Those strategies are exact on toy tasks because every input can be
enumerated. A real model has a 32768-token vocabulary and 1024-token windows, so this survey is statistical: it says
how often a head behaves like a rule, a blend or a small content table on sampled text. It does not prove anything
on all inputs. Use it to find the candidate heads, then check each candidate on its own.

The attention probabilities are exact. For an integer hybrid checkpoint they come from the numpy reference forward
(`tern/intref_hybrid.py`, the integers the tern trainer and decoder compute, without the LM head; a test checks them
against `lens/inspector.py`'s `trace_hybrid`). For an integer transformer `.npz` they come from `inspector.trace_int`.

## The command

On the Mac, from the repository root, for the trained hybrid (d768, 12 layers, 8 heads, context 1024) on the mixed
corpus's held-out text:

```sh
uv run python -m lens.head_survey --model runs/mix-d768-l12-v3-decay100m/step_268556 --data data/mix \
    --seqs 256 --out runs/mix-d768-l12-v3-decay100m/head_survey.json
```

This writes `head_survey.json` (every number) and `head_survey.md` (the tables) next to the run. Options:

- `--seqs N`: windows measured (default 256).
- `--seq-len T`: tokens per window (default the model's context, 1024).
- `--split valid`: reads `DATA/valid.bin`; `--data` may also be any uint16 token file.
- `--cal K`: calibration windows, disjoint from the measured ones (default max(4, min(32, N/8))).
- `--min-query 1`: first query position measured.
- `--seed 0`: window starts (random, sorted).
- `--tokenizer`: default the run's `tokenizer.json` (`RUN/` or next to the checkpoint), else `DATA/tokenizer.json`.
- `--thr NAME=VALUE`: overrides a threshold (below).

Windows start at random positions of the token file, with no BOS, as the trainer draws them. So position 0 is an
arbitrary token, and a "sink" here means the first position of the window.

**Cost**, measured on a random d768 L12 H8 F80 V32768 checkpoint with 1024-token windows, on this repository's x86
container (4 shared cores, numpy + OpenBLAS):

- about 24 s per window: 12 s forward (the integer softmax and the cube) and 12 s analysis;
- 35 s to start: load, plus 2 calibration windows and the token-class fit;
- peak memory 2.2 GB, of which the parameters as int64 are 1.4 GB.

256 windows therefore take about 1.7 h there. An M-series Mac should be faster: an estimate, not a measurement, is
1 to 1.5 h for 256 windows. `--seqs 64` gives a first look in about a quarter of that, with every rate
within a few points: 64 windows are 65k queries per head. Cost is linear in the number of windows and about
quadratic in `--seq-len`. The machine is shared, so cap the run: `perl -e 'alarm 10800; exec @ARGV' uv run ...`.

## What is measured (per layer and head)

All statistics are over the queries q >= `min_query` of every measured window. A query's distribution is p(q, ·)
over the keys 0..q.

| field | meaning |
|---|---|
| `eff` | exp(entropy) of each query's distribution: mean, `exp_mean_entropy`, median / p10 / p90 read from a quarter-octave histogram (`hist`, bins 2^(i/4)) |
| `n90` | the fewest positions holding 90% of the mass: mean, percentiles, histogram |
| `top_mass`, `sharp90`, `sharp99` | mean top probability; share of queries whose top position has >= 0.9 / >= 0.99 of the mass (would harden nearly / exactly) |
| `sink_share` | mean probability on position 0 |
| `rules.R.fid` | share of queries where rule R's position has the row's largest probability (ties count: integer probabilities tie) |
| `rules.R.mass` | mean probability on rule R's position |
| `rules.R.coverage`, `fid_def` | share of queries where R has its own position, and the fidelity over those queries (elsewhere R falls back to position 0) |
| `positional` | `1 - tv` of the best fixed blend by distance (below); `tv_offset`, `tv_offset_sink` for each blend |
| `classes` | key-token classes a blend x class model needs to reach `class_tv` (an estimate, below); `tv` at C = 2, 4, 8, 16 |
| `token_set` | key tokens the head's mass concentrates on: members (id, decoded piece, share of mass, lift), size, coverage, base share, lift |
| `rule_set` | the calibration's token set, the one the `set` rule uses |

The rules, each choosing one key per query:

- `sink`: position 0.
- `prev`: q - 1.
- `self`: q.
- `offset-k`: q - k, for the k in 2..`max_offset` whose position is the argmax on the most queries, measured on
  queries q >= k. (Choosing the k with the best share instead let a k near T win on its one or two queries: a sink
  head came out as `offset-63` with fidelity 1 on 64-token windows, docs/tfs_lens.md.)
- `same`: the most recent earlier occurrence of the query's token.
- `induction`: the position after `same`'s position.
- `set`: the most recent key at or before q whose token is in the head's token set (a delimiter head).

`same`, `induction` and `set` fall back to position 0 when they have no position.

**Token set.** For each token t, lift(t) = (head mass on keys with token t + 1) / (Z u(t) + 1). u(t) is what a
head attending uniformly over the past would put on those keys, and Z = total mass / total u. Key 0 is left out:
the sink is its own rule. The set is the fewest tokens of lift >= `set_min_lift`, taken by mass, that hold
`set_cov` of the mass, with at most `set_max` tokens. The Markdown table shows the set only when it reaches
`set_cov`.

**Positional vs content.** A fixed blend gives each offset o = q - k a weight f(o), renormalized over the offsets
that query has. f is fitted for the largest likelihood on the calibration windows (`fit_blend`; a head that attends
uniformly over the past gets f = 1). Two blends are fitted:

- "offset": f over all keys;
- "offset+sink": f over the keys >= 1, plus a constant share s0 on position 0.

tv is the mean total variation, 1/2 Σ_k |p(q, k) - model(q, k)|, over the measured queries. A head with tv <= 0.1
is a fixed-blend candidate: decompile it by writing out its weights by distance.

**Token classes** (an estimate, labelled as one). Each blend is multiplied by a weight per class of key token, and
renormalized. The classes come from a weighted 1-D k-means of the calibration's log lifts into C = 2, 4, 8 or 16
classes, and a class's weight is exp(its centroid). `classes` is the smallest C whose tv is <= `class_tv`; it is 1
when a blend alone is that close. This model sees only preferences of the key side that do not depend on the
query. Query-dependent heads (`same`, `induction`, matching the query's content) are handled by the rules, or stay
opaque here.

## Classification

| category | condition (in order) | decompile by |
|---|---|---|
| `rule` | best rule's fid >= `rule_fid` (0.9) and its mass >= `hard_mass` (0.7) | harden: the rule |
| `fixed-blend` | positional >= `positional` (0.9) | the blend's weights by distance (and s0) |
| `content` | some C <= 16 reaches tv <= `class_tv` (0.1) | a function of the key classes (and position) |
| `opaque` | otherwise | transcription (the integer softmax itself) |

`max_offset` = 64, `set_cov` = 0.8, `set_max` = 16 and `set_min_lift` = 2 shape the detectors. All of them can be
changed with `--thr NAME=VALUE`.

The summary gives the count per category, the counts by layer, and the count of each rule among the `rule` heads.

A head whose argmax follows a rule but whose mass on that position is below `hard_mass` falls through to the next
category: hardening it would change its output. Example: uniform attention over the last 8 positions ties every key
in the window, so it has prev fidelity 1 with mass 1/8, and it is classified as a fixed blend. The per-head
`best_rule` / `best_fid` / `best_mass` still record such a head's rule.

## Reading the report

`head_survey.md` has three tables: the category counts, the categories per layer, and one row per head:

| L | H | label | eff | n90 | sharp .9/.99 | sink | best rule | fid / mass | positional | classes (tv@16) | token set |
|---|---|---|---|---|---|---|---|---|---|---|---|

- `label`: `rule:prev`, `rule:offset-3`, `rule:induction`, `rule:set`, `fixed-blend`, `content:4`, `opaque`.
- `eff`: mean (median) of the effective number of positions.
- `classes`: `>16` when no tried C reached `class_tv`; the tv at C = 16 shows how far off it is.
- `token set`: shown only when it reaches `set_cov`.

What to look at:

- `sharp99` near 1 with a rule of fid ~1: the head hardens exactly. Its code is one line, for example
  `k = q - 1` or "the position after the last occurrence of tok[q]".
- High `positional` with a small `eff`: a short fixed window, cheap to write out. High `positional` with a large
  `eff`: an averaging head, such as a running mean over the past.
- `rule:set` and `token_set`: a delimiter head. Check that the decoded members make sense (newlines, punctuation,
  chat markers).
- `opaque` with a large tv@16: the head reads the query's content, or many key features at once. Transcription is
  its exact description. Most heads of a model at this scale are expected to fall here, which is the "does this
  scale?" limit of the toy decompiler made quantitative.

The tests (`tests/test_head_survey.py`) plant heads with known behavior in a fake two-layer model (sink, previous
token, self, offset 3, induction on repeated segments, uniform over the last 8, a {5, 6} delimiter head, an 8:1
token-class head, uniform and random-softmax heads) and check that every detector and the classifier recover them.
They also check the exactness of the hybrid's probabilities against the inspector's trace, and run the CLI end to
end on a tiny random hybrid and an integer transformer.
