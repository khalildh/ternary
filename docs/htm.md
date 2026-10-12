# HTM with ternary synapses

Question: can a Hierarchical Temporal Memory (Numenta's HTM: sparse distributed
representations, a spatial pooler, a temporal memory of sequences, anomaly = what was not
predicted) be built on trits, and does it work as an online anomaly detector?

HTM fits ternary well on paper. Its synapses already behave like the project's latent-free
optimizer: a hidden permanence per synapse, "connected" once it crosses a threshold, nudged by
fixed steps. The ternary version adds what binary HTM lacks, *inhibitory* synapses.

Code: `htm/core.py` (encoder, spatial pooler, temporal memory, likelihood), `htm/series.py` (the
data), `htm/run.py` (the comparison), `htm/check_tern.py` + `examples/htm_sp.tern` (the spatial
pooler in tern), `tests/test_htm.py`. This branch builds on the `anomaly-detection` branch: the
online autoencoders of `anomaly/online.py` are the baselines.

## The three kinds of synapse

| mode | a synapse is | learning | state |
|---|---|---|---|
| `float` | a permanence in [0, 1], connected at ≥ 0.5 | ± fixed increments (classic HTM) | 4 B |
| `int` | a trit in {0, +1} plus an int accumulator | accumulator ± pressure; at ±τ the trit steps one notch and the accumulator resets (the latent-free rule) | ~1 B |
| `ternary` | a trit in {−1, 0, +1} plus an accumulator | as `int`, and a synapse can step down to −1, which *subtracts* from the overlap | ~1 B |

Where the −1 synapses come from:

- **Spatial pooler.** A winning column's synapses to *inactive* input bits keep losing pressure
  and step past 0 to −1. The column learns what must be absent for it to win.
- **Temporal memory.** Only from false predictions. When a segment predicted a column that
  did not become active, its synapses to the cells that caused the prediction are pushed toward
  −1: a veto, "in this context, don't predict this". Decay from mere inactivity stops at 0, or
  deletes the synapse. The pressure is applied with probability 0.04 per event, the integer
  equivalent of the classic decrement 0.004 against the step 0.1.

`tests/test_htm.py` checks both: the pooler's rule step by step, and that inhibitory synapses
appear in the ternary temporal memory and never in `int`.

Fixed settings: the scalar encoder has 170 bits, 41 active (130 buckets over [−0.25, 1.25],
Numenta's resolution guideline). The pooler has 1024 columns, 20 winners, an 80% potential
pool and no boosting. The temporal memory has 8 cells per column, activation threshold 13,
matching threshold 10, 20 new synapses at most per step, at most 32 synapses per segment and
32 segments per cell.

## The data (`htm/series.py`)

A scalar series made of 24-step motifs: A (sine), B (ramp and hold), C (triangle). They play in
a fixed cyclic grammar, A B A C, so the motif after an A depends on the one *before* it: the
series needs higher-order sequence memory. At step 12,000 the grammar becomes A C D B (with
D a square wave): a new normal, not an anomaly. Each value gets Gaussian noise (sd 0.02, or 0).
20,000 steps, of which the first 3,000 are burn-in. An anomaly replaces one motif about every 22
motifs, about 25 events per series, 3 seeds:

| kind | what changes | visible without context? |
|---|---|---|
| spike | one step jumps to 1.4 (normal range [0, 1]) | yes |
| order | a valid motif in the wrong place (in-range values) | no |
| stuck | the value freezes for a motif | no (in range) |
| warp | the expected motif played twice as fast | partly |

**Detectors.** All run online from step 0 and learn as they go.

- `zscore`: the distance from the rolling mean, in rolling standard deviations (500 steps).
- `ae-float` / `ae-latentfree`: `anomaly/online.py`'s self-training autoencoder on windows of
  the last 48 values. `ae-latentfree` is the ternary autoencoder with an fp32 bottleneck.
- `htm-<pooler>-<memory>`: HTM with the given synapse kinds, scored by the raw anomaly (the
  fraction of active columns that were not predicted) or by the anomaly likelihood (how unusual
  the 10-step mean raw score is against its own last 1000 values).

**Metrics.** After burn-in, the series is cut into windows of two motifs. An anomaly window is
the anomalous motif plus the next one; normal windows are two motifs of normal steps only, and a
window scores its maximum. "Window AUROC" compares anomaly windows against normal windows.
"Recall@1%" counts the anomaly windows above the threshold that flags 1% of normal steps.
"Post-change FP" is the share of the 1000 normal steps after the change of regime that cross
that threshold.

## Results

`uv run python -m htm.run --tag noise02` (noise sd 0.02) and `--noise 0 --tag noise0`; ± is the sd over seeds.

| detector | AUROC, noise 0.02 | AUROC, noise 0 | spike | order | stuck | warp | post-change FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| zscore | 0.609 ± 0.040 | 0.649 ± 0.041 | 100% | 42% | 20% | 35% | 1% |
| ae-float | **0.981 ± 0.000** | **0.984 ± 0.001** | 32% | 48% | **88%** | **92%** | 7% |
| ae-latentfree | 0.962 ± 0.007 | 0.961 ± 0.008 | 46% | 39% | 84% | 86% | 9% |
| htm float / float, raw | 0.685 ± 0.056 | 0.627 ± 0.005 | 100% | 52% | 26% | 46% | 1% |
| htm float / float, likelihood | 0.712 ± 0.003 | 0.703 ± 0.021 | 100% | 10% | 15% | 24% | 1% |
| htm int / int, raw | 0.626 ± 0.024 | 0.597 ± 0.032 | 100% | **55%** | 27% | 24% | 2% |
| htm int / int, likelihood | 0.706 ± 0.028 | 0.701 ± 0.058 | 94% | 7% | 32% | 26% | 0% |
| htm int / ternary, raw | 0.632 ± 0.062 | 0.601 ± 0.049 | 100% | 50% | 31% | 44% | 2% |
| htm int / ternary, likelihood | 0.701 ± 0.025 | 0.730 ± 0.061 | 94% | 3% | 32% | 29% | 0% |
| htm ternary / ternary, raw | 0.625 ± 0.035 | 0.635 ± 0.036 | 100% | **55%** | 32% | 38% | 2% |
| htm ternary / ternary, likelihood | 0.698 ± 0.044 | 0.778 ± 0.028 | 86% | 17% | 27% | 65% | 0% |

The recall columns are for noise 0.02. The noise-0 recalls are in `runs/htm/noise0.log`.

The temporal memory at the end of the stream (noise 0.02, means). Synapse bytes are the
permanence state only (4 B float, 1 B trit + accumulator); the index of the presynaptic cell
costs the same in every mode.

| variant | segments | synapses | connected | inhibitory | synapse bytes |
|---|---:|---:|---:|---:|---:|
| float / float | 1982 | 38,413 | 27,751 | 0 | 154 KB |
| int / int | 2543 | 55,457 | 42,104 | 0 | 55 KB |
| int / ternary | 2332 | 64,527 | 35,396 | 16,823 | 65 KB |
| ternary / ternary | 3299 | 91,178 | 49,576 | 23,327 | 91 KB |

### What it shows

1. **Ternary HTM works.** Every integer and ternary variant learns the sequences and runs the
   whole stream online. Its window AUROC is within seed noise of float HTM (0.60–0.78 against
   0.63–0.71), on synapse state 1.7–2.8× smaller. The integer rule is a faithful stand-in for
   float permanences.
2. **Inhibitory synapses form, but they are not a clear win.** The ternary temporal memory
   turns about a quarter of its synapses into vetoes, and the ternary pooler's columns get more
   selective. At noise 0, ternary / ternary with the likelihood is the best HTM (0.778 ± 0.028
   against 0.703 ± 0.021 for float), at the cost of spike recall: 67–86% against 100%. At noise
   0.02 there is no difference. The ternary pooler is also less noise-tolerant: with noise
   0.02, the overlap (Jaccard) of its winning columns from one cycle to the next is 0.90,
   against 0.94 for float and int. That is the price of columns that can be vetoed.
3. **HTM loses this benchmark to the online autoencoder.** The autoencoder reaches 0.96–0.98
   window AUROC, HTM 0.6–0.78. HTM's weakness here is false bursts on *normal* data: the median
   normal window held a raw score near 0.85 in a diagnostic run (int / int, noise 0.02). Two causes:
   - **Noise.** Encoder jitter changes a few winning columns, and the memory misses those.
   - **No resets.** HTM relearns a repeating sequence in the context of its previous pass, so
     bursts travel through the cycle; `test_temporal_memory_learns_a_sequence` shows this on a
     clean sequence.

   Even the contextual "order" anomalies, HTM's selling point, are caught at most 55% of the
   time at 1% false positives (by the raw score; the likelihood catches 3–17%).
4. **The two are complementary.** HTM (and the z-score) catch every spike, because a value
   outside the encoder's normal buckets activates columns nothing predicted. The autoencoders
   catch only 32–46% of spikes: one bad value in a window of 48 barely moves the reconstruction
   error. They catch stuck and warp anomalies far better (84–92% against 15–65%). HTM also
   adapts to the change of regime with fewer false alarms (0–2% against 7–10%).

## The spatial pooler in tern

`examples/htm_sp.tern` is the `int` / `ternary` spatial pooler with learning, integer only:

- overlap is a trit-matrix product, `W @ x` (−1 synapses subtract);
- the k winners come from `targmax` with a fixed priority as the tie-break;
- the accumulator rule is tensor ops on each winner's row: `acc += pot * (6x − 1)`, then step,
  reset or saturate.

`htm/check_tern.py` runs it from the Python pooler's initial state on the same inputs:

```
$ uv run python -m htm.check_tern            # ternary, 1024 columns, k = 20, 500 steps
winners identical every step: True   final trits identical: True   accumulators identical: True
final synapses: 68058 connected (+1), 5852 inhibitory (-1)
```

The same holds for `--mode int`, and the tests check both on small poolers. The interpreter is slow
here: 43 s for 500 steps, against 0.2 s for numpy, partly because the background runs were
sharing the CPU. **The compiled run (`--compiled`, and the Apple-Silicon-only test) has not
been run**: the container is Linux x86. The temporal memory is Python only. Its segments grow
and die, which needs a different data layout before it can move to tern.

## Caveats and next steps

- One synthetic benchmark, 3 seeds, hand-set HTM parameters taken from Numenta's usual values
  (not tuned, for any variant). HTM's published results are on NAB, the Numenta Anomaly
  Benchmark (real streams, an earliness-weighted score); a NAB run is the obvious next test.
- The temporal-memory accumulator threshold is τ = 3 levels, and the false-prediction pressure
  probability is 0.04. Neither was swept, and they set how quickly vetoes form.
- An ensemble: HTM (or the z-score) for out-of-range spikes, the autoencoder for the rest. The
  per-kind recalls say they cover each other's misses.
- The temporal memory in tern, and the compiled timing of the pooler.

## Reproduce

```sh
uv run python -m htm.run --tag noise02                 # ~15 min on 4 cores
uv run python -m htm.run --noise 0 --tag noise0
uv run python -m htm.check_tern [--mode int] [--compiled]
uv run pytest -q tests/test_htm.py
```

Outputs go to `runs/htm/` (git-ignored). On Linux, MLX (for the autoencoder baselines) needs
`uv pip install mlx-cpu`.
