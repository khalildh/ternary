# HTM with ternary synapses

**Status: provisional** — one synthetic benchmark, 3 seeds, untuned parameters; not run on NAB. The compiled detector has now run on x86-64 Linux (2026-10-19, `htm.check_tern --compiled --steps 2000`, both `int` and `ternary` modes): bit-identical to Python, 12.9 s / 19.1 s against Python's 13.7 s / 16.0 s on a heavily loaded 4-core machine; the native ARM64 run and its timing are still to do. See [research_status.md](research_status.md).

Question: can a Hierarchical Temporal Memory (Numenta's HTM: sparse distributed
representations, a spatial pooler, a temporal memory of sequences, anomaly = what was not
predicted) be built on trits, and does it work as an online anomaly detector?

HTM fits ternary well on paper. Its synapses already behave like the project's latent-free
optimizer: a hidden permanence per synapse, "connected" once it crosses a threshold, nudged by
fixed steps. The ternary version adds what binary HTM lacks, *inhibitory* synapses.

Code: `htm/core.py` (encoder, spatial pooler, temporal memory, likelihood), `htm/series.py` (the
data), `htm/run.py` (the comparison), `examples/htm.tern` (the whole detector in tern), `htm/check_tern.py` (its bit-exact check),
`examples/htm_sp.tern` (the spatial pooler alone), `tests/test_htm.py`. This branch builds on the `anomaly-detection` branch: the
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

`uv run python -m htm.run --tag noise02` (noise sd 0.02) and `--noise 0 --tag noise0`; ± is the
sd over 3 seeds. The recall and post-change columns are for noise 0.02; the noise-0 ones are
in `runs/htm/noise0.log`.

| detector | AUROC, noise 0.02 | AUROC, noise 0 | spike | order | stuck | warp | post-change FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| zscore | 0.609 ± 0.040 | 0.649 ± 0.041 | 100% | 42% | 20% | 35% | 1% |
| ae-float | **0.981 ± 0.000** | **0.984 ± 0.001** | 32% | 48% | **88%** | **92%** | 7% |
| ae-latentfree | 0.962 ± 0.007 | 0.961 ± 0.008 | 46% | 39% | 84% | 86% | 9% |
| htm float / float, raw | 0.698 ± 0.035 | 0.615 ± 0.057 | 100% | **52%** | 31% | 30% | 2% |
| htm float / float, likelihood | 0.778 ± 0.027 | 0.685 ± 0.069 | 100% | 21% | 30% | 26% | 1% |
| htm int / int, raw | 0.630 ± 0.061 | 0.626 ± 0.074 | 100% | 37% | 34% | 48% | 2% |
| htm int / int, likelihood | 0.700 ± 0.022 | 0.671 ± 0.078 | 100% | 7% | 35% | 48% | 0% |
| htm int / ternary, raw | 0.603 ± 0.040 | 0.626 ± 0.058 | 67% | 36% | 33% | 39% | 1% |
| htm int / ternary, likelihood | 0.757 ± 0.046 | 0.714 ± 0.052 | 97% | 33% | 43% | 53% | 0% |
| htm ternary / ternary, raw | 0.619 ± 0.064 | 0.585 ± 0.067 | 67% | 34% | 19% | 22% | 1% |
| htm ternary / ternary, likelihood | 0.690 ± 0.020 | 0.639 ± 0.039 | 89% | 12% | 20% | 65% | 2% |

The temporal memory at the end of the stream (noise 0.02, means). Synapse bytes are the
permanence state only (4 B float, 1 B trit + accumulator); the index of the presynaptic cell
costs the same in every mode.

| variant | segments | synapses | connected | inhibitory | synapse bytes |
|---|---:|---:|---:|---:|---:|
| float / float | 1899 | 36,251 | 25,865 | 0 | 145 KB |
| int / int | 2649 | 58,907 | 45,509 | 0 | 59 KB |
| int / ternary | 2322 | 64,273 | 35,722 | 16,689 | 64 KB |
| ternary / ternary | 3444 | 94,157 | 50,597 | 23,224 | 94 KB |

**How stable these numbers are.** An earlier run of this same benchmark used numpy's random
generator in the HTM (before the switch to tern's counter PRNG, which makes the tern program
bit-identical). Each HTM variant's AUROC moved by up to 0.14 between the two runs. Ternary /
ternary with the likelihood at noise 0, for example, scored 0.778 then and 0.639 now. The sd
over 3 seeds understates this. **Differences between the HTM variants smaller than ~0.1 are
noise**; only the gaps to the autoencoders (≥ 0.18) and the per-kind patterns below held up in
both runs.

### What it shows

1. **Ternary HTM works.** The integer and ternary variants learn the sequences and run the whole
   stream online. Their window AUROC is 0.59–0.76, against 0.62–0.78 for float HTM: within run
   noise, on synapse state 1.5–2.5× smaller. The integer rule is a faithful stand-in for float
   permanences.
2. **Inhibitory synapses form, but they bring no measurable gain.** The ternary temporal memory
   turns about a quarter of its synapses into vetoes. The best HTM variant changes from one
   setting to the next: float with the likelihood at noise 0.02, int / ternary with the
   likelihood at noise 0. The ternary *pooler* (ternary / ternary) is lowest or near-lowest
   in AUROC in both settings, and catches 67–89% of spikes, where float and int / int HTM catch
   all of them. Its columns are more selective and less noise-tolerant: with noise 0.02, the overlap (Jaccard) of its
   winning columns from one cycle to the next is 0.90, against 0.94 for float and int.
3. **HTM loses this benchmark to the online autoencoder.** The autoencoder reaches 0.96–0.98
   window AUROC, HTM 0.59–0.78. HTM's weakness here is false bursts on *normal* data: in a
   diagnostic run (int / int, noise 0.02), the median normal window held a raw score near 0.85.
   Two causes:
   - **Noise.** Encoder jitter changes a few winning columns, and the memory misses those.
   - **No resets.** HTM relearns a repeating sequence in the context of its previous pass, so
     bursts travel through the cycle; `test_temporal_memory_learns_a_sequence` shows this on a
     clean sequence.

   Even the contextual "order" anomalies, HTM's selling point, are caught at most 52% of the
   time at 1% false positives (raw score; 7–33% by the likelihood).
4. **The two are complementary.** HTM catches 67–100% of spikes (float and int / int HTM, and
   the z-score, all of them), because a value outside the encoder's normal buckets activates
   columns nothing predicted. The autoencoders catch only 32–46% of spikes: one bad value in a window of 48
   barely moves the reconstruction error. They catch stuck and warp anomalies far better
   (84–92% against 19–65%). HTM also adapts to the change of regime with fewer false alarms
   (0–2% against 7–9%).

## HTM in tern

`examples/htm.tern` is the whole `int` / `ternary` detector, learning online at every step:

- **Encoder:** the bucket index, rounded half to even.
- **Spatial pooler:**
  - overlap is a trit-matrix product, `W @ x`, where −1 synapses subtract;
  - the k winners come from `targmax`, with a random key per column as the tie-break;
  - the accumulator rule runs as tensor ops on each winner's row.
- **Temporal memory:** synapses live in flat tensors that double when full, and segments in
  lists:
  - each segment's activity over all synapses is one `take` and two `scatter_add`s;
  - per segment, synapses are reinforced, punished, grown and deleted; segments are created
    and the least recently used one is reused.
- **Anomaly:** the raw anomaly, and the likelihood from ring buffers (`tsum`) and an `erf`
  approximation written in tern.

Only the float HTM is Python-only.

**Bit-identical to Python.** Every random choice in `htm/core.py` (the pooler's initial
synapses, which candidate cells a segment grows synapses to, tie-breaks, the false-prediction
pressure) comes from `CounterRNG`, which is tern's `rand32` counter PRNG. The draws happen in a
fixed order, and the likelihood sums in tsum's order (a left fold). So the tern program makes
the same decisions as Python, and `htm/check_tern.py` compares everything:

```
$ uv run python -m htm.check_tern --steps 150
raw anomaly identical every step: True   likelihood identical: True   final TM synapses identical: True   final SP trits identical: True
```

Over 2000 steps (seed 1), both modes are identical in every raw score, every likelihood and
every final synapse: 13,034 synapses in `int` mode, and 14,749 in `ternary` mode, 1,429 of
them inhibitory. `tests/test_htm.py` checks both modes on a small configuration (and the
spatial pooler alone, `examples/htm_sp.tern`, against `--sp-only`). In the benchmark,
`--detectors tern-ternary-ternary` runs the detector through tern instead of Python.

**Speed.** The interpreter takes ~0.25 s per step, against ~5 ms for the Python/numpy
version. Most of that is tree-walking the per-synapse learning loops. Restructuring the loops
and an integer fast path for `targmax` / `tmax` / `tmin` in the interpreter (`tern/tensor.py`:
numpy's first maximum, no nan to handle) made it 2.5× faster than the first version. The
native build should be far faster, but **the compiled program has not been run**: this
container is Linux x86, and the Apple-Silicon-only test (`test_tern_htm_compiled`) was
skipped. `tern.check` does compile it, type checker and ARM64 code generation included:
`uv run python -m htm.check_tern --compiled --steps 2000` on the Mac is the check (since run on x86-64 Linux: see the status line at the top).

## Autoencoders trained by SAM

`htm/sam_ae.py` runs the autoencoder detector (the same loop as `ae-float`: windows of 48, score, then learn from
the unflagged ones, 48-128-8-128-48) in numpy, so it runs without MLX. It trains the autoencoder with the
Self-Assembling Motif (docs/sam.md), a local learning rule with no weight transport. The same code also trains it
by backprop, feedback alignment and Kolen–Pollack, each a special case of SAM.

The learning rate was swept for each rule and optimizer on a tuning series (seed 10: 1e-3 / 3e-3 / 1e-2 for Adam,
3e-3 / 1e-2 / 3e-2 for SGD with momentum). The chosen rates were scored on the benchmark's seeds 0, 1 and 2.

| detector | window AUROC | spike | order | stuck | warp | post-change FP |
|---|---|---:|---:|---:|---:|---:|
| bp, Adam 1e-3 | **0.973 ± 0.004** | 37% | 41% | 80% | 92% | 11% |
| kp, Adam 3e-3 | 0.972 ± 0.006 | 43% | 74% | 96% | 100% | 16% |
| fa, Adam 3e-3 | 0.927 ± 0.001 | 44% | 76% | 95% | 100% | 16% |
| **sam, Adam 3e-3** | 0.886 ± 0.039 | 21% | 54% | 92% | 77% | 8% |
| kp, SGD 3e-2 | 0.949 ± 0.018 | 31% | 55% | 88% | 100% | 20% |
| bp, SGD 3e-2 | 0.937 ± 0.006 | 38% | 41% | 79% | 96% | 17% |
| fa, SGD 1e-2 | 0.766 ± 0.036 | 43% | 12% | 76% | 41% | 5% |
| **sam, SGD 3e-2** | 0.736 ± 0.184 | 15% | 24% | 29% | 33% | 5% |
| bp, trit W | 0.953 ± 0.006 | 52% | 64% | 84% | 100% | 16% |
| **sam, trit W, circuit 20× slower** | 0.777 ± 0.044 | 25% | 39% | 61% | 38% | 4% |

The `ae-float` row of the main table is the MLX version of the bp row: AdamW at 3e-3 scored 0.981 there, and this
code's bp at 3e-3 scores the same, 0.981. bp with trit W uses the trit update and no optimizer, so its row is the
same under Adam and SGD.

- **SAM beats HTM, but trails every other gradient rule.** Every float SAM detector scores above the best HTM
  (0.778). Among the rules that follow gradients, though, SAM is the weakest.
- **The cost is in learning the cross-connections.** Kolen–Pollack, which is SAM with V and V̄ fixed to the
  identity, matches backprop. On this task, having to align V and V̄ while learning costs about 0.09 AUROC.
- **SGD at SAM's tuned rate is fragile.** 3e-2 was best on the tuning series, but one evaluation seed diverged
  (± 0.184). An earlier untuned run at 1e-2 gave 0.879 ± 0.006.
- **Trit SAM only ties HTM's best.** With trit W, SAM's 0.73–0.78 is no better than HTM, and the slow circuit
  that rescued it on digits helps only a little here.

```sh
uv run python -m htm.sam_ae sweep && uv run python -m htm.sam_ae eval    # ~20 min on 4 cores (OMP_NUM_THREADS=1)
```

## Caveats and next steps

- One synthetic benchmark, 3 seeds, hand-set HTM parameters taken from Numenta's usual values
  (not tuned, for any variant). HTM's published results are on NAB, the Numenta Anomaly
  Benchmark (real streams, an earliness-weighted score); a NAB run is the obvious next test.
- The temporal-memory accumulator threshold is τ = 3 levels, and the false-prediction pressure
  probability is 0.04. Neither was swept, and they set how quickly vetoes form.
- An ensemble: HTM (or the z-score) for out-of-range spikes, the autoencoder for the rest. The
  per-kind recalls say they cover each other's misses.
- The compiled run of `examples/htm.tern` and its timing; the float HTM in tern.

## Reproduce

```sh
uv run python -m htm.run --tag noise02                 # ~15 min on 4 cores
uv run python -m htm.run --noise 0 --tag noise0
uv run python -m htm.check_tern [--sp int --tm int] [--steps 2000] [--compiled]   # the whole detector in tern
uv run python -m htm.check_tern --sp-only [--mode int]                             # the spatial pooler alone
uv run pytest -q tests/test_htm.py
```

Outputs go to `runs/htm/` (git-ignored). On Linux, MLX (for the autoencoder baselines) needs
`uv pip install mlx-cpu`; `htm/sam_ae.py` and the scoring (`anomaly/metrics.py`) don't need it.
