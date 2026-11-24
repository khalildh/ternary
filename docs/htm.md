# HTM with ternary synapses

**Status: provisional** — one synthetic benchmark, 3 seeds, untuned parameters (the e-means section: 5–15 seeds and a sweep of the pooler constants); NAB run once (seed 0), where this HTM scores near NAB's random baseline. The compiled detector has now run on x86-64 Linux (2026-10-19, `htm.check_tern --compiled --steps 2000`, both `int` and `ternary` modes): bit-identical to Python, 12.9 s / 19.1 s against Python's 13.7 s / 16.0 s on a heavily loaded 4-core machine; the native ARM64 run and its timing are still to do. See [research_status.md](research_status.md).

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

## e-means: the pooler as online k-means

Question: e-means (Meta, 2026; [e-means.github.io](https://e-means.github.io), FAISS `faiss.contrib.e_means`)
replaces Lloyd's k-means update with an exponential moving average on mini-batches and sets its two
hyperparameters by scaling laws instead of tuning. The spatial pooler is a cousin of online k-means.
Does an e-means-style learning rule improve it?

**The rule.** Each cluster j keeps a sum S_j and a count N_j. For a mini-batch with s_j / n_j the sum
and count of the points assigned to j, *every* cluster is updated:
S_j ← (1−α)S_j + α s_j, N_j ← (1−α)N_j + α n_j, centroid c_j = S_j / N_j. The batch size and initial
step come from laws fitted over (n points, k clusters, T epochs):
B = 0.035 k^0.13 n^0.88 T^0.81 and α0 = min(0.824 k^−0.46 B^0.90 n^−0.45 T^−0.11, 1), with α
cosine-annealed from α0 to α0/10. Dead clusters (< 10 points) are revived by splitting a large one.
e-means reports matching 25 epochs of Lloyd in 1.6–2.4 epochs.

**The mapping onto the pooler** (`SpatialPooler(learn="emeans")` in `htm/core.py`):

| k-means | spatial pooler |
|---|---|
| cluster, centroid | column; its centroid over the 170 input bits = how often each bit is on when the column wins (S / N) |
| assignment | the k = 20 winners; every winner counts the input, so each step makes 20 assignments |
| Hebbian ± permanence steps | the EMA: a winner's centroid moves by α n_j / N_j toward its inputs; a loser's stays put (S and N decay together) |
| connected synapse | centroid ≥ 1/2 (the existing threshold); ternary −1 where it is < 1/8 |
| n, k, T | n = the stream length (20,000) or a window (2,000), k = 1024 columns, T = 1 (one pass) |
| dead-cluster split | boosting is the pooler's balance mechanism (option `boost`) |

With n = 20,000, k = 1024 the law gives **B = 525, α0 = 0.111**; for a per-step EMA (B = 1) it gives
α = 3.9·10⁻⁴, which is an effective step of α / N ≈ 0.02 per win for a column winning its share 20/1024
of the time. The classic float rule's +0.05 / −0.01 is the same order. The integer and ternary
poolers keep S (per synapse) and N (per column) as integers in units of 2^−28, and α is the nearest
power of two (B = 525: 2^−3; B = 1: 2^−11). Every multiply is a rounding shift (`rshr`), so the rule is
exact integer arithmetic. A trit is +1 where 2S ≥ N and −1 (ternary) where 8S < N, with no division.

What doesn't carry over:

- **The data aren't static.** The laws are fitted for epochs over a fixed set; a stream is one pass,
  and it changes (here, a new grammar at step 12,000). Annealing α toward α0/10 assumes training
  ends, while an online detector has to keep adapting. Both n = stream and n = 2,000 were tried.
- **Multiple winners.** k-means assigns a point to one cluster; the pooler gives it to 20. The update
  is applied per winner and n counts steps, not the 20 n assignments.
- **The asymmetric Hebbian rule isn't an EMA.** +0.05 on / −0.01 off connects a bit that is on in
  more than 1/6 of the column's wins, and permanences saturate at 0 and 1. The EMA estimates the
  frequency itself, and connects at 1/2.
- **Dead columns are harmless here.** Only 65–175 of the 1024 columns ever win: the scalar encoder
  has 130 buckets, so there are few distinct inputs. Splitting busy columns would duplicate their
  codes, which hurts the temporal memory. Boosting is the pooler's own balance mechanism and was
  tried instead.
- **State.** S needs a wide integer per synapse (int32 range) where the latent-free rule needs a trit
  and an int8: 4 B instead of 1 B per synapse.

**Benchmark.** `scripts/research_htm_emeans/grid.py`: htm/run.py's series (noise 0.02, 20,000 steps).
Each pooler runs with a temporal memory of the same kind. The grid includes the current pooler and a
sweep of its constants. Float: inc / dec ×2, ×½, and ratios 2:1 and 1:1 (1:1 connects at 1/2, like
the EMA). Integer: τ = 5 and 20 (faster or slower), and DEC = 2 or 5 (the 1/6 frequency threshold
moved to 2/7 or 1/2). The e-means variants are (a) the per-step EMA with the law's α (n = stream or
n = 2,000), (b) the mini-batch EMA with the law's B and α (`batch=auto`; float also with cosine
annealing), and (c) boosting (strength 0.05 on exp(−β(duty/target − 1)) over a 1000-step duty cycle),
with and without e-means. Churn is 1 − the mean Jaccard overlap of every bucket's winning columns
between probes 500 steps apart, measured without learning. Entropy is the column usage over 1000-step
windows, divided by log 1024. ± is a 95% t-interval over seeds; Δ is paired, the same seeds against
that mode's current pooler.

The whole grid, 5 seeds (0–4):

| pooler | AUROC, likelihood | Δ | AUROC, raw | Δ | churn, steps 3k–12k | churn, 12k–14k | usage entropy | SP s / 1k steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float (current) | 0.755 ± 0.074 |  | 0.692 ± 0.072 |  | 2.0% | 2.5% | 0.557 | 0.19 |
| float, e-means per step | 0.717 ± 0.038 | −0.038 ± 0.105 | 0.606 ± 0.049 | −0.085 ± 0.097 | 1.2% | 2.9% | 0.635 | 0.63 |
| float, e-means per step, n = 2000 | 0.691 ± 0.047 | −0.064 ± 0.098 | 0.615 ± 0.051 | −0.077 ± 0.088 | 1.9% | 4.9% | 0.633 | 0.62 |
| float, e-means batch | 0.761 ± 0.068 | +0.006 ± 0.098 | 0.622 ± 0.031 | −0.070 ± 0.079 | 1.4% | 1.3% | 0.701 | 0.19 |
| float, e-means batch, annealed | 0.733 ± 0.087 | −0.022 ± 0.126 | 0.601 ± 0.055 | −0.091 ± 0.124 | 1.4% | 0.8% | 0.701 | 0.17 |
| float, boost | 0.661 ± 0.035 | −0.094 ± 0.095 | 0.536 ± 0.010 | −0.155 ± 0.073 | 9.9% | 9.3% | 0.723 | 0.23 |
| float, e-means per step + boost | 0.717 ± 0.079 | −0.037 ± 0.098 | 0.524 ± 0.005 | −0.168 ± 0.072 | 7.5% | 7.9% | 0.754 | 0.67 |
| float, inc 0.1 / dec 0.02 | 0.737 ± 0.057 | −0.018 ± 0.117 | 0.647 ± 0.073 | −0.045 ± 0.084 | 4.7% | 5.6% | 0.575 | 0.19 |
| float, inc 0.025 / dec 0.005 | 0.677 ± 0.049 | −0.078 ± 0.099 | 0.645 ± 0.076 | −0.047 ± 0.039 | 1.4% | 1.7% | 0.566 | 0.17 |
| float, inc 0.05 / dec 0.025 | 0.723 ± 0.045 | −0.031 ± 0.099 | 0.608 ± 0.051 | −0.083 ± 0.071 | 3.4% | 4.8% | 0.609 | 0.17 |
| float, inc 0.05 / dec 0.05 | 0.711 ± 0.041 | −0.044 ± 0.066 | 0.651 ± 0.095 | −0.041 ± 0.130 | 3.5% | 8.0% | 0.637 | 0.17 |
| int (current) | 0.708 ± 0.045 |  | 0.654 ± 0.071 |  | 7.0% | 8.6% | 0.590 | 0.20 |
| int, e-means per step | 0.674 ± 0.050 | −0.034 ± 0.019 | 0.647 ± 0.043 | −0.007 ± 0.082 | 1.9% | 10.6% | 0.688 | 0.68 |
| int, e-means per step, n = 2000 | 0.584 ± 0.078 | −0.124 ± 0.095 | 0.540 ± 0.017 | −0.113 ± 0.083 | 16.7% | 3.9% | 0.771 | 0.68 |
| int, e-means batch | **0.782 ± 0.042** | +0.074 ± 0.078 | 0.633 ± 0.022 | −0.020 ± 0.058 | 1.5% | 1.5% | 0.704 | 0.18 |
| int, boost | 0.679 ± 0.063 | −0.028 ± 0.063 | 0.561 ± 0.014 | −0.093 ± 0.064 | 11.5% | 11.2% | 0.729 | 0.33 |
| int, e-means per step + boost | 0.655 ± 0.028 | −0.052 ± 0.058 | 0.519 ± 0.018 | −0.134 ± 0.075 | 8.8% | 19.9% | 0.801 | 1.47 |
| int, τ = 5 | 0.699 ± 0.038 | −0.009 ± 0.037 | 0.641 ± 0.050 | −0.012 ± 0.037 | 13.1% | 17.8% | 0.600 | 0.45 |
| int, τ = 20 | 0.718 ± 0.034 | +0.010 ± 0.070 | 0.684 ± 0.067 | +0.031 ± 0.028 | 2.3% | 3.3% | 0.576 | 0.36 |
| int, DEC = 2 | 0.706 ± 0.033 | −0.001 ± 0.053 | 0.621 ± 0.088 | −0.033 ± 0.093 | 8.8% | 12.9% | 0.613 | 0.35 |
| int, DEC = 5 | 0.682 ± 0.022 | −0.026 ± 0.051 | 0.619 ± 0.045 | −0.034 ± 0.049 | 14.5% | 19.4% | 0.649 | 0.36 |
| ternary (current) | 0.696 ± 0.070 |  | 0.653 ± 0.108 |  | 5.2% | 6.7% | 0.628 | 0.31 |
| ternary, e-means per step | 0.640 ± 0.065 | −0.057 ± 0.109 | 0.618 ± 0.043 | −0.035 ± 0.092 | 3.4% | 12.6% | 0.707 | 1.25 |
| ternary, e-means per step, n = 2000 | 0.608 ± 0.060 | −0.088 ± 0.091 | 0.548 ± 0.021 | −0.105 ± 0.109 | 17.5% | 3.5% | 0.793 | 1.24 |
| ternary, e-means batch | 0.735 ± 0.065 | +0.038 ± 0.097 | 0.606 ± 0.051 | −0.047 ± 0.146 | 2.0% | 1.1% | 0.712 | 0.26 |
| ternary, boost | 0.650 ± 0.056 | −0.046 ± 0.104 | 0.515 ± 0.026 | −0.137 ± 0.129 | 10.2% | 8.2% | 0.754 | 0.36 |
| ternary, e-means per step + boost | 0.644 ± 0.057 | −0.052 ± 0.109 | 0.502 ± 0.019 | −0.151 ± 0.127 | 9.0% | 18.4% | 0.811 | 1.35 |
| ternary, τ = 5 | 0.659 ± 0.072 | −0.037 ± 0.074 | 0.625 ± 0.070 | −0.028 ± 0.129 | 9.4% | 16.5% | 0.652 | 0.36 |
| ternary, τ = 20 | 0.715 ± 0.081 | +0.019 ± 0.118 | 0.618 ± 0.071 | −0.035 ± 0.109 | 2.3% | 4.2% | 0.611 | 0.38 |
| ternary, DEC = 2 | 0.715 ± 0.087 | +0.019 ± 0.078 | 0.664 ± 0.055 | +0.011 ± 0.141 | 6.3% | 11.7% | 0.674 | 0.35 |
| ternary, DEC = 5 | 0.670 ± 0.071 | −0.026 ± 0.122 | 0.589 ± 0.075 | −0.064 ± 0.177 | 11.1% | 12.1% | 0.723 | 0.35 |

The finalists, 10 more seeds (5–14, `grid.py more`), pooled with seeds 0–4 (15 seeds; the last row
has seeds 5–14 only). B = 64 takes the law's α for that batch, 2^−6:

| pooler | AUROC, likelihood | Δ | AUROC, raw | Δ | churn, 3k–12k | churn, 12k–14k |
|---|---:|---:|---:|---:|---:|---:|
| float (current) | 0.721 ± 0.027 |  | 0.668 ± 0.025 |  | 1.8% | 2.4% |
| float, e-means batch | 0.755 ± 0.025 | +0.034 ± 0.030 | 0.611 ± 0.020 | **−0.057 ± 0.032** | 1.3% | 1.3% |
| int (current) | 0.693 ± 0.032 |  | 0.637 ± 0.026 |  | 7.1% | 8.3% |
| int, τ = 20 (the sweep's best) | 0.687 ± 0.025 | −0.006 ± 0.031 | 0.637 ± 0.026 | −0.001 ± 0.027 | 2.0% | 3.1% |
| int, e-means batch | **0.757 ± 0.028** | **+0.064 ± 0.031** | 0.629 ± 0.019 | −0.008 ± 0.025 | 1.4% | 1.5% |
| int, e-means batch B = 64 | 0.743 ± 0.050 | +0.057 ± 0.056 | 0.648 ± 0.064 | +0.018 ± 0.044 | 1.1% | 1.7% |
| ternary (current) | 0.675 ± 0.031 |  | 0.613 ± 0.038 |  | 5.1% | 6.4% |
| ternary, e-means batch | 0.739 ± 0.027 | **+0.064 ± 0.025** | 0.618 ± 0.022 | +0.004 ± 0.043 | 1.9% | 1.3% |

Recall at 1% false positives by the likelihood, mean over the 15 seeds (spike / order / stuck / warp,
post-change FP):

| pooler | spike | order | stuck | warp | post-change FP |
|---|---:|---:|---:|---:|---:|
| float (current) | 99% | 15% | 14% | 40% | 1% |
| float, e-means batch | 77% | 28% | 46% | 73% | 6% |
| int (current) | 95% | 6% | 27% | 50% | 1% |
| int, e-means batch | 79% | 28% | 39% | 80% | 6% |
| ternary (current) | 91% | 15% | 22% | 61% | 1% |
| ternary, e-means batch | 70% | 25% | 48% | 67% | 6% |

By the raw score, the e-means batch pooler's recall at 1% is 0%. That comes from ties, not from
missed events: its raw anomaly is exactly 1.0 (every active column bursts) on 1.4% of normal steps,
against 0.5% for the current pooler (int, seed 0). So the 1% threshold is 1.0, and nothing exceeds it.
These full bursts are not tied to the batch updates. They are as frequent right after an update as
between updates. The mean raw score on normal steps is higher too, 0.090 against 0.064.

**NAB** (`htm/nab.py`; NAB's data and labels fetched from github.com/numenta/NAB into `data/nab/`,
9.6 MB). There are 58 streams, each with a fresh HTM; seed 0. The scorer is a reimplementation of
NAB's. On Numenta's own published detector outputs (`results/numenta/`) it gives 69.3 / 62.4 / 73.8
(standard / low FP / low FN), against NAB's published 70.5 / 62.6 / 75.2, so it is close but not exact.
This HTM is far weaker on NAB than Numenta's: it has no time-of-day encoding, a plain scalar encoder,
and an untuned likelihood. It scores at the level of NAB's random detector, and e-means doesn't change
that:

| pooler (likelihood) | standard | reward low FP | reward low FN | detector s (58 streams) |
|---|---:|---:|---:|---:|
| int (current) | 9.4 | 0.0 | 18.3 | 2315 |
| int, e-means batch | 5.8 | 0.0 | 13.9 | 2212 |
| float (current) | 3.9 | 0.0 | 15.0 | 1481 |
| float, e-means batch | 4.1 | 0.0 | 14.0 | 1251 |

(raw score: 0–8 everywhere). One seed. These differences are noise around a detector that NAB
doesn't reward.

**Runtime.** The mini-batch rule costs what the current pooler costs: 0.2–0.3 s per 1000 steps. Most
steps only add the winners' inputs to the batch sums. The per-step EMA decays every column's S at every
step, which is 3× slower (0.6–1.3 s). Boosting with e-means is slower still. The temporal memory
dominates the detector either way, at 90–250 s per 20,000 steps. The timings are noisy: other jobs
loaded the machine to 15–20.

### Verdict

- **The mini-batch e-means rule helps, by the likelihood: +0.06 window AUROC for the integer and
  ternary poolers** (+0.064 ± 0.031 and +0.064 ± 0.025, paired, 15 seeds). For float the gain is
  +0.034 ± 0.030. It makes the integer pooler the best HTM on this benchmark (0.757, against 0.721 for
  float HTM). No inc / dec / τ setting of the current rule came close: the integer sweep's best,
  τ = 20, is +0.010 on 5 seeds and −0.006 on 15. So a principled schedule beat tuning here. This
  is under the docs' own caveat that HTM differences under ~0.1 have moved between runs. The gain
  holds over 15 seeds, and B = 64 gives the same gain as the law's B = 525.
- **It is a trade, not a free win.** The raw score doesn't improve (int / ternary ±0.01, float −0.057).
  Spikes are caught less often (70–79% against 91–99%), and false alarms after the change of regime
  go from 1% to 6%. What it gains is in the contextual kinds: order 6–15% → 25–28%, stuck 14–27% →
  39–48%, warp 40–61% → 67–80%.
- **The pooler settles, which is the part of e-means that carries over.** The current integer pooler
  never stops changing its code book (7% churn per 500 steps through the whole first regime; ternary
  5%). With the mini-batch rule churn is 1.4–2%, and it re-settles after the change of regime at
  1.5% where the current pooler churns at 8%. The float pooler was already stable (2%).
- **What doesn't help:** the per-step EMA with the law's α (−0.03 to −0.06; it settles, but
  relearns hard after the change), the window law n = 2,000 (α too large: 17% churn, −0.09 to −0.12),
  cosine annealing (no gain on a stream), and boosting in any form (−0.03 to −0.17). Boosting keeps the
  code book churning at 8–12% and the temporal memory never catches up. Why batching matters more
  than the step size is not settled. At the law's α, per-step and batch updates differ by about 2× in
  the effective step per win, and the sweep's τ = 20 halves the current rule's step without gaining.
- **Cost:** 4 B of state per synapse (S, int32 range) instead of 1 B (trit + accumulator), for the
  same speed.

**In tern.** `examples/htm.tern` takes the integer rule as `emeans B shift`, the trailing optional
arguments; `htm.check_tern --sp-options learn=emeans,batch=auto` and the `tern-*` detectors (`htm.run
--detectors tern-int-int/learn=emeans,batch=auto`) pass them through. It is bit-identical to Python:
`tests/test_htm.py` checks int with B = 16 and ternary with B = 1 in the interpreter, and ternary with
the law's B compiled. The default pooler is unchanged in both, and the old checks still pass.

```sh
uv run python scripts/research_htm_emeans/grid.py                  # the grid, seeds 0-4 (~60 min on 4 cores, loaded)
uv run python scripts/research_htm_emeans/grid.py more 5 6 7 8 9 10 11 12 13 14
uv run python scripts/research_htm_emeans/summary.py emeans emeans_more
uv run python -m htm.nab --detectors htm-int-int htm-int-int/learn=emeans,batch=auto   # needs data/nab/
```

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
  (not tuned, for any variant). On NAB (`htm/nab.py`, see "e-means") this HTM scores 4–9
  (standard profile) against 70 for Numenta's detector: the missing pieces are a time-of-day encoding,
  a better encoder and Numenta's likelihood; the pooler's rule is not what limits it.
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
uv run python -m htm.nab --detectors htm-int-int --seeds 0      # NAB (data/nab/ from github.com/numenta/NAB)
uv run pytest -q tests/test_htm.py
```

Outputs go to `runs/htm/` (git-ignored). On Linux, MLX (for the autoencoder baselines) needs
`uv pip install mlx-cpu`; `htm/sam_ae.py` and the scoring (`anomaly/metrics.py`) don't need it.
