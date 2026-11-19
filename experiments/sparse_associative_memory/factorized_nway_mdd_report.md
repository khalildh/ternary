# Value sharing for N-way all-answer retrieval

This tests whether the value-sharing decision diagrams recently implemented in Tern can reduce work in the [learned product-factor memory](factorized_nway_energy_report.md). The learned memory uses continuous float factors; Tern's current diagram runtime uses integer values. I therefore ran **both** an exact Python adaptation on the saved learned models and a native Tern probe of the integer mechanism. No models were retrained.

## Method

The Python decoder processes binary roles in order. At each role it multiplies the current vector of factor products by that role's chosen factors. It memoizes an exact `(role, cue-error count, float64 product vector)` state and shares a result only when these bytes match. Equivalent answer subgraphs are hash-consed. It returns every completion below the saved energy threshold; one observed cue bit may be wrong. Counting follows the graph without listing strings; listing still visits every answer. There is no rounding or approximate merging. The existing vectorized exhaustive decoder is the reference.

The benchmark used five saved seeds for each of five tasks, three repetitions per missing-role count, clean and one-error cues, and up to 12 missing roles. It compared the **full returned set** on 810 learned-model queries, plus 500 random factor/cutoff cases with thresholds near actual energies. The separate discrete examples use 16 binary roles and one factor: AND factors `(0,1)`, and parity factors `(1,-1)`. They have many exactly repeated intermediate values and known answer counts.

## Results

All **810 learned-model queries** and **500 random boundary checks** matched exhaustive return-all exactly. Across those learned queries there were **zero exact intermediate-value merges**. For example, on 16-role parity with 12 missing roles, the graph evaluated all 4,096 completions and returned a median 2,048 strings. Median local times were 28.5 ms for the Python graph versus 10.6 ms for vectorized enumeration on those 15 clean queries. The graph is a correct decoder but does not speed up these continuous learned factors.

For discrete factors with 16 missing roles, the 65,536 assignments collapsed to **33 distinct value states** and **two terminal energy evaluations**. AND returned one answer; parity returned 32,768. On parity, counting took 0.39 ms while enumerating those answers took 32.0 ms. Sharing reduces scoring, while returning all answers still costs at least linear time in the number of answers. These are single local timings, not stable throughput estimates.

![Scoring and output cost](/Volumes/PRO-G40/Code/ternary-codex-associative-memory/experiments/sparse_associative_memory/factorized_nway_mdd_results/mdd_cost.png)

## Native Tern check

I also ran [the Tern probe](tern_value_sharing_probe.tern) on Tern commit `c659ec71` (“Sharing by value: lanes on decision diagrams”). Each of eight superposed arguments encodes two binary roles, giving 16 roles and 65,536 possible assignments. In two invocations of 50 repetitions each, both forced diagram and forced dense modes found the same single answer:

| Intermediate computation | Diagram mean range | Dense mean range |
|---|---:|---:|
| Collapsing Boolean conjunction | 79–122 µs | 496–838 µs |
| Distinct base-4 prefix integer | 22,236–36,022 µs | 585–1,051 µs |

The first is about 6–7× faster with diagrams; the second is about 34–38× slower. These are short local runs and their absolute times varied. This is an integer proxy, **not** the float-trained memory running inside Tern. It confirms that the runtime benefit depends on value collisions. The 16 binary roles are packed two per superposed argument because that Tern commit accepts at most eight arguments in a superposable call. The probe was run on macOS with `TERN_COMPILER=python`, since the default compiler failed on a standard-library source line in this checkout. The compiler selection does not change the Tern source-level experiment.

## Reproduce

From the repository root, with NumPy and Matplotlib installed:

```bash
python experiments/sparse_associative_memory/factorized_nway_mdd_benchmark.py
```

This writes [raw query results](factorized_nway_mdd_results/raw.csv), [summary JSON](factorized_nway_mdd_results/results.json), and the chart above. The full command-line decoder also accepts `--decoder mdd` for a saved model.

To reproduce the native Tern check, use a Tern checkout at or after `c659ec71`. From that checkout, point the compiler at the probe file from this experiment branch:

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  /absolute/path/to/tern_value_sharing_probe.tern --run
```

The practical next test is to train or quantize factors so **meaningful** partial products collide while preserving return-all accuracy on unseen cues. Merely representing distinct float values with a diagram does not provide a cost reduction.
