# Exact factor-aware all-answer decoding

The [direct factor experiment](factorized_nway_energy_report.md) learned compact N-way energies, but its query path scored every binary completion. This update adds an exact **branch-and-bound decoder** for the same learned energy and cutoff. It changes query computation, not the fitted models or cutoff.

## Method

For each learned product term, the decoder maintains an interval enclosing every value that term can take as the remaining roles vary. It adds the term intervals to get conservative lower and upper bounds on a partial assignment's energy. If the lower bound exceeds the stored cutoff, it prunes all completions below that node. If the upper bound is below the cutoff, it emits all completions without scoring each one. Otherwise it branches on a missing role. Unresolved leaves are scored with the original `product_energy` function in a batch. The interval sums can be loose because terms share roles; this affects pruning, not the returned set. A small outward margin avoids decisions near float32 rounding boundaries.

When one observed cue bit may be wrong, the decoder considers the unchanged cue and each possible one-bit correction separately, then applies the same search. It returns **every** state whose energy is at or below the saved threshold and whose cue differs in at most one observed role. Returned strings are sorted for deterministic comparison. The default `--decoder bounded` always uses the tree. `--decoder auto` uses vectorized enumeration for at most 256 candidates; above that it uses a root bound only if the entire query can be accepted or rejected there, otherwise it enumerates. `--decoder exhaustive` is the original reference path. In this benchmark, auto chose exhaustive for every query, so its value was avoiding the tree slowdown rather than adding pruning.

This is exact relative to the **learned energy threshold**, not necessarily to the underlying rule. For example, the five-role parity model previously had perfect valid-vs-invalid ranking but only 0.817 all-answer F1 at three clues because its validation cutoff missed valid unseen states. All three decoders return the same threshold-defined set, including any such misses.

## Exactness and cost

The benchmark compared bounded and auto returned sets with exhaustive enumeration on **1,440 queries** across all 35 saved models, five seeds, clean cues, one-error cues, and rising missing-role counts. It also compared **500 random factor/cutoff cases**, placing cutoffs close to actual completion energies. All comparisons matched exactly.

The table shows means across five saved models and three queries per missing-role count. "Full scores" are completions sent to the original `product_energy`; tree-node bound work and the cost of emitting all returned strings are separate. Times are median local Python/NumPy milliseconds and are illustrative.

| Learned task and cue | Completions | Full scores, bounded | Scores avoided | Exhaustive time | Bounded time | Auto time |
|---|---:|---:|---:|---:|---:|---:|
| copy8, 6 missing | 64 | 0.8 | 98.8% | 0.086 ms | 0.182 ms | 0.087 ms |
| double_parity8, 6 missing | 64 | 31.3 | 51.0% | 0.073 ms | 0.391 ms | 0.075 ms |
| parity8, 8 missing | 256 | 253.6 | 0.9% | 0.170 ms | 1.867 ms | 0.172 ms |
| parity16, 12 missing | 4,096 | 4,081.6 | 0.4% | 5.679 ms | 37.622 ms | 5.831 ms |

An eight-role copy cue that fixes the linked roles inconsistently and leaves six others missing pruned **all 64 completions at the root** and returned no answers. The default auto mode chose exhaustive for that small query because its vectorized path was slightly faster. For the earlier ambiguous cue `1.01.1.1`, bounded search scored four of eight completions, pruned four, and returned exactly `10010101` and `10011111`, matching exhaustive retrieval.

The parity rows expose the worst case. Almost any partial parity assignment can still lead to both valid and invalid completions, so interval bounds stay wide until nearly every role is assigned. On 16-role parity with 12 missing, the learned threshold returned about 2,041 strings on average; simply outputting those strings is already exponential in the number of missing roles. The Python tree also adds overhead, so pruning fewer full scores is **not** equivalent to faster queries. Auto avoids most of that slowdown, but it does not deliver a speedup on the measured tasks.

## Reproduce

From the repository root, using the saved model files:

```bash
python experiments/sparse_associative_memory/factorized_nway_decoder_benchmark.py
```

To query a saved model with either decoder:

```bash
python experiments/sparse_associative_memory/factorized_nway_energy.py \
  --model-file experiments/sparse_associative_memory/factorized_nway_energy_results/models/double_parity8_seed0.npz \
  --cue 1.01.1.1 --decoder bounded
```

The benchmark writes `raw.csv`, `results.json`, and `decoder_cost.png` in `factorized_nway_decoder_results`. The CSV records each query's exact-match workload, pruned and accepted completion counts, tree nodes, output size, and times for all three paths. These results isolate decoder cost; they do not retrain models or revise the earlier validity and cutoff results.

A subsequent [value-sharing experiment](factorized_nway_mdd_report.md) tests a decision diagram decoder on the same learned factorization and checks the related integer mechanism in Tern.
