# Indexed return-all decoding for trit-valued roles

The [earlier trit memory](target_free_trit_memory.md) learned reusable mod-3 and local support factors but still enumerated every complete tuple in a bounded cue neighborhood. This [Tern benchmark](../examples/indexed_trit_decoder.tern) keeps the same data seeds, learned factors, exact observed records, sparse projection cells, cue masks, and damage. It adds a factor-indexed decoder and compares its **entire returned set** with the exhaustive decoder for every cue. The [raw measurements](../examples/indexed_trit_decoder_results.txt) include both decoders' work and time.

## Decoder

Each learned three-role support factor is compiled into a sparse map from a **partial pattern** (`−1, 0, +1`, or unknown at each role) to “has at least one valid completion.” A supported complete trit pattern writes its eight partial projections. A mod-3 affine factor is checked whenever all of its participating roles have values. During backtracking, each step tries the three values of every still-missing role, keeps values compatible with **all** factors, and branches on the role with the fewest compatible values. Only factor-compatible complete tuples reach the output set. This index is compiled from learned local factors; it is **not an independently trained dense tensor**.

The existing 32 sparse count-cell projections still order candidate repairs of wrong observed values. They do not prune repairs. The exact tuple set still supplies `observed` labels. For every cue the program also runs the old exhaustive energy filter and asserts equality of the two complete answer sets, not merely equality of counts. It checks that the held-out source remains reachable. Thus cell collisions or lost cells cannot hide an answer in this benchmark.

The benchmark runs two seeds each for mod-3 sum, copy, and trit product at 12 and 16 roles, plus the random-table control at eight roles. The primary condition has **two wrong observed trits**; 12-role cues have 2, 4, or 6 missing roles, while 16- and 8-role cues have four. Eight held-out cues are evaluated per seed and condition, with both 0% and 25% projection-cell deletion. Data generation and training match the saved prior trit experiment, and the answer and observed-label counts were checked against that run.

## Result

At **12 roles, six missing trits, and two wrong observed values**, pooled across two seeds (16 cues), with no cell deletion:

| Learned rule | Exhaustive complete candidates | Indexed search nodes | Indexed complete outputs | Exhaustive / indexed time | Added logical index bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mod-3 sum | 851,472 | 708,976 | 283,824 | 1.28× | 0 |
| Copy | 851,472 | 423,124 | 279,936 | 1.43× | 2,000 |
| Trit product | 851,472 | 457,760 | 300,834 | 1.85× | 210 |

**Every indexed answer set exactly matched exhaustive search** in all 52 benchmark conditions. For these structured rules the earlier oracle evaluation also found the exhaustive sets exact. The index reaches only valid complete leaves; it still visits partial nodes while checking constraints. Returning hundreds of thousands of explicit answers itself requires substantial work. At two missing roles, index overhead outweighed pruning and was slower: 0.73–0.93× baseline. At 16 roles with four missing roles, speedups were only 1.01–1.12×. The [plot](indexed_trit_decoder_scaling.png) shows how pruning and time change with missing-role count.

The random control learned no factor and had no compiled index. Its indexed traversal visited **63,888 partial nodes** to produce all **42,768** complete candidates, compared with 42,768 direct checks; it was **0.77×** as fast as exhaustive search. A decoder should bypass indexed search when no factor can prune. Removing 25% of projection cells changed repair order but left every answer set equal, as expected.

`indexed_nodes` counts partial and complete search nodes; `indexed_leaves` counts complete factor-compatible tuples and equals the explicit output count in these cues. `baseline_us` and `indexed_us` exclude shared repair ordering; `repair_us` reports that cost separately. Timings are native local runs and may vary. The additional index byte count uses a compact logical five-byte key/flag per occupied partial pattern; it excludes map and allocator overhead. The original exact records, factors, and projection cells are not included in that added count.

This demonstrates that learned sparse constraints can replace full candidate enumeration **for these factor families**, with exact return-all. It does not establish sublinear work in the number of returned answers, efficient decoding for arbitrary overlapping factors, or useful independent tensor-cell proposals. The follow-up [factor-deduplication ablation](dedup_indexed_trit.md) removes copy's affine-implied local tables and measures the resulting storage and time savings. Compiling affine constraints into direct assignments remains another way to reduce partial-node work without dropping answers.

## Reproduce

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/indexed_trit_decoder.tern --run > examples/indexed_trit_decoder_results.txt 2>&1
uv run python examples/plot_indexed_trit_decoder.py
```

Python invokes the Tern compiler and plots saved results. Factor learning, index compilation, both decoders, and set-equality checks run in Tern.
