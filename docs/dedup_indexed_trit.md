# Deduplicating learned trit factors

The [indexed trit decoder](indexed_trit_decoder.md) already merges identical partial-pattern keys and returned tuple IDs. It did **not** remove semantically redundant learned factors: a copy relation produced one affine equality plus a three-role table for every third role. This [Tern ablation](../examples/dedup_indexed_trit.tern) tests a **sound, conservative** form of factor deduplication on the same learned memory and seeded cues. The [raw run](../examples/dedup_indexed_trit_results.txt) and [plot](dedup_indexed_trit.png) are saved.

## Deduplication rule

For each learned three-role table, examine all 27 complete trit patterns. The table can be removed only if **every pattern it forbids also violates a learned affine factor whose participating roles lie entirely inside those three roles**. The code checks this directly from learned factor coefficients and table support, without using the task oracle. This proves the table adds no restriction to the full answer set. It is conservative: a redundant table requiring several wider factors to prove implication will remain.

Both variants retain the same 192 training associations, exact observed-record set, sparse projection-count cells, cue masks, damaged values, repair ordering, and seeds. The projection masks are held fixed from the original model so tensor-cell storage and evidence cannot explain the difference. For every cue, each indexed decoder is checked against its own exhaustive decoder; the original and deduplicated **returned sets are then compared tuple by tuple**. Variant execution order alternates by seed to reduce cache-order bias. The benchmark covers two seeds, 0%/25% projection-cell deletion, two wrong observed trits, and four missing trits at 8/10/12/16 roles plus six missing at 12 roles. Mod-3 sum, trit product, and random-table controls check that necessary or absent local factors are left alone.

## Result

Every copy model retained its affine equality and removed all local copy tables. The compiled partial-pattern index then had no entries for copy. Query search nodes, complete outputs, and observed labels were unchanged.

Times below pool the two seeds with **no cell deletion**. The 12-role row uses six missing trits; the others use four. `Speedup` compares the indexed decoder before and after factor deduplication, excluding the shared repair ordering.

| Roles | Local factors before → after | Added index bytes before → after | Indexed time before → after | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 6 → 0 | 1,200 → 0 | 35.4 → 12.1 ms | 2.93× |
| 10 | 8 → 0 | 1,600 → 0 | 123.2 → 34.5 ms | 3.57× |
| 12 | 10 → 0 | 2,000 → 0 | 1,137.6 → 264.3 ms | 4.30× |
| 16 | 14 → 0 | 2,800 → 0 | 821.3 → 254.7 ms | 3.22× |

The logical savings also include seven bytes per removed local factor: **1,242, 1,656, 2,070, and 2,898 bytes** at 8, 10, 12, and 16 roles respectively, on top of the unchanged exact records, affine factor, and projection-count cells. These are compact payload estimates, not resident-memory measurements. Timings come from one local run per seed; the exact ratios are not stable performance estimates.

The controls removed **zero** factors: mod-3 sum had no local factor, trit product kept its one necessary three-role factor and 210-byte index, and random had none. Their before/after timing ratios at the 12-role six-missing condition were 1.00× for sum and 1.20× for product; random-8 was 1.08×. This gives a noise reference for the larger copy speedups.

All **40 paired cue conditions** had identical before/after answer sets and observed labels. Each variant also matched exhaustive search for its own factors, and 25% cell deletion left the answer sets unchanged. Deduplication therefore removes repeated computation here; it does **not** reduce the number of answers that must be emitted or solve dense overlapping-factor inference in general.

## Reproduce

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/dedup_indexed_trit.tern --run > examples/dedup_indexed_trit_results.txt 2>&1
uv run python examples/plot_dedup_indexed_trit.py
```

Python invokes the Tern compiler and plots saved data. Learning, implication checks, both decoders, tuple-by-tuple set comparison, and timing run in Tern.
