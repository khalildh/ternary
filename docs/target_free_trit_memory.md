# Target-free N-arity memory with trit-valued roles

This is the corrected follow-up to the [binary-role experiment](target_free_nary_memory.md). In the [Tern program](../examples/target_free_trit_memory.tern), **each association role itself has one of three values: −1, 0, or +1**. Base-3 tuple IDs are only an exact storage encoding. The learner, energy, sparse cells, and query evaluator use integer arithmetic; the learned mod-3 coefficients are trits (`0`, `+1`, `−1`). The [raw run](../examples/target_free_trit_memory_results.txt) records all seeds and conditions.

## What is learned and stored

- From complete positive associations, GF(3) elimination learns affine factors of the form `Σ c_i value_i ≡ offset (mod 3)` without a marked answer role. Independently, the learner scans all three-role subsets and retains sparse categorical support tables with at most 12 of 27 value combinations, confirmed on held-out validation positives. It accepts a tuple when its integer energy, the number of violated factors, is zero. The local-factor search is bounded to degree three; it is not a learner for arbitrary nonlinear high-order rules.
- A separate exact set stores every observed tuple ID. A returned tuple is labeled `observed` **only** if this set contains it. Every other returned tuple is `inferred`, which can be false.
- Thirty-two sparse two- or three-role projection masks index integer count cells written from those same associations. Learned local factors and small affine factors seed some masks. A partial cue scores each possible repair using cells whose roles are all known; that score orders repairs but never removes them. Cell evidence cannot establish exact membership.

The controlled rules are: trit sum `Σ values ≡ 0 (mod 3)`; equality of two randomly positioned roles; trit product `y=a·b` over `−1,0,+1`; and a random table control. The product rule has a mathematical output position for dataset construction, but **the factor learner does not receive that position**. The sum, copy, and product rules run at 8, 10, 12, and 16 roles; random runs at 8. Each configuration has two seeds, 192 distinct stored tuples, 48 separate validation tuples, and 64 separate test tuples. For each condition, eight test tuples per seed create cues with shuffled missing positions. The evaluated missing-role counts are 2 and 4, plus 6 at 12 roles; damaged observed-value counts are 0, 1, or 2. A damaged value changes to another of the three trits.

For `m` missing roles and an error budget `e`, the return-all decoder checks every tuple within that neighborhood:

`3^m · Σ_{j=0}^e C(N−m,j) · 2^j`.

The learned factors classify these candidates. The experiment scores the **entire valid answer set** within the same error budget, including answers absent from storage. Timed `inference_us` includes repair construction/order, completion enumeration, energy checks, and exact observed-record labels; the synthetic truth oracle runs afterward for TP/FP/FN scoring.

## Results

The table pools two seeds for **four missing roles, one wrong observed trit, and no cell deletion**. Precision and recall are determined by TP/FP/FN; F1 is their harmonic mean.

| Rule | Roles | TP / FP / FN | All-answer F1 | Source recovered |
| --- | ---: | ---: | ---: | ---: |
| Mod-3 sum | 8 | 3,888 / 0 / 0 | 1.000 | 16/16 |
| Mod-3 sum | 10 | 5,616 / 0 / 0 | 1.000 | 16/16 |
| Mod-3 sum | 12 | 7,344 / 0 / 0 | 1.000 | 16/16 |
| Mod-3 sum | 16 | 10,800 / 0 / 0 | 1.000 | 16/16 |
| Copy | 8 | 3,888 / 0 / 0 | 1.000 | 16/16 |
| Copy | 10 | 5,994 / 0 / 0 | 1.000 | 16/16 |
| Copy | 12 | 9,423 / 0 / 0 | 1.000 | 16/16 |
| Copy | 16 | 17,469 / 0 / 0 | 1.000 | 16/16 |
| Trit product | 8 | 4,077 / 0 / 0 | 1.000 | 16/16 |
| Trit product | 10 | 6,435 / 0 / 0 | 1.000 | 16/16 |
| Trit product | 12 | 9,018 / 0 / 0 | 1.000 | 16/16 |
| Trit product | 16 | 18,252 / 0 / 0 | 1.000 | 16/16 |
| Random table | 8 | 3,909 / 7,755 / 0 | .502 | 16/16 |

Across **all tested cue conditions**, the three structured rules returned every valid completion and no invalid one. The product learner found the relevant three-role support table in both seeds at each arity; mod-3 sum learned one global affine factor; copy learned one affine factor plus redundant local tables. The random rule produced no confirmed factors, so it accepted almost everything. Its perfect source recovery therefore says little about its answer quality.

The sparse cells remain weak repair evidence: with four missing roles and one wrong value at 16 roles, they put the actual repair first in **0/16** sum, **0/16** copy, and **1/16** product cues. Removing 25% of cells changed repair order but **not answer sets** in any paired condition because every repair was still searched. The next decoder cannot rely on these cells alone to prune safely.

Search cost is the main failure to scale. At 12 roles with six missing trits and two wrong observed values, each cue considers **53,217** candidates; saved inference time ranges from roughly **26 to 96 ms per cue** across the three structured rules. The [plot](target_free_trit_scaling.png) shows quality and this growth. The follow-up [indexed decoder benchmark](indexed_trit_decoder.md) tests factor-guided generation against this exhaustive baseline on identical learned factors and cues. At 16 roles the run tested at most four missing trits; extrapolating to many more missing roles would be unjustified without a better decoder.

The reported **logical payload estimate** spans **6,715–10,165 bytes** across models. It counts packed exact tuples (2–4 bytes each), affine and local factor payloads, 32 projection masks, occupied cell key/count pairs, and fixed metadata. It excludes hash-table and allocator overhead, transient training data, transient query candidate lists, and the scoring oracle; it is **not measured resident memory**. Local factors are redundant for copy and should eventually be deduplicated against affine constraints. A fixed training-set size and 32 projections also prevent these numbers from demonstrating arbitrary-N storage scaling.

## Reproduce

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/target_free_trit_memory.tern --run > examples/target_free_trit_memory_results.txt 2>&1
uv run python examples/plot_target_free_trit.py
```

Python invokes the Tern compiler and plots saved results; all learning, storage, inference, and scoring run in Tern. The run contains 26 learned models and 348 query batches over two seeds. This establishes exact recovery for the tested rule family and cue bounds, not arbitrary trit relationships, efficient unrestricted return-all, or language generalization.

A [CLEVR-CoGenT scene probe](clevr_cogent_relation_memory.md) tests nine-role
categorical relation tuples and learned spatial composition on held-out scenes.
