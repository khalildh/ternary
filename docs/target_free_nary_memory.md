# Target-free N-arity memory experiment with binary roles

The association values in this experiment are **bits (0 or 1)**. Its factor gains and arithmetic are integer/trit valued, but the roles themselves are not trits. The corrected [trit-role experiment](target_free_trit_memory.md) tests associations whose values are `−1, 0, +1`.

The [Tern program](../examples/target_free_nary_memory.tern) runs the earlier integrated experiment: it learns integer/trit factors from complete stored associations **without being told which role is the answer**, keeps exact observed records, writes sparse projection cells, and queries arbitrary positions with missing values and up to two wrong observed bits. The [raw run](../examples/target_free_nary_memory_results.txt) contains each seed and cue condition. The controlled rule is used to create and score data; the learner sees positive tuples, validation labels, and no target-role designation.

## Memory and decoder

- **Learned factors:** all degree-1–3 role masks and exact affine invariants form a base candidate set. The 64 strongest degree-3 masks by absolute training correlation are extended by one role. Greedy contrastive fitting chooses up to eight signed parity-character terms with integer energy and trit gains. Labeled validation corruptions choose the term count. A term can involve any role; there is no target-specific candidate restriction.
- **Exact observation record:** a set holds every training tuple. A returned tuple receives `observed` only when this set contains it. Every other returned tuple receives `inferred`, which is a model claim and can be false.
- **Sparse tensor evidence:** each stored tuple increments one count for each of 32 four-role projection masks. Selected local factors guide up to half of the masks; the remainder are seeded random masks. At query time only masks wholly inside the observed cue contribute a support score. This score orders possible repairs. It never filters candidate answers, so deleting cells cannot silently remove a completion.
- **Return-all decoder:** for a cue with `m` missing roles and error budget `e`, enumerate all `2^m` assignments and every repair of 0 through `e` observed bits. Keep tuples whose learned energy is below its training-positive cutoff. This is complete search over the **bounded cue neighborhood**, while the learned rule can still reject or falsely accept tuples within it. The candidate count is `2^m * sum_{j=0}^e C(N-m,j)`. The implementation does not yet avoid this exponential growth.

Rules are even parity over all roles, equality of two randomly placed roles (`copy`), the nonlinear parity-with-exception rule `y=(a+b+c+abc) mod 2`, and a fixed random truth-table control. The first three run at 10, 12, and 16 roles; random runs at 8. There are two seeded repetitions per configuration. Each uses disjoint training, validation, and test tuples. At 10 roles there are 48/12/24; at 12/16 roles 192/64/128; random-8 uses 64/16/32. Exception splits balance the rare `abc=1` case. Every test condition uses eight held-out source tuples per seed. Missing positions are shuffled; damage flips one or two remaining observed bits. We score against **all** valid completions within the declared error budget, not just the source tuple.

`inference_us` times projection scoring, repair ordering, candidate enumeration, energy acceptance, and exact-record labeling after the cue has been formed. A separate pass computes oracle-based TP/FP/FN and `evaluation_us`; that scoring work is excluded from the plotted query latency.

## Results

Pooled over two seeds, with **four missing roles, one damaged observed bit, and no deleted tensor cells**. TP/FP/FN refer to the returned answer sets; F1 is micro F1. Source recovery and return-all are distinct metrics.

| Rule | Roles | TP / FP / FN | All-answer F1 | Source recovered |
| --- | ---: | ---: | ---: | ---: |
| Parity | 10 | 896 / 448 / 0 | .800 | 16/16 |
| Parity | 12 | 1,152 / 0 / 0 | 1.000 | 16/16 |
| Parity | 16 | 1,664 / 0 / 0 | 1.000 | 16/16 |
| Copy | 10 | 968 / 0 / 0 | 1.000 | 16/16 |
| Copy | 12 | 1,232 / 0 / 0 | 1.000 | 16/16 |
| Copy | 16 | 2,096 / 0 / 0 | 1.000 | 16/16 |
| Exception | 10 | 769 / 420 / 105 | .746 | 13/16 |
| Exception | 12 | 1,152 / 204 / 0 | .919 | 16/16 |
| Exception | 16 | 1,816 / 538 / 0 | .871 | 16/16 |
| Random | 8 | 625 / 540 / 21 | .690 | 16/16 |

The 12- and 16-role parity and all copy runs also remain exact across the tested two-bit damage conditions and larger missing sets. The exception rule has full recall at 12/16 roles in the shown condition but returns false completions; at 10 roles it also misses valid ones. The random control retrieves the source while often returning unrelated tuples. These outcomes demonstrate why source recovery alone is an inadequate memory metric.

For the hardest 16-role cue here, **eight roles missing and two damaged observed bits**, the decoder visits **9,472 candidates per cue**. Pooled F1 is 1.000 for parity and copy, and .822 for the exception rule, which returns 32,448 false completions over 16 cues. From two to eight missing roles at 16 roles with two-bit damage, candidate counts rise from **424 to 9,472 per cue**. Timed inference for the exception rule rises from roughly **0.8 to 21.5 ms per cue** in the saved local run. The [scaling plot](target_free_nary_scaling.png) shows both growth and answer-set quality.

The tensor is **not yet a useful repair selector**. With four missing roles and one wrong bit at 16 roles, it puts the actual repair first in 1/16 parity cues, 1/16 copy cues, and 2/16 exception cues. Many scores tie. Deleting 25% of cells changes the repair order but not the returned sets because factor enumeration visits every repair. The next design problem is therefore efficient, recall-preserving factor-guided decoding; tensor projection scoring needs a stronger signal before it can reduce latency.

The model's compact **logical payload estimate** ranges from about 4.5 to 6.5 KiB in these runs. It counts two bytes per exact tuple, four bytes per selected factor, two bytes per projection mask, twelve bytes per occupied cell key/count, and eight bytes for the cutoff/metadata. It excludes hash-table overhead, allocator cost, the transient candidate pool used during training, and the synthetic scoring oracle. The raw `MODEL` records report each component and estimate. This is **not measured resident memory**. The estimate remains roughly flat from 12 to 16 roles because the experiment fixes both training-set size and projection count; it does not show that fixed storage retains useful evidence at arbitrary arity.

## Reproduce

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/target_free_nary_memory.tern --run > examples/target_free_nary_memory_results.txt 2>&1
uv run python examples/plot_target_free_nary.py
```

Python invokes the compiler and plots the saved output. Data generation, learning, storage, query evaluation, and timing run in Tern. Native fit and query times vary by machine. Two repetitions and a small number of cues establish a controlled functional probe, not a statistical claim about arbitrary learned relations or natural language.
