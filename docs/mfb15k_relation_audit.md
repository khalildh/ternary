# M-FB15K relation-slice audit

This is an exploratory test of the existing [Tern pair-and-walk memory](../examples/nary_pair_walk_energy.tern) on two previously unused relations from the [HypE M-FB15K source data](https://github.com/ServiceNow/HypE/tree/2fecf70ecc312ded4cc3f2539e34b41436a2a5a0/data/M-FB15K). It is **not** the published whole-dataset M-FB15K benchmark: each run trains only on one relation. The three-role relation and raw metric were chosen after examining the first five-role result, so neither is a preregistered test.

The subsequent [complete-split run](mfb15k_full_benchmark.md) scored 0.5891 filtered MRR and 0.1952 raw MRR, showing how much harder the full mixture of relations is.

## Method

The [adapter](../examples/prepare_mfb15k_relation.py) preserves the source train, validation, and test partitions. It masks every entity role in every fact of the chosen relation, uses the entire 10,314-entity source vocabulary as candidates, and computes filtered alternatives from all three source partitions. A second run uses empty filters to measure raw rank. Source SHA-256 values are in each JSON summary. There are no exact fact overlaps between the chosen relation's train, validation, and test splits.

The Tern program builds integer cue counts, cue-pair factors, and sparse relation walks from the training slice. It chooses one of 15 fixed energy modes per role using validation ranks, then evaluates the held-out test slice. No test labels train the memory or choose a mode. The existing [summary script](../examples/summarize_nary_adaptive_paths.py) uses five seeded statement-grouped validation folds for a selection check and 2,000 seeded statement bootstrap resamples for differences. Independent rank verification matched 36 sampled queries across all 15 modes for each raw and filtered run. The `f0` control is the fixed cue-count energy inside the same program, not a separately trained neural baseline.

| Relation | Roles | Train / valid / test facts | Ranking | Fixed `f0` MRR | Selected MRR | Selected Hits@1 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `sports*sport` | 5 | 9,412 / 910 / 898 | filtered | 1.0000 | 1.0000 | 1.0000 |
| `sports*sport` | 5 | 9,412 / 910 / 898 | raw | 0.5553 | 0.5556 | 0.4040 |
| `people*ethnicity` | 3 | 7,416 / 662 / 664 | filtered | 0.9661 | 0.9865 | 0.9819 |
| `people*ethnicity` | 3 | 7,416 / 662 / 664 | raw | 0.3053 | 0.3277 | 0.1275 |

The raw `people*ethnicity` gain is **0.0224 MRR**, with a statement-bootstrap 95% interval of **0.0187–0.0263**. Raw Hits@10 is 0.6009. Its validation crossfit MRR is 0.3290 for selected modes versus 0.3074 for `f0`. The five-role raw gain is only 0.00027 MRR. These are within-relation comparisons; they cannot establish superiority to [HypE's published M-FB15K score](https://www.ijcai.org/proceedings/2020/0303.pdf).

![Raw and filtered MRR by relation](../examples/mfb15k_relation_audit.png)

## What the five-role score reveals

The perfect filtered result is a property of this slice's repeated combinations, not evidence of perfect five-role generalization. Every test fact has exactly 2, 0, 4, 0, and 747 known alternate answers for roles 0 through 4, respectively. The filtered protocol removes those alternatives. Raw ranking retains them, cutting MRR to 0.5556. The raw three-role result gives a more informative picture of the model's ability to rank a particular answer, though multiple answers can legitimately fit one cue there too.

The training structures contain 14,992 one-cue and 66,402 cue-pair entries for `sports*sport`, and 13,210 and 22,248 for `people*ethnicity`. These entry counts are **not** measured process-memory bytes. The complete all-mode Tern test loop took 7.68 seconds for the five-role raw run and 2.16 seconds for the three-role raw run on this machine; it scores 4,490 and 1,992 masked queries, respectively. These timings do not include training or file loading and are not optimized single-mode latency.

## Reproduce

At the pinned HypE commit above, use its `data/M-FB15K` directory as `SOURCE`:

```sh
python3 examples/prepare_mfb15k_relation.py SOURCE /tmp/mfb15k_sports --relation 'sports*sport' --raw
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/mfb15k_sports 10314 5 10314 > examples/mfb15k_sports_raw_results.txt
uv run python examples/summarize_nary_adaptive_paths.py /tmp/mfb15k_sports examples/mfb15k_sports_raw_results.txt --pair-walk --output examples/mfb15k_sports_raw_summary.json
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/mfb15k_sports examples/mfb15k_sports_raw_results.txt --pair-walk

python3 examples/prepare_mfb15k_relation.py SOURCE /tmp/mfb15k_ethnicity --relation 'people*ethnicity' --raw
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/mfb15k_ethnicity 10314 3 10314 > examples/mfb15k_ethnicity_raw_results.txt
uv run python examples/summarize_nary_adaptive_paths.py /tmp/mfb15k_ethnicity examples/mfb15k_ethnicity_raw_results.txt --pair-walk --output examples/mfb15k_ethnicity_raw_summary.json
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/mfb15k_ethnicity examples/mfb15k_ethnicity_raw_results.txt --pair-walk
```

Omit `--raw` and use the corresponding filenames without `_raw` to reproduce filtered runs. The committed result logs are gzip-compressed; the summary and verifier scripts accept `.gz` directly. Generate the comparison figure with:

```sh
uv run python examples/plot_mfb15k_relation_audit.py examples examples/mfb15k_relation_audit.png
```
