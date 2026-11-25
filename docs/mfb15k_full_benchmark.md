# Full M-FB15K masked-role test

This run evaluates the existing integer [Tern pair-and-walk memory](../examples/nary_pair_walk_energy_dual.tern) on the **complete** M-FB15K split from [HypE's pinned source data](https://github.com/ServiceNow/HypE/tree/2fecf70ecc312ded4cc3f2539e34b41436a2a5a0/data/M-FB15K). It does **not** beat [HypE's reported 0.777 filtered MRR](https://www.ijcai.org/proceedings/2020/0303.pdf): our selected model reaches 0.5891 at average tie rank and 0.5734 when every tie goes against it. The 0.777 value is a published reference, not a locally rerun HypE checkpoint. Earlier relation-slice tests inspected a subset of this test file, so this full run is exploratory rather than a clean independent benchmark attempt.

## Protocol and audit

The pinned source has 415,375 training, 39,348 validation, and 38,797 test facts; 10,314 entities; and 71 relations of arity 2 through 5. The [full adapter](../examples/prepare_mfb15k_full.py) masks every entity position, yielding 1,195,784 training, 113,327 validation, and 111,668 test queries over 167 relation-position roles. Every rank considers the full 10,314-entity vocabulary. The filtered rank removes only other tuples present in the union of the three source partitions. This follows the paper's [stated all-position filtered evaluation](https://www.ijcai.org/proceedings/2020/0303.pdf).

The [independent protocol audit](../examples/audit_mfb15k_full_protocol.py) checked all prepared masks, target IDs, roles, and exact filtered answer sets against the pinned source files. It found zero identical facts crossing the three partitions. In the test set, **105,605 of 111,668 queries** have at least one known alternate answer; the filters remove **14,210,982** alternate answers across those queries. We therefore computed a raw rank alongside each filtered rank with the *same validation-selected energy*. Raw rank retains all valid alternatives.

The model builds sparse integer cue counts, cue-pair counts, and relation walks from training facts. It selects one of 15 fixed energy modes per role from validation only, with a global fallback for roles having fewer than 10 validation queries. The implementation computes filtered and raw rank counts in one pass. Its filtered rows matched all **8,564 FB-AUTO** queries and **4,490 five-role M-FB15K** queries from the prior evaluator exactly; its five-role raw ranks matched a separate unfiltered run. An independent Python verifier checked 36 full-entity test queries across all 15 filtered modes on the complete split. The [protocol audit](../examples/mfb15k_full_protocol_audit.json), [rank log](../examples/mfb15k_full_dual_results.txt.gz), and [summary](../examples/mfb15k_full_summary.json) are retained.

## Results

| Ranking | Fixed `f0` MRR | Selected MRR | Selected worst-tie MRR |
| --- | ---: | ---: | ---: |
| Filtered | 0.5370 | **0.5891** | 0.5734 |
| Raw | 0.1906 | **0.1952** | 0.1725 |

The filtered selected-minus-`f0` gain is **0.0521 MRR**, with a 2,000-resample statement-bootstrap 95% interval of **0.0503–0.0539**. The corresponding raw gain is only **0.00457**, interval **0.00385–0.00525**. Five-fold statement-grouped validation crossfit scored 0.5866 for role-selected modes versus 0.5374 for `f0`, using seed 20261125. The selected model's filtered worst-tie MRR has a statement-bootstrap interval of **0.5698–0.5769**.

| Arity | Test queries | Filtered selected MRR | Raw selected MRR |
| ---: | ---: | ---: | ---: |
| 2 | 13,042 | 0.2575 | 0.0492 |
| 3 | 94,128 | 0.6154 | 0.1982 |
| 4 | 8 | 1.0000 | 0.6467 |
| 5 | 4,490 | 1.0000 | 0.5553 |

![Full M-FB15K raw and filtered ranks](../examples/mfb15k_full_ranks.png)

The five-role perfect filtered score repeats the degeneracy found in the [relation-slice audit](mfb15k_relation_audit.md). The full score is dominated by three-role facts. The [relation error analysis](../examples/mfb15k_full_errors.json) identifies the largest limitations: `music*genre` contributes 55,302 test queries at filtered MRR 0.7118; `music*artist` contributes 22,200 at 0.2989; and `people*profession` contributes 7,124 at 0.1359. The model is nearly unable to rank a role-value pair absent from training: 641 such queries score filtered MRR 0.00086. Better learned entity representations or cross-relation transfer, especially for artist and profession, are a more promising next direction than adding another sparse count mode.

The Tern build reports **503,370 one-cue entries**, **1,076,841 cue-pair entries**, **222,066 relation-walk edges**, and **235,939 undirected graph edges**. The full process peaked at **3.24 GB resident memory** and ran for **1,096.94 seconds** on this machine, including both validation and test. These are actual process measurements; the entry counts alone do not represent resident bytes. The [tie and raw summary](../examples/mfb15k_full_tie_ranks.json) and [timing record](../examples/mfb15k_full_dual_time.txt) contain the remaining measurements.

An [integer bilinear entity-code pilot](mfb15k_integer_bilinear_probe.md) tested a shared representation on training and validation only. Its sign-perceptron objective failed badly, so it did not advance to test.
The [candidate-ceiling audit](mfb15k_candidate_ceiling.md) shows that even perfect per-query choice among the 15 existing modes reaches only 0.6853 filtered MRR, while a raw top-250 shortlist retains at least 88.4% of targets under every tie order. A useful next decoder therefore needs new candidate evidence and enough capacity to rerank a fairly large shortlist.

## Reproduce

Check out HypE at commit `2fecf70ecc312ded4cc3f2539e34b41436a2a5a0`, then run from the Tern repository root, setting `SOURCE` to its `data/M-FB15K` directory:

```sh
python3 examples/prepare_mfb15k_full.py SOURCE /tmp/tern_mfb15k_full
python3 examples/audit_mfb15k_full_protocol.py SOURCE /tmp/tern_mfb15k_full --output examples/mfb15k_full_protocol_audit.json
TERN_COMPILER=python /usr/bin/time -l uv run python -m tern.compiler examples/nary_pair_walk_energy_dual.tern --run -- /tmp/tern_mfb15k_full 10314 167 10314 > /tmp/mfb15k_full_results.txt 2> examples/mfb15k_full_dual_time.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_mfb15k_full /tmp/mfb15k_full_results.txt --pair-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_mfb15k_full /tmp/mfb15k_full_results.txt --pair-walk --output examples/mfb15k_full_summary.json
uv run python examples/summarize_nary_tie_ranks.py /tmp/mfb15k_full_results.txt /tmp/tern_mfb15k_full/manifest.json --output examples/mfb15k_full_tie_ranks.json
uv run python examples/analyze_mfb15k_full_errors.py SOURCE /tmp/tern_mfb15k_full /tmp/mfb15k_full_results.txt --output examples/mfb15k_full_errors.json
uv run python examples/plot_mfb15k_full_ranks.py examples/mfb15k_full_tie_ranks.json examples/mfb15k_full_ranks.png
```

The adapter enforces SHA-256 hashes of all three pinned source files. The committed log is gzip-compressed; the analysis scripts accept `.gz` directly. For equivalence checks, use [the dual-rank verifier](../examples/verify_nary_dual_ranks.py) with separate prior filtered and raw logs.
