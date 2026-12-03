# M-FB15K mode and candidate ceilings

The [complete M-FB15K experiment](mfb15k_full_benchmark.md) scored 0.5891 filtered test MRR. Before training another decoder, this audit asks two separate questions: whether better selection among the existing 15 integer energies could reach the published 0.777 reference, and whether a raw candidate shortlist can retain enough true targets for a new decoder to work.

The [analysis script](../examples/analyze_mfb15k_candidate_ceiling.py) reads the committed all-mode [Tern rank log](../examples/mfb15k_full_dual_results.txt.gz). The per-query oracle picks the lowest rank among the 15 modes *using the true target for each query*. It is a retrospective upper bound on choosing among those modes, not a trainable or deployable model.

| Split | Selected filtered MRR | Per-query mode oracle MRR |
| --- | ---: | ---: |
| Validation | — | 0.6845 |
| Test | 0.5891 | **0.6853** |

Thus even perfect query-by-query choice among the current modes falls below [HypE's published 0.777 filtered MRR](https://www.ijcai.org/proceedings/2020/0303.pdf) under this run's average-tie convention. A better gate over the same 15 energies is insufficient; a new candidate score or new evidence is needed. The oracle's test Hits@1 is 0.5960.

For a decoder that reads only the top (K) **raw** candidates from the selected sparse energy, the target must appear in that shortlist. Exact tied scores give a range: “guaranteed” means its worst possible tie rank is at most (K); “possible” means its best possible rank is at most (K).

| Raw shortlist (K) | Guaranteed target coverage | Average-tie coverage | Possible coverage |
| ---: | ---: | ---: | ---: |
| 50 | 0.6529 | 0.7312 | 0.7512 |
| 100 | 0.7956 | 0.8159 | 0.8308 |
| 250 | **0.8842** | 0.8887 | 0.8986 |
| 500 | 0.9459 | 0.9525 | 0.9556 |

![Tie-aware candidate coverage](../examples/mfb15k_candidate_ceiling.png)

The top-100 set leaves little room to exceed 0.777 MRR even with ideal reranking, while top 250 retains the answer for at least 88.4% of queries regardless of tie ordering. Coverage is only a necessary condition: it does not mean a decoder can identify the target or distinguish valid alternatives. These are exploratory test-set diagnostics, not a tuned benchmark result. Future shortlist size and decoder design should be selected using training/validation data before testing on a new benchmark.

The exact [JSON result](../examples/mfb15k_candidate_ceiling.json) includes sizes 10 through 1,000. Reproduce it with:

```sh
uv run python examples/analyze_mfb15k_candidate_ceiling.py examples/mfb15k_full_dual_results.txt.gz /tmp/tern_mfb15k_full/manifest.json --output examples/mfb15k_candidate_ceiling.json
uv run python examples/plot_mfb15k_candidate_ceiling.py examples/mfb15k_candidate_ceiling.json examples/mfb15k_candidate_ceiling.png
```
