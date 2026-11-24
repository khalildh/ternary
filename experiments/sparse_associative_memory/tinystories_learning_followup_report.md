# TinyStories follow-up: prediction-error learning and full rolling values

The [first TinyStories probe](tinystories_probe_report.md) showed strong recall of stored prefixes and weak prediction on new stories. This follow-up tests two changes: correcting mistaken sparse tensor predictions, and retaining more of the rolling vector at query time. It also tests a local sparse score plus a rolling residual on separate validation stories.

## Why the five-trit cutoff matters

At width 256, `sparse_state_code` selects the five largest-magnitude coordinates of the rolling vector and keeps only their signs. Across the sampled validation prefixes in these experiments, those five coordinates held about **20–25% of the vector's squared magnitude**. This is an energy measurement, not a measurement of useful predictive information. The earlier 4,096-token benchmark measured speed using a synthetic prefix; it did not establish that the five-trit code preserved long-range meaning.

Making every rolling scalar a separate role would create a 259-way association after adding two local-token roles and the target. A ternary-quantized rolling vector alone has `3^256` possible joint states. Sparse storage would avoid materializing that entire space, but each byte-coordinate cell key would still need roughly 259 bytes, and a query that multiplies all roles would be very sensitive to mismatches. The experiments below instead keep the rolling vector as **one 256-coordinate role**.

## Full-value cue experiment

All three variants use the same 4-way tensor structure, the same five-trit local token codes, the same 120 selected next-token positions per validation group, and the first 64 GPT-2 pieces of each story:

1. **Five trits:** the original model writes and reads only the selected five rolling-state trits.
2. **Full read:** the original sparse cells are unchanged, but contraction uses all 256 rolling values and their magnitudes. This adds no tensor cells; the 256-value rolling state was already maintained for incremental updates.
3. **Full write and read:** each association still attempts 40 sparse writes at eight matchings. The state coordinate for each write is sampled from all 256 positions in proportion to its magnitude, and its signed contribution is scaled to estimate the full-vector inner product. This changes the write rule and has sampling variance.

| Training stories | Validation group | Seed | Five trits top 1 | Full read top 1 | Full write/read top 1 |
|---:|---|---:|---:|---:|---:|
| 48 | First 12 | 20261109 | 25/120 | 33/120 | 35/120 |
| 48 | First 12 | 20261110 | 20/120 | 35/120 | 29/120 |
| 48 | First 12 | 20261111 | 31/120 | 34/120 | 30/120 |
| 48 | Next 12 | 20261109 | 26/120 | 32/120 | 29/120 |
| 48 | Next 12 | 20261110 | 28/120 | 31/120 | 32/120 |
| 48 | Next 12 | 20261111 | 27/120 | 34/120 | 31/120 |
| 192 | First 12 | 20261109 | 37/120 | 46/120 | 37/120 |
| 192 | Next 12 | 20261109 | 24/120 | 30/120 | 30/120 |
| 768 | First 12 | 20261109 | 39/120 | 43/120 | 45/120 |

![TinyStories rolling-state representation results](tinystories_dense_state_graph.png)

The **full-read-only** variant improved top-one prediction on both validation groups in all three 48-story seeds, while keeping exactly the original sparse tensor storage. At 48 stories and width 256, the first-group original tensor had all-zero candidate scores on 31–35 of 120 queries, versus 25 for full read. On the next 12 stories the corresponding ranges were 33–39 versus 28. The full cue therefore removes some failures caused by the five-trit query failing to overlap a stored state coordinate. At 192 stories both methods had the same number of zero-score queries, yet full read still ranked more targets correctly.

There is a tradeoff: on 120 **stored** prompts from the first 48 training stories, the width-256 original model scored 105/120 at 48 stories, 94/120 at 192, and 82/120 at 768. Full read scored 95/120, 81/120, and 56/120 on those same prompts. The dense cue generalizes better in these held-out runs but weakens exact stored-prefix discrimination. The full-write/read model also used more packed 4-way tensor bytes: about 0.93 MB versus 0.87 MB with 48 training stories, and 14.01 MB versus 12.88 MB with 768 stories. The full-read-only variant uses the original tensor bytes but does more arithmetic at query time.

The bigram count baseline got 35/120 on the **next 12 validation stories** with either 48 or 192 training stories. Full read with 48 stories scored 32, 31, and 34 across seeds; with 192 stories it scored 30 in the one run. Retaining the rolling values is an improvement over the five-trit version, not a demonstration that it beats the local baseline.

## Prediction-error updates

The second probe starts with the original additive 4-way tensor and keeps its occupied cells fixed. For each sampled training prefix it reads the top prediction. If that is wrong, it updates reached cell counters in the direction of the true target code and away from the incorrect winner:

`counter[cell] += learning_rate × cue_sign_product × (true_target_trit - predicted_target_trit)`.

The update is sparse: counters for unmatched coordinates or target trits stay unchanged. It is a pairwise perceptron-style correction, not backpropagation through the token codes. The default schedule samples 512 training positions per epoch for three epochs. Results below are top-one correct on the same 120 first-group validation positions before and after correction:

| Training stories | Width | Seed | Held-out before → after | Stored prompts before → after |
|---:|---:|---:|---:|---:|
| 48 | 64 | 20261109 | 26 → 28 | 103 → 99 |
| 48 | 64 | 20261110 | 24 → 29 | 111 → 105 |
| 48 | 64 | 20261111 | 24 → 22 | 99 → 101 |
| 48 | 256 | 20261109 | 25 → 23 | 112 → 113 |
| 192 | 64 | 20261109 | 28 → 34 | 74 → 73 |

Five **full passes** over the 48-story, width-64 training positions changed held-out accuracy from 26/120 back to 26/120, while sampled stored-prompt recall improved from 103/120 to 112/120. Extra correction can fit stored cues without producing a reliable held-out gain. The 192-story partial-pass increase to 34/120 is exploratory and still below the earlier bigram result of 47/120 on those first-group positions.

## Rolling score as a local correction

The final probe combines two sparse tensor scores: a local-only 4-way tensor with a fixed state role, and the original rolling 4-way tensor read with all 256 values. Each candidate score vector is L2-normalized, then `local_score + strength × rolling_score` is ranked. Strength is chosen from `{0, 0.25, 0.5, 1, 2}` using the first 12 validation stories; the next 12 are a separate check. This is a single selected scalar, not learned token codes.

With 48 training stories, all three seeds selected strength `0.5`. On the **next 12 stories**, local-only top-one counts of 37, 32, and 35 improved to 38, 36, and 36. Rolling-only counts were 32, 31, and 34. The bigram baseline got 35 on the same selected positions. With 192 training stories, the first group selected strength `2`; on the next group it **reduced** local-only accuracy from 32 to 30. This tiny dev/test split does not support a dependable benefit from residual mixing at higher load.

## Limits and next hypothesis

Each validation group contains only 12 stories and 120 correlated token positions. The first group guided the design; the second group is a check, not a broad benchmark. All examples still truncate stories to 64 tokenizer pieces. The dense-write variant samples only 40 state positions per association, even though any of 256 positions can be selected; it is not a literal 256-way tensor. The full-read variant most cleanly isolates the lost query information and is the best result of this follow-up. It suggests testing a **learned or adaptive state projection** that preserves more predictive information while retaining the sparse write budget. Long-context quality, including whether a 4,096-token history survives, remains unmeasured.

## Reproduce

Run from this directory after installing `requirements.txt`:

```sh
python tinystories_dense_state_probe.py --sample-cache work/tinystories_sample.json \
  --tokenizer-cache work/hf_cache --output work/dense_48_w256.json --width 256
python tinystories_dense_state_probe.py --sample-cache work/tinystories_sample_48_val24.json \
  --tokenizer-cache work/hf_cache --output work/dense_48_w256_fresh.json \
  --width 256 --validation-stories 24 --validation-offset 12
python tinystories_error_learning.py --sample-cache work/tinystories_sample.json \
  --tokenizer-cache work/hf_cache --output work/error_learning.json
python tinystories_residual_mixture.py --sample-cache work/tinystories_sample_48_val24.json \
  --tokenizer-cache work/hf_cache --output work/residual.json
python plot_tinystories_dense_state.py --output work/dense_state_graph.png
```

The ignored `work/` cache holds downloaded text. Committed JSON snapshots record sample hashes, dataset and tokenizer revisions, settings, rankings, storage estimates, and learning histories.
