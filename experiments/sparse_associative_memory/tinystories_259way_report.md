# TinyStories: 256 rolling values as separate tensor roles

This probe follows the question raised by the [full-value rolling-state experiment](tinystories_learning_followup_report.md): what happens if each of the 256 rolling-state values has its own role? The answer depends on how many state roles a sparse cell requires simultaneously. A full 256-role key remembers stored states very well, but almost never matches a new story after its opening tokens.

## Memory and query

The state vector is 256 real numbers. This experiment converts each number to its sign (`−1`, `0`, or `+1`) and assigns each resulting trit a distinct role. A complete association has **259 logical roles**: 256 state trits, the two most recent tokenizer pieces, and one target-token code coordinate. Each target token has five nonzero signed coordinates in a width-256 learned code, so storing one association attempts five sparse cell writes. Values in shared cells add; a query reads the signed target-coordinate counters and ranks candidate token codes by dot product.

For the full key, all 256 state roles and both recent token IDs must match. Smaller keys bind 0, 2, 4, 8, 16, or 32 fixed state-role positions, with 16 seeded subsets for each intermediate size. The subset ID is part of the key, so positions keep their separate identities. The zero-state-role case is an exact recent-token-pair baseline. The complete 256-role case uses one projection. A missing cell produces an abstention, not a guessed rank.

The sparse implementation only materializes occupied cells. At width 256, one full-role cell contains 1 projection byte, 256 trit bytes, four bytes for the two token IDs, one target-coordinate byte, and a four-byte signed counter: **266 bytes per occupied cell**. The reported memory below is the packed coordinate and counter payload. It excludes Python dictionaries, the codebook, tokenizer, and the rolling state. The latter is needed at inference regardless of which state-role mask is queried.

The 256-role payload is smaller than the 32-role payload because it uses one complete key per association, while the intermediate masks each make 16 projected copies. This is a difference in write count, not a compression advantage for full-role matching.

## Method

- Dataset: `roneneldan/TinyStories`, with the exact requested dataset and tokenizer revisions recorded in each JSON snapshot. GPT-2 tokenizer pieces are used; each story is truncated to 64 pieces.
- Learned token codes and rolling states use the same training-only helpers as the previous TinyStories probes. Validation text does not train codes or cells.
- Store every eligible next-token association from the first 48 training stories, then separately from the first 192. Evaluate the same 120 seeded training positions and 120 seeded positions from each of two disjoint groups of 12 validation stories. Positions are sampled from token indices 4–63.
- The first seed is `20261109`. A second seed, `20261110`, repeats the 48-story experiment on the second validation group for masks 0, 4, and 256. The seed controls learned codes and chosen role subsets. The query seed remains `20261109` so positions stay fixed.
- Score top-one next-token accuracy over all 120 positions, including abstentions and targets absent from the training vocabulary. Also count queries that reach a cell. These are prediction probes, not sentence-generation tests.

## Results

With 48 training stories and seed `20261109`:

| State roles per cell | Stored correct / 120 | First validation correct / reached cell | Second validation correct / reached cell | Packed cells |
|---:|---:|---:|---:|---:|
| 0 | 84 | 35 / 61 | 31 / 72 | 0.09 MiB |
| 2 | 106 | 30 / 61 | 32 / 71 | 2.12 MiB |
| 4 | 116 | 28 / 58 | 28 / 62 | 2.68 MiB |
| 8 | 119 | 15 / 35 | 18 / 37 | 3.60 MiB |
| 16 | 120 | 12 / 19 | 15 / 22 | 5.25 MiB |
| 32 | 119 | 12 / 16 | 13 / 18 | 8.51 MiB |
| 256 (full 259-way key) | 119 | 12 / 14 | 12 / 17 | 3.38 MiB |

![Role count, coverage, and sparse cell memory](tinystories_259way_graph.png)

The second seed got 84 stored and 31 held-out correct with zero state roles, 114 and 28 with four roles, and 120 and 12 with all 256 roles. Its held-out cell coverage was 72, 63, and 17 of 120 respectively. This repeats the qualitative pattern.

At 192 training stories on the **second validation group**, zero, two, four, eight, and 256 state roles gave held-out top-one counts of **33, 31, 26, 17, and 12** out of 120. Cell coverage was **85, 84, 71, 45, and 17**. The corresponding packed cell payloads were **0.37, 8.40, 10.79, 14.74, and 13.92 MiB**. Adding four times as many training stories did not increase the full-role held-out coverage in this sample.

All 14 or 17 full-role held-out matches in the 48-story validation groups occurred at token positions **4–13**. The 192-story run matched the same 17 positions on the second group. Later prompts had no full-key match. Thus the full 259-way memory is behaving like a sparse index of exact quantized states, with a few shared openings, rather than recombining broadly across new histories.

## Longer explicit token cues

The original two-token choice was a design choice, not an arity limit. To test longer explicit context, the probe also stores the last **2, 4, or 8 exact tokenizer IDs** before each target. All three runs use the same 48 training stories, seed `20261109`, the next 12 validation stories, and the same 120 query positions sampled from indices 8–63. Training positions start at index 8 in every run, so association count and evaluated positions match. The rolling state still includes the whole prefix in each case.

| Recent exact tokens | State roles per cell | Stored top 1 / 120 | Held-out top 1 / 120 | Held-out cell matches / 120 | Packed cells |
|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 82 | 34 | 72 | 0.09 MiB |
| 4 | 0 | 111 | 11 | 26 | 0.16 MiB |
| 8 | 0 | 117 | 5 | 10 | 0.27 MiB |
| 2 | 4 | 115 | 27 | 64 | 2.64 MiB |
| 4 | 4 | 117 | 8 | 20 | 3.54 MiB |
| 8 | 4 | 119 | 4 | 7 | 5.18 MiB |
| 2 | 256 | 119 | 3 | 6 | 3.32 MiB |
| 4 | 256 | 119 | 3 | 6 | 3.36 MiB |
| 8 | 256 | 119 | 3 | 6 | 3.46 MiB |

A simple **longest-match backoff**—use the eight-token result when a cell exists, otherwise four tokens, otherwise two—got 33/120 correct for zero state roles, compared with 34/120 for the two-token cue alone. It reached the same 72 queries because longer exact matches are subsets of shorter ones. This pilot supports storing more than two recent tokens only if retrieval can use partial or approximate matches, rather than requiring the entire longer string to repeat. It does not show that extra context is useless: the rolling state already carries all earlier tokens, and an adaptive contextual representation might use the explicit window differently.

## Interpretation and limits

Separate roles are useful when the question is exact recall of a known joint state: the full-role key retrieved 119–120 of 120 sampled stored prompts. For new contexts, requiring every trit to agree is too strict. Subset keys admit partial matches, but the tested fixed subsets spend more memory and their held-out top-one counts still fall as more state roles are required. More projections or better learned subsets could change the tradeoff; these results do not rule that out.

This test discards the **magnitudes** of all 256 rolling values. It therefore tests 256 separate ternary roles, not 256 lossless real-valued roles. The two local token roles use exact tokenizer IDs, unlike the earlier 4-way tensor's sparse token codes. Consequently its numbers should not be read as a direct head-to-head comparison with the [full-value single-role probe](tinystories_learning_followup_report.md). A cell's packed byte count is also a lower bound on a usable Python index's in-memory footprint.

The validation sample is small: 12 stories and 120 correlated token positions per group. The first group informed the design; the second is a separate check. The codebook excludes validation-only target tokens, and these are scored as failures. This experiment does not measure 4,096-token usefulness or generation quality.

## Reproduce

From this directory, after installing `requirements.txt`:

```sh
python tinystories_259way_probe.py --sample-cache work/tinystories_sample_48_val24.json \
  --tokenizer-cache work/hf_cache --output work/259way_first.json \
  --train-stories 48 --validation-stories 24 --validation-offset 0
python tinystories_259way_probe.py --sample-cache work/tinystories_sample_48_val24.json \
  --tokenizer-cache work/hf_cache --output work/259way_fresh.json \
  --train-stories 48 --validation-stories 24 --validation-offset 12
python tinystories_259way_probe.py --sample-cache work/tinystories_sample_192_val24.json \
  --tokenizer-cache work/hf_cache --output work/259way_192_fresh.json \
  --train-stories 192 --validation-stories 24 --validation-offset 12 \
  --mask-sizes 0 2 4 8 256
python plot_tinystories_259way.py --first work/259way_first.json \
  --fresh work/259way_fresh.json --output work/259way_graph.png
python tinystories_259way_probe.py --sample-cache work/tinystories_sample_48_val24.json \
  --tokenizer-cache work/hf_cache --output work/recent8.json \
  --train-stories 48 --validation-stories 24 --validation-offset 12 \
  --minimum-query-position 8 --minimum-training-position 8 \
  --recent-tokens 8 --mask-sizes 0 4 256
```

The downloaded text and tokenizer are cached under ignored `work/`; committed JSON snapshots contain sample hashes, settings, per-position ranks, coverage, and storage counts.
