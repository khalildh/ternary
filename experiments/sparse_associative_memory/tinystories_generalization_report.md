# Does the sparse associative memory generalize to new TinyStories contexts?

The [259-way exact-key probe](tinystories_259way_report.md) recalled stored prompts but seldom found a matching cell for a new story. This follow-up asks two separate questions: whether the exact joint key starts matching as training grows, and whether **partial role evidence** can predict when that key has never been stored.

## Design

The new reader is a **factorized associative control**, not the original exact 259-way tensor. Each training prefix writes signed target-code evidence from (1) all 256 real-valued rolling-state coordinates and (2) the sparse token code at each of the eight preceding positions. Target codes have five signed coordinates at width 256. At query time, each role contributes a score and the contributions add. It can therefore read a new combination of familiar role values without requiring a complete key match. It uses fixed feature-activity normalization, not gradient training.

For a diagnostic output control, the same cues write directly to target-token columns instead of five-coordinate target codes. This tests whether target-code interference explains the result. Separately, we count whether the original full-key cue—256 sign-quantized state roles plus two exact recent tokenizer IDs—appears in training. Full-key coverage is a **match test**, not the full tensor's prediction accuracy.

All models use the pinned TinyStories and GPT-2 tokenizer revisions recorded in the result files. Training uses the first **48, 192, 768, or 3,072** train-split stories; each story contributes positions 8–63 when available. Validation rows **24–47** supply 480 tuning prompts (20 sampled positions per story). For each output variant, this set selects a positional decay from `{0, 0.5, 1}` and a state-score mixture from `{0, 0.25, 0.5, 1, 2}`. The two test slices contain **80 distinct validation stories and 1,600 sampled next-token positions each**: rows 48–127 and rows 10,000–10,079. Test rows do not train codes or choose mixture weights. Seed `20261109` controls learned codes; query selection uses a fixed seed. A second code seed repeats the 48- and 3,072-story endpoints.

The main yardstick is a trigram count model: use the last two tokenizer IDs when seen, otherwise back off to the last one and then the unigram. It gets the same training stories and query positions. All top-one counts below include validation targets absent from the training vocabulary as failures. The first test slice was used to inspect early results; the distant slice checks the final design on different stories. Neither is a broad TinyStories benchmark.

## Results

Each number below is **top-one correct out of 1,600**. “Code” is the factorized five-coordinate target-code reader; “direct” has exact target-token output.

**Validation rows 48–127**

| Training stories | Exact full-key matches | Trigram | Code | Direct output |
|---:|---:|---:|---:|---:|
| 48 | 117 | 449 | 374 | 382 |
| 192 | 117 | 521 | 367 | 360 |
| 768 | 178 | 590 | 369 | 381 |
| 3,072 | 248 | 667 | 422 | 454 |

**Validation rows 10,000–10,079**

| Training stories | Exact full-key matches | Trigram | Code | Direct output |
|---:|---:|---:|---:|---:|
| 48 | 46 | 404 | 318 | 328 |
| 192 | 48 | 458 | 364 | 341 |
| 768 | 111 | 529 | 353 | 366 |
| 3,072 | 141 | 618 | 362 | 402 |

![Generalization accuracy across training sizes](tinystories_generalization_graph.png)

The exact full key still matches a minority of new prompts at 3,072 training stories: **248/1,600** in the first test slice and **141/1,600** in the distant slice. At 48 stories, every exact match occurred before token position 16. At 3,072, some matches reached position 32 in the first slice and 26 in the distant one; most later prefixes remained unmatched.

For a **fixed novel-context check**, take only token positions **33–63**. This gives the same 905 queries from the first slice and 907 from the distant slice at every training size. **None** has a full 259-way key match, even after 3,072 training stories. The associative readers do predict some next tokens here, so they can combine partial evidence for unseen joint keys. Their improvement with more training is much smaller than trigram backoff's:

| Training stories | First slice: trigram / code / direct, out of 905 | Distant slice: trigram / code / direct, out of 907 |
|---:|---:|---:|
| 48 | 198 / 167 / 184 | 201 / 153 / 166 |
| 192 | 253 / 178 / 193 | 241 / 182 / 183 |
| 768 | 289 / 183 / 199 | 269 / 176 / 192 |
| 3,072 | 324 / 214 / 220 | 319 / 185 / 196 |

This is generalization in the narrow sense of **next-token predictions on unseen exact keys**. It does not show that the memory has learned the meaning of the longer prefix or can use it productively.

The stricter subset where the **last two-token cue itself was unseen** also shows no advantage. At 48 stories, code versus trigram was **147 versus 149** correct on 794 first-slice prompts and **152 versus 166** on 920 distant-slice prompts. At 3,072 stories, it was **28 versus 39** on 182 first-slice prompts and **31 versus 40** on 177 distant-slice prompts. These smaller subsets have substantial sampling noise.

At 3,072 stories, tuning chose **decay 0 and state mix 0** for the five-coordinate reader: it used only the most recent token's positional evidence. Its 422/1,600 and 362/1,600 scores therefore should not be interpreted as successful use of the other seven tokens or the rolling state. Direct target output chose a small state contribution and reached 454/1,600 and 402/1,600, still far below trigram. Its larger output space costs more memory: at 3,072 stories, the factorized code weights occupy **2.25 MiB** of dense numeric arrays versus **42.99 MiB** for direct output. Both figures exclude the token-code lookup, codebook, and working arrays. The code weights are largely occupied at this load, despite sparse writes.

The second code seed gave factorized top-one counts of **363 and 344** at 48 stories and **394 and 372** at 3,072 stories, across the two test slices. Direct-output counts were **380 and 361**, then **451 and 404**. The result varies with the code seed, but neither seed closes the gap to trigram.

A paired bootstrap that resamples the **80 stories**, keeping each story's 20 positions together, puts the trigram advantage over the factorized code reader at 3,072 stories at **15.31 percentage points** (95% interval **13.12–17.56**) on the first test slice and **16.00 points** (**13.81–18.25**) on the distant slice. These intervals describe this fixed sample and setup, not all TinyStories or all possible memory designs.

## What this establishes

An exact high-arity key has a coverage problem on new contexts. Factorizing it lets the memory score unseen keys, so the mechanism can recombine stored evidence in a limited sense. In this experiment, that recombination does **not** yield a useful long-context advantage: a simple trigram improves more quickly with training, and the associative reader eventually selects only its newest-token cue. Direct target output improves some counts but does not fix the gap, so five-coordinate target-code interference is not the sole cause.

This result does not rule out a trained associative memory with learned interactions, adaptive role selection, or a different objective. The present reader only adds independently trained role contributions, and training reaches at most the first 64 tokenizer pieces of 3,072 stories. It cannot model dependencies that require a conjunction of multiple context features unless those dependencies are captured indirectly in the rolling state. The test is next-token ranking, not dialogue or generation quality.

## Reproduce

Install `requirements.txt` and run from this directory. The public text and tokenizer are cached under ignored `work/`. Small JSON summaries retain hashes, revisions, seeds, tuning choices, and storage counts. Compressed `*_queries.json.gz` files retain the first seed's query-level predictions for the bootstrap and novelty checks. The first two commands reproduce the 3,072-story runs; change `--train-stories` and sample cache settings for the smaller loads. The plot and bootstrap commands read the committed snapshots by default.

```sh
python tinystories_generalization_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --train-stories 3072 --summary-only \
  --query-records-output work/generalization_3072_queries.json.gz \
  --output work/generalization_3072_summary.json
python tinystories_generalization_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --train-stories 3072 --test-offset 10000 \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --summary-only \
  --query-records-output work/generalization_3072_distant_queries.json.gz \
  --output work/generalization_3072_distant_summary.json
python plot_tinystories_generalization.py --output work/generalization_graph.png
python summarize_tinystories_generalization.py \
  --output work/generalization_bootstrap.json
```
