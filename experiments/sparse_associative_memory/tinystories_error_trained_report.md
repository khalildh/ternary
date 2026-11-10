# Error-trained associative memory on new TinyStories contexts

The [larger generalization probe](tinystories_generalization_report.md) showed that adding fixed role correlations could make predictions on unseen joint keys, but did not learn much from more stories. This experiment asks whether fitting the association weights **against next-token errors** makes the rolling context useful.

## Method

The input has three optional width-256 blocks:

1. The real-valued rolling state, which summarizes the available prefix.
2. The newest token's five-trit learned code.
3. A circular binding of those two vectors, giving the model a state-dependent token interaction.

Each block is normalized per example. The tested feature families are newest token alone, state plus newest token, and all three blocks. For a target representation, the model predicts either the existing **five-coordinate sparse target code** or an **exact target-token column**. The latter is a capacity diagnostic with more output weights. For each family, ridge regression fits the weight matrix that minimizes squared next-token target error on the training stories. This is an exact solve for the fixed features and chosen regularization, rather than another accumulation of correlations. Token codes, the rolling-state rule, and the binding rule remain fixed; there is no end-to-end training.

The protocol matches the previous probe: first **48, 192, 768, or 3,072** train-split TinyStories, first 64 GPT-2 tokenizer pieces per story, validation rows **24–47** for choosing ridge regularization from `{0.0001, 0.001, 0.01, 0.1}` and the feature family, then two separate 80-story test slices. Each test slice has 1,600 sampled positions from indices 8–63. All target tokens absent from the training codebook count as wrong. The second test slice uses validation rows **10,000–10,079**. Dataset and tokenizer revisions, sample hashes, seeds, and per-query predictions are saved with the results.

## Results

Each entry is top-one correct out of **1,600**. “Correlation code” is the earlier fixed-weight factorized reader; “trained code” predicts a five-coordinate target code; “trained direct” predicts an exact target column. Trigram backoff is the same independent baseline as before.

**Validation rows 48–127**

| Training stories | Correlation code | Trained code | Trained direct | Trigram |
|---:|---:|---:|---:|---:|
| 48 | 374 | 375 | 385 | 449 |
| 192 | 367 | 429 | 456 | 521 |
| 768 | 369 | 458 | 506 | 590 |
| 3,072 | 422 | 501 | 558 | 667 |

**Validation rows 10,000–10,079**

| Training stories | Correlation code | Trained code | Trained direct | Trigram |
|---:|---:|---:|---:|---:|
| 48 | 318 | 320 | 334 | 404 |
| 192 | 364 | 401 | 411 | 458 |
| 768 | 353 | 391 | 442 | 529 |
| 3,072 | 362 | 434 | 477 | 618 |

![Error-trained associative memory compared with correlation memory and trigram](tinystories_error_trained_graph.png)

Error training produces a real improvement that becomes visible as the training set grows. At 3,072 stories, it adds **79** and **72** correct predictions to the five-coordinate reader across the two test slices. Direct target output adds **104** and **75** over the corresponding fixed-correlation control. A paired bootstrap resampling the 80 stories puts the trained-code gain at **4.94 percentage points** (95% interval **3.56–6.38**) on the first slice and **4.50 points** (**3.25–5.81**) on the distant slice. The direct-output gains are **6.50 points** (**5.12–7.94**) and **4.69 points** (**3.31–6.06**).

At 3,072 stories, validation selected **all three feature blocks** for both target representations. On the first test slice, code-output accuracy rises from **456** with the newest token alone to **473** with the rolling state and **501** with the binding. On the distant slice it rises **397 → 416 → 434**. Direct-output counts are **486 → 526 → 558** and **421 → 453 → 477**. The learned interaction now contributes measurable held-out information, unlike the fixed-correlation reader's selected 3,072-story setting, which ignored the older context.

The fixed late-position check remains difficult. At positions **33–63**, no query has a full 259-way key match at any training size. With 3,072 stories, trained code gets **233/905** and **210/907** correct across the two slices, versus **214/905** and **185/907** for the correlation reader and **324/905** and **319/907** for trigram. Trained direct output gets **258/905** and **227/907**. Thus the error-trained memory is using some information from new joint contexts, but its advantage from older context is still insufficient.

A second token-code seed at 3,072 stories gives trained-code counts of **515** and **458**, and trained-direct counts of **563** and **473**. Both seeds improve on the fixed-correlation controls while staying below trigram. The paired story bootstrap puts trigram's remaining advantage over trained direct output at **6.81 percentage points** (**5.06–8.69**) on the first slice and **8.81 points** (**7.00–10.56**) on the distant slice.

## What this says about training

The earlier memory was missing an effective error-driven weight fit. Replacing its correlation sums with ridge-trained weights makes more training stories substantially more useful. For these fixed features, the ridge solution is already the optimum of its squared-error objective, so running more optimization steps would not fix the remaining gap. More stories could still help, but the current token codes, rolling-state representation, target-code bottleneck, and squared-error objective remain constraints.

At 3,072 stories, the selected code-output weight matrix is **0.75 MiB** and the direct-output matrix is **14.33 MiB** as float32 payloads. These figures exclude the token codebook, token-ID lookup, rolling state, Python overhead, and temporary fitting arrays. The full training feature matrix alone holds about **504 MiB** before other fitting allocations. These are research-probe storage figures, not deployed-system measurements.

This is still next-token ranking on short excerpts of 80-story test slices, not generation, dialogue, or 4,096-token comprehension. The first test slice informed experiment development; the distant slice checks the final feature design on different stories. The codebook is learned from training text only, but its sparse coordinates are not optimized by the ridge fit. Stronger language modeling would need better learned codes or interactions and a predictive objective beyond fixed linear features.

## Reproduce

Install `requirements.txt`, then run from this directory. The commands below reproduce the 3,072-story cases. Change `--train-stories` and sample cache settings for the smaller loads. Plots and paired summaries read the committed snapshots by default.

```sh
python tinystories_error_trained_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --train-stories 3072 --output work/error_trained_3072_summary.json \
  --query-records-output work/error_trained_3072_queries.json.gz
python tinystories_error_trained_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --train-stories 3072 --test-offset 10000 \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --output work/error_trained_3072_distant_summary.json \
  --query-records-output work/error_trained_3072_distant_queries.json.gz
python plot_tinystories_error_trained.py --output work/error_trained_graph.png
python summarize_tinystories_error_trained.py \
  --output work/error_trained_comparison.json
```
