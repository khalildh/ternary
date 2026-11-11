# Softmax training for the sparse-code associative memory

This experiment asks whether the existing rolling-state memory can learn its association weights with the same **next-token cross-entropy objective** used by the hybrid model in `tern/intref_hybrid.py`. It also tries a signed cubic transformation of the cues. Each method makes its own prediction; there is **no ranking combination**.

## What is trained

The prior probe supplies a fixed 768-value cue: 256 rolling-state values, a 256-value five-trit code for the newest token, and a 256-value circular binding of the two. Each candidate target token has a fixed five-coordinate sparse code. The learned matrix is 768 × 256, and the score of token `v` is `(cue @ weights) · code[v] / sqrt(5)`.

The new fit minimizes full-vocabulary softmax cross-entropy on the next token, using Adam, batch size 256, and learning rate 0.005. The development slice selects the epoch with best top-one accuracy, using cross-entropy to break ties. The linear model uses the original cue. The polynomial variant replaces each normalized 256-value cue block `x` by a normalized `x + x³ / mean(x²)`. This map is signed and preserves the sparse newest-token block; it changes the dense rolling state and binding. Both models retain the same output size and the same softmax loss.

This tests **float softmax training of a sparse associative reader**. It does not train the integer hybrid model, quantize gradients, or implement polynomial attention. The cubic variant is a polynomial *cue map*, not a substitute for attention's softmax weights.

## Protocol

The data and token codes match the [previous error-trained probe](tinystories_error_trained_report.md): first 48, 192, 768, or 3,072 TinyStories train stories; first 64 GPT-2 tokenizer pieces per story; seed 20261109. Training examples start at position 8. Validation stories 24–47 (480 positions) select the epoch. The two test slices are validation rows 48–127 and 10,000–10,079, each with 80 stories and 1,600 independently selected positions. The same positions are used by the prior ridge and trigram evaluations. Tokens absent from the training vocabulary count as incorrect. Smaller loads run 25 epochs; the 3,072-story run uses 15. A second code seed, 20261110, tests the linear method at 3,072 stories for 12 epochs. Dataset and tokenizer revisions, hashes, settings, epoch histories, and all test predictions are in the JSON result files.

## Results

Top-one correct out of 1,600 positions. The ridge and trigram figures come from the prior matched probe; the ridge columns use each method's development-selected cue family. The trigram is an independent baseline.

**Validation rows 48–127**

| Train stories | Ridge, sparse output | Ridge, direct output | Softmax, linear cue | Softmax, cubic cue | Trigram |
|---:|---:|---:|---:|---:|---:|
| 48 | 375 | 385 | 391 | 393 | 449 |
| 192 | 429 | 456 | 453 | 458 | 521 |
| 768 | 458 | 506 | 549 | 523 | 590 |
| 3,072 | 501 | 558 | **622** | 595 | 667 |

**Validation rows 10,000–10,079**

| Train stories | Ridge, sparse output | Ridge, direct output | Softmax, linear cue | Softmax, cubic cue | Trigram |
|---:|---:|---:|---:|---:|---:|
| 48 | 320 | 334 | 348 | 326 | 404 |
| 192 | 401 | 411 | 392 | 402 | 458 |
| 768 | 391 | 442 | 442 | 446 | 529 |
| 3,072 | 434 | 477 | **536** | 535 | 618 |

![Accuracy across training sizes](tinystories_softmax_graph.png)

At 3,072 stories, linear softmax gains **121/1,600** nearby and **102/1,600** distant over ridge training with the same sparse output representation. Paired bootstrapping by story gives gains of **7.56 percentage points** (95% interval **5.88–9.31**) and **6.38 points** (**4.69–8.13**). It also exceeds the larger direct-output ridge reader by **64** and **59** correct, but remains below trigram by **45** and **82**. The cubic cue map loses **27** nearby and **1** distant against the linear cue at this load. Its distant difference has a story-bootstrap interval of **−1.06 to 0.94 points**.

The second code seed gives **621/1,600** nearby and **530/1,600** distant for linear softmax, compared with **515** and **458** for sparse-output ridge using that seed. On the fixed late-position check (indices 33–63), first-seed softmax gets **275/905** and **246/907**; these are new joint cues with no exact full-key matches in the previous probe. The corresponding ridge-code counts were **233/905** and **210/907**, and trigram gets **324/905** and **319/907**.

## Interpretation and limits

Training with the prediction objective makes the fixed rolling-state representation substantially more useful. The result improves with more stories and repeats with a second token-code seed. Softmax does **not** make this a transformer or solve long-context generalization: the rolling state, token codes, and binding are fixed, and the trigram still wins on both held-out slices. The polynomial cue transformation did not provide a reliable gain; its modest small-load improvements disappear at 3,072 stories.

The trained float32 weight matrix is **0.75 MiB** at 3,072 stories. This excludes the codebook, tokenizer, rolling state, temporary training arrays, and Python overhead. The implementation expands the sparse codebook to a dense matrix for fast full-vocabulary training; the result is a research measurement, not an optimized storage or speed benchmark. Unlike a context-length attention scan, the reader's cue and output sizes are fixed for each next-token query, though scoring still grows with vocabulary size. No 4,096-token quality, generation, or dialogue result is claimed.

This is an exploratory comparison on slices reused across this series of experiments. The distant slice is disjoint from the development stories but has been used in earlier investigations, so it is not a newly sealed benchmark. The learning rate and cubic map were fixed rather than tuned broadly.

## Reproduce

From this directory, install `requirements.txt` in `work/venv`, then run:

```sh
work/venv/bin/python tinystories_softmax_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --epochs 15 \
  --output tinystories_softmax_3072_results.json
work/venv/bin/python summarize_tinystories_softmax.py
work/venv/bin/python plot_tinystories_softmax.py
```

Use `--train-stories 48`, `192`, or `768` with `--epochs 25` for the smaller loads. For the second 3,072-story seed, use `--seed 20261110 --epochs 12 --maps linear`.
