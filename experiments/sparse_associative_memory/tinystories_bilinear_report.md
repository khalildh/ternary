# Learned bilinear pairs in the sparse associative memory

The hybrid integer model's feed-forward layer does something the earlier associative probe did not: it projects the current representation into **two learned code vectors**, forms every pair of their coordinates, and learns a map from those pairs back to the output representation. The previous memory used a *fixed* circular binding of the rolling state and newest token. This probe adds a trainable pair layer to the same memory reader.

## Model and training

Let `x` be the prior 768-value cue: normalized rolling state, newest token's five-trit code, and their fixed circular binding. For pair width `F`, this experiment learns

```text
a = normalize(x U)                   U: 768 × F
b = normalize(x V)                   V: 768 × F
z = x L + vec(a outer b) C           L: 768 × 256, C: F² × 256
logit(token) = z · sparse_code(token) / sqrt(5)
```

All four matrices are trained **jointly** with full-vocabulary softmax cross-entropy and Adam. `x L` is a learned path within the same model, analogous to a residual path; it is not a combination of independently ranked models. The target token codes remain fixed and sparse. This is a float analogue of the hybrid model's normalized pair-code feed-forward operation, **not** the complete hybrid integer model: it has no trained attention, multiple layers, integer quantization, or learned token codes.

The main pair width is **F=16**, which creates 256 pair values and **1.09 MiB** of float32 learned matrices, compared with **0.75 MiB** for the prior linear softmax reader. An `F=32` check uses 1,024 pair values and **1.94 MiB** of matrices. These figures omit the codebook, tokenizer, rolling state, temporary arrays, and runtime overhead. The implementation expands sparse target codes to a dense array during training for matrix multiplication; that is not a claim of optimized storage.

The protocol matches the [softmax probe](tinystories_softmax_report.md): first 48, 192, 768, or 3,072 TinyStories train stories; first 64 GPT-2 pieces per story; 480 development queries from validation rows 24–47; and 1,600 matched positions in each of validation rows 48–127 and 10,000–10,079. Training starts at position 8. Development top-one accuracy selects the epoch, with cross-entropy breaking ties. Adam uses batch size 256 and learning rate 0.005. The 48- and 192-story cases run 25 epochs, the 768-story case 20, and the 3,072-story cases 15 except the F=32 check (12). The main seed is 20261109; seed 20261110 repeats F=16 at 3,072 stories. Dataset/tokenizer revisions, sample hashes, epoch histories, parameter shapes, and compressed predictions are saved in the result files.

## Held-out results

Top-one correct out of 1,600 positions. These are separately trained models on exactly matched prompts. Trigram is an independent baseline.

**Validation rows 48–127**

| Training stories | Linear softmax memory | Bilinear F=16 memory | Trigram |
|---:|---:|---:|---:|
| 48 | 391 | 369 | 449 |
| 192 | 453 | 436 | 521 |
| 768 | 549 | 545 | 590 |
| 3,072 | 622 | **649** | 667 |

**Validation rows 10,000–10,079**

| Training stories | Linear softmax memory | Bilinear F=16 memory | Trigram |
|---:|---:|---:|---:|
| 48 | 348 | 315 | 404 |
| 192 | 392 | 395 | 458 |
| 768 | 442 | 459 | 529 |
| 3,072 | 536 | **559** | 618 |

![Linear and bilinear memory accuracy by training size](tinystories_bilinear_graph.png)

The graph also shows the subsequent [three-factor extension](tinystories_trilinear_report.md), which uses the same prompts.

The learned pair layer **hurts with very little data**, has mixed effects at 192 and 768 stories, and helps both test slices at 3,072 stories in the first seed. Its first-seed gains over linear softmax at 3,072 are **27** and **23** correct queries. Paired story-bootstrap differences are **+1.69 percentage points** (95% interval **+0.50 to +3.00**) nearby and **+1.44** (**+0.31 to +2.63**) distant. On the fixed later positions 33–63, first-seed F=16 gets **285/905** and **257/907**, versus **275/905** and **246/907** for the linear reader. The earlier exact full-key probe had no matches on these late queries.

The second code seed is mixed: F=16 gets **621** nearby and **560** distant, versus **621** and **530** for its linear reader. The paired interval for the nearby difference is **−1.00 to +1.00 points**; the distant gain is **+1.88 points** (**+0.81 to +2.94**). Thus the distant improvement repeats, while the nearby improvement does not. F=32 at the first seed scored **637** and **547** despite a slightly higher development top-one count (172 versus 170 for F=16), showing that more pair capacity did not improve these tests. Neither width beats trigram, which scores **667** and **618** at 3,072 stories.

At the selected first-seed F=16 checkpoint, removing the trained pair path at evaluation drops accuracy from **649 to 319** nearby and **559 to 258** distant. Removing the trained linear path gives **468** and **422**. The two paths have co-adapted, so these ablations show that the full model uses both paths; their scores are **not** a fair replacement for separately trained linear or pair-only models. The separate linear model above is the controlled comparison.

## What remains uncertain

This is evidence that *learning the interaction* can help the sparse memory use more data. The gain is modest and depends on training size and code seed. The pair layer also adds parameters and is less data efficient at small loads, so the experiment does not isolate an architectural benefit from added capacity. The rolling state and token codes still have fixed update/encoding rules, and the model still trails a simple trigram on both test slices. Its work per query depends on fixed cue and pair widths plus vocabulary size, but no long-context generation or deployment-speed test was performed.

The test slices were used in earlier experiments, so this is an exploratory result rather than a sealed benchmark. The learning rate and pair widths were not tuned broadly. The full model uses float operations; whether the same gain survives integer quantization and training is untested.

## Reproduce

Install `requirements.txt` into `work/venv` and run from this directory:

```sh
work/venv/bin/python tinystories_bilinear_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --pair-width 16 --epochs 15 \
  --output tinystories_bilinear_3072_f16_results.json
work/venv/bin/python summarize_tinystories_bilinear.py
work/venv/bin/python plot_tinystories_bilinear.py
```

Use `--train-stories 48` or `192` with `--epochs 25`, or `768` with `--epochs 20`, for the smaller loads. The second seed uses `--seed 20261110`; the F=32 check uses `--pair-width 32 --epochs 12`.
