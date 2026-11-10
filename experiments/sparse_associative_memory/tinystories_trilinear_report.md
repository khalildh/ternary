# More than two learned factors in the associative memory

The [bilinear probe](tinystories_bilinear_report.md) learns two normalized code vectors from the full rolling cue and multiplies every coordinate pair. This follow-up tests **three** learned vectors and every coordinate triple. It is a trilinear interaction inside one jointly trained predictor, with no ranking combination.

## Design and cost

For the same 768-value cue `x`, the three-factor model uses

```text
a = normalize(x U), b = normalize(x V), c = normalize(x W)
z = x L + vec(a outer b outer c) C
logit(token) = z · sparse_code(token) / sqrt(5)
```

The three projections, linear path, and triple-to-target map are trained together with full-vocabulary softmax cross-entropy. The target codes and rolling-state update are still fixed. The main comparison uses triple width **F=8**: (8^3=512) interactions and **1.32 MiB** of float32 learned matrices. The earlier two-factor width **F=16** has (16^2=256) interactions and **1.09 MiB** of matrices. A cost-matched three-factor check uses **F=6**, (6^3=216) interactions, and **1.01 MiB**. These payloads exclude the codebook, tokenizer, state, temporary arrays, and runtime overhead.

This is the direct extension of the hybrid model's pair-code feed-forward operation to three code halves. It is a float research probe, not an integer hybrid model with three-factor layers or trained attention. A direct full `n`-factor map has (F^n) interactions: at F=8, four factors would produce 4,096 features before the output map. Factorized tensor forms could avoid materializing all combinations, but they were not tested here.

## Protocol

The data, vocabulary, sparse target codes, and query positions match the [softmax](tinystories_softmax_report.md) and [bilinear](tinystories_bilinear_report.md) probes. Models train on 48, 192, 768, or 3,072 TinyStories and are evaluated on two separate 80-story validation slices, with 1,600 positions per slice. Another 24 stories (480 positions) select the epoch by top-one accuracy, using cross-entropy only to break ties. Adam uses learning rate 0.005 and batch size 256. The F=8 48- and 192-story runs use 25 epochs, 768 uses 20, and 3,072 uses 15. The F=6 cost check uses 3,072 stories and 15 epochs. Code seeds 20261109 and 20261110 are tested at 3,072 stories. Dataset/tokenizer revisions, sample hashes, epoch histories, shapes, and compressed predictions are saved.

## Results

Top-one correct out of **1,600**. The first-seed F=8 three-factor result is compared with the same-seed F=16 two-factor and linear readers. All predictions are on identical positions.

**Validation rows 48–127**

| Training stories | Linear | Two factors | Three factors | Trigram |
|---:|---:|---:|---:|---:|
| 48 | 391 | 369 | 376 | 449 |
| 192 | 453 | 436 | 474 | 521 |
| 768 | 549 | 545 | 541 | 590 |
| 3,072 | 622 | **649** | 643 | 667 |

**Validation rows 10,000–10,079**

| Training stories | Linear | Two factors | Three factors | Trigram |
|---:|---:|---:|---:|---:|
| 48 | 348 | 315 | 335 | 404 |
| 192 | 392 | 395 | 391 | 458 |
| 768 | 442 | 459 | 459 | 529 |
| 3,072 | 536 | **559** | 542 | 618 |

![Linear, two-factor and three-factor accuracy by load](tinystories_bilinear_graph.png)

At 3,072 stories, F=8 three-factor gets **643/542** on the two slices; the two-factor model gets **649/559**. Paired story-bootstrap differences (three minus two) are **−0.38 percentage points** with a 95% interval **−1.56 to +0.81** nearby, and **−1.06** with **−2.19 to +0.06** distant. The intervals do not establish a reliable advantage for either at this seed, though the observed counts favor two factors. The cost-matched F=6 three-factor model gets **632/525**, also below two factors; its distant difference is **−2.13 points** with interval **−3.31 to −1.00**.

With code seed **20261110**, F=8 three-factor gets **620/556**, while F=16 two-factor gets **621/560** and linear gets **621/530**. Three factors again do not exceed two on either slice; their paired intervals span zero. On distant stories, three factors still improve over linear by **+1.63 points** (95% interval **+0.44 to +2.81**). The first-seed F=8 three-factor model also improves over linear nearby by 21 correct, but its paired interval crosses zero; its distant gain of six correct is small.

## Interpretation

More than two learned factors **can be trained** in this memory, and their outputs respond to the rolling cue. In this test, adding a third factor did not provide a consistent benefit over the learned two-factor interaction, even with somewhat more parameter storage. At 48 stories both nonlinear models lose to the linear reader; at 3,072 both improve on linear in the first seed while remaining below trigram. A higher-order interaction can express more specific conjunctions, but it also has more combinations to estimate from the same number of examples. These results do not show that three factors are generally worse: widths, regularization, factorization, learned codes, and larger corpora remain open choices.

The test slices were reused during this research series, so this is exploratory rather than a sealed benchmark. No 4,096-token language-quality, generation, integer-quantization, or deployment-speed claim follows from these runs.

## Reproduce

Install `requirements.txt` into `work/venv`, then run from this directory:

```sh
work/venv/bin/python tinystories_bilinear_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --arity 3 --pair-width 8 --epochs 15 \
  --output tinystories_trilinear_3072_f8_results.json
work/venv/bin/python summarize_tinystories_trilinear.py
work/venv/bin/python plot_tinystories_bilinear.py
```

Use `--pair-width 6` for the cost check or `--seed 20261110` for the second-seed run. The `--arity 2` default reproduces the bilinear probe.
