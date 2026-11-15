# Signed polynomial attention on TinyStories

This experiment tests the **attention operation** in [Saratchandran et al., *Transformers without Normalization*](https://arxiv.org/abs/2410.18613), rather than the polynomial **output loss** tested earlier. For the causal attention score matrix `S = QKᵀ / sqrt(64)` and sequence width `N=64`, the paper-style variant uses `Aᵢⱼ = Sᵢⱼ³ / sqrt(64)` for `j <= i` and zero otherwise. The learned-scale variant multiplies those entries by one learned positive scalar. The control uses row-wise causal softmax. Attention weights can be negative in the cubic variants. All variants compute `AV` and use the same trainable projections and feedforward block.

## Protocol

- One causal attention head, 64-dimensional Q/K/V, 256-dimensional residual stream, 512-dimensional feedforward layer, learned position vectors, and fixed sparse five-trit GPT-2 token codes. There are about 1.57 MiB of float32 model parameters. This is a small controlled language block, not the paper's full vision-transformer benchmark or our earlier rolling-state model.
- First 3,072 TinyStories training stories, truncated to 64 tokens, give 172,024 next-token training positions. Development uses 480 fixed queries from 24 separate validation stories. Nearby and distant tests each use 1,600 fixed queries from 80 separate stories. The distant slice begins at validation story 10,000. Data/tokenizer revisions and hashes are in each result JSON.
- AdamW, learning rate .001, batch 16 stories, 30 epochs, gradient clipping at norm 1. Checkpoint selection maximizes development top-one correct, with cross-entropy to break ties. Seeds 20261109 and 20261110 initialize and train independent models. The same fixed sparse token codebook is used in both seeds; these are training-initialization repetitions, not independently resampled codebooks.
- The main experiment trains full-vocabulary cross-entropy. An additional experiment trains a quadratic margin against the 16 highest-scoring wrong tokens, with identical attention alternatives. A separate norm-penalty extension uses `0.001 × mean(max(0, ||A||F / sqrt(64) − 1)²)`; **this penalty is our extension, not part of the paper's tested attention activation**.
- All reported scores are single-model top-one predictions. No model rankings are combined. Per-query predictions and selected checkpoints are saved. Paired 95% intervals resample the 80 stories 10,000 times, retaining all 20 queries from each story.

## Held-out results

Correct predictions out of 1,600 per split, **with position vectors**:

| Loss | Attention | Seed 20261109 nearby / distant | Seed 20261110 nearby / distant |
|---|---|---:|---:|
| Cross-entropy | Softmax | **689 / 625** | **705 / 631** |
| Cross-entropy | Cubic, fixed scale | 638 / 588 | — |
| Cross-entropy | Cubic, learned scale | 638 / 591 | 641 / 556 |
| Quadratic energy | Softmax | 629 / 539 | 595 / 531 |
| Quadratic energy | Cubic, learned scale | 597 / 518 | — |
| Quadratic energy | Cubic, learned scale + norm penalty | 618 / 540 | 633 / 538 |

![Attention comparison](tinystories_polynomial_attention.png)

With cross-entropy, the learned-scale cubic model scores 51 fewer nearby and 34 fewer distant correct than softmax in seed 1. The paired story-bootstrap 95% intervals for those differences are **−78 to −24** and **−62 to −5**. In seed 2 the gaps are **−64** (interval **−90 to −38**) and **−75** (**−103 to −47**). Thus this small text block learns with paper-style polynomial attention, but does not match its softmax control here.

With the energy loss, the norm-penalized cubic variant is close to softmax attention on the distant slice: +1 and +7 correct in the two seeds, with paired intervals **−27 to +30** and **−21 to +34**. Nearby, it is −11 in seed 1 (interval −39 to +17) and +38 in seed 2 (+15 to +61). This is a different training objective, so those scores should be compared with the energy-loss softmax rows, not the cross-entropy rows.

The attention matrix Frobenius norm measured on nearby test examples was approximately **3.53** for softmax cross-entropy, **12.41** for learned-scale cubic cross-entropy, **5.14** for softmax energy, **107.90** for unpenalized cubic energy, and **7.44** for penalized cubic energy in seed 1. In seed 2 it was **3.53**, **9.12**, **5.05**, and **8.02** for the corresponding available runs. Cubic weights were signed; about 47% of causally allowed weights were negative in the cross-entropy run. The penalty reduces the large norm observed in the unpenalized energy run. The paper's norm result is an *expected* scaling statement under its assumptions, not a guarantee that every trained model's observed norm stays below `sqrt(N)`.

A no-position control also ran: softmax cross-entropy scored 686 / 615, fixed cubic 660 / 596, learned cubic 646 / 593. Position-aware results are the main comparison because positions matter in language and are used by the paper's transformer models. The no-position results and all other ablations are saved in the JSON files.

## Combining polynomial powers

A follow-up tested the user's proposed **sum of powers in one attention activation**, `P(s)=s³+s²`, using the same fixed `1/sqrt(64)` scale and cross-entropy protocol. This is a mixed polynomial applied to each query–key score, rather than two attention layers. A separate diagnostic variant subtracts one from the squared term: `s³+s²−1`. These mixtures are our follow-up, not a result reported by the paper.

| Attention activation | Seed 20261109 nearby / distant | Seed 20261110 nearby / distant |
|---|---:|---:|
| Softmax | **689 / 625** | **705 / 631** |
| Fixed cubic `s³` | 638 / 588 | 634 / 562 |
| Fixed mixture `s³+s²` | 653 / 579 | 678 / 608 |
| Fixed mixture `s³+s²−1` | 635 / 575 | — |

![Combined polynomial results](tinystories_polynomial_attention_mixtures.png)

Against cubic alone, the direct sum changes the nearby/distant scores by **+15 / −9** in seed 1 and **+44 / +46** in seed 2. Story-bootstrap 95% intervals are **−12 to +44 / −32 to +15** for seed 1 and **+18 to +71 / +21 to +72** for seed 2. The mixture therefore helps substantially in one initialization but has mixed effects in the other. It remains below softmax in both seeds. The `−1` diagnostic is weaker than the direct sum in seed 1.

The plain mixture had mean nearby attention Frobenius norm **13.84** and **10.17** and negative-weight fraction **4.4%** and **3.3%** in the two seeds, versus **13.29** and **9.18** with about **47%** negative weights for fixed cubic. The square term supplies positive attention even for small negative scores. Coefficients were fixed at one; this experiment does not establish whether learned coefficients or other power combinations would perform better.

### Adding a quartic term

The next direct sum was `P(s)=s²+s³+s⁴`, with all three coefficients fixed at one. This follow-up kept the same architecture, stories, queries, seeds, 30-epoch budget, and development selection. A one-seed exploratory run also learned a **single overall scale** for the three-term sum; it did not learn separate coefficients.

| Attention activation | Seed 20261109 nearby / distant | Seed 20261110 nearby / distant |
|---|---:|---:|
| Two terms, `s²+s³` | **653 / 579** | **678 / 608** |
| Three terms, `s²+s³+s⁴` | 642 / 571 | 654 / 573 |
| Three terms, learned overall scale | 646 / 567 | — |

![Quartic addition results](tinystories_polynomial_attention_quartic.png)

The fixed three-term sum changes correct counts by **−11 / −8** in seed 1 and **−24 / −35** in seed 2 relative to the two-term sum. Paired story-bootstrap 95% intervals are **−36 to +13 / −33 to +16** and **−53 to +5 / −65 to −6**, respectively. Thus both observed runs are lower; the clearest paired difference is on the distant slice in seed 2. The learned-scale run scores **−7 / −12** relative to the fixed two-term sum in seed 1.

This particular polynomial is **never negative**: `s²+s³+s⁴ = s²(1+s+s²)`, and `1+s+s² > 0` for every real `s`. Its measured negative-attention fraction is therefore zero. Mean nearby attention Frobenius norm is **33.81** and **23.18** for the fixed runs, versus **13.84** and **10.17** for the two-term runs. The learned-scale three-term run has norm **33.49** at its selected checkpoint; its scale fell from **0.125** to **0.0896**. These measurements show that adding a quartic term with coefficient one changes both sign behavior and magnitude. They do not isolate which change caused the accuracy loss, and they do not rule out other coefficients.

### Adding a fifth-power term

The next direct sum, `P(s)=s²+s³+s⁴+s⁵`, again gives each term coefficient one and uses fixed `1/sqrt(64)` scaling. The same two seeds, data, training budget, and checkpoint selection were used.

| Attention activation | Seed 20261109 nearby / distant | Seed 20261110 nearby / distant |
|---|---:|---:|
| Powers 2–3 | **653 / 579** | **678 / 608** |
| Powers 2–4 | 642 / 571 | 654 / 573 |
| Powers 2–5 | 626 / 564 | 637 / 565 |

![Fifth-power addition results](tinystories_polynomial_attention_quintic.png)

Relative to powers 2–4, adding `s⁵` changes correct counts by **−16 / −7** in seed 1 and **−17 / −8** in seed 2. The paired story-bootstrap 95% intervals are **−42 to +9 / −30 to +17** and **−44 to +11 / −38 to +23**, so those individual paired comparisons do not establish a reliable difference. Relative to powers 2–3, the seed-2 gaps are **−41 / −43**, with intervals **−70 to −12 / −74 to −14**.

Unlike powers 2–4, the five-power sum can be negative: `P(s)=s²(1+s)(1+s²)` is negative only for `s < −1`. At the selected checkpoints, just **1.96%** and **1.72%** of causally allowed weights are negative in seeds 1 and 2. Nearby attention Frobenius norm rises to **60.37** and **54.40**, from **33.81** and **23.18** for powers 2–4. The fixed fifth-power addition therefore restores only a small fraction of negative weights while increasing magnitude. This tests the literal sum, not separately learned term coefficients or a rescaled fifth-power coefficient.

### Removing the square term from powers 2–5

To test `P(s)=s³+s⁴+s⁵`, we kept all other settings and both seeds fixed. Algebraically, `P(s)=s³(1+s+s²)`, so its sign matches `s`: unlike the powers 2–5 sum, negative query–key scores always receive negative attention weights.

| Attention activation | Seed 20261109 nearby / distant | Seed 20261110 nearby / distant |
|---|---:|---:|
| Cubic `s³` | 638 / 588 | 634 / 562 |
| Powers 2–3 | **653 / 579** | **678 / 608** |
| Powers 2–5 | 626 / 564 | 637 / 565 |
| Powers 3–5 | 640 / 566 | 608 / 544 |

![Removing the square term](tinystories_polynomial_attention_drop_square.png)

Removing `s²` from powers 2–5 changes correct counts by **+14 / +2** in seed 1 and **−29 / −21** in seed 2. Paired story-bootstrap 95% intervals are **−11 to +39 / −22 to +26** and **−53 to −5 / −49 to +8**, respectively. The sign fraction returns to **48.84%** and **47.16%** negative, but the nearby attention Frobenius norms remain large at **60.52** and **38.08**. The result is therefore sensitive to training seed; restoring signed weights alone did not consistently improve held-out prediction in this fixed-coefficient, fixed-scale setup.

### Keeping only the fourth and fifth powers

The next experiment tests `P(s)=s⁴+s⁵` with the same fixed coefficients and `1/sqrt(64)` scaling, two seeds, training budget, and held-out queries. Since `P(s)=s⁴(1+s)`, it is negative only when `s < −1`.

| Attention activation | Seed 20261109 nearby / distant | Seed 20261110 nearby / distant |
|---|---:|---:|
| Cubic `s³` | 638 / 588 | 634 / 562 |
| Powers 3–5 | 640 / 566 | 608 / 544 |
| Powers 4–5 | 627 / 544 | 611 / 557 |

![Fourth- and fifth-power results](tinystories_polynomial_attention_45.png)

Relative to powers 3–5, powers 4–5 changes correct counts by **−13 / −22** in seed 1 and **+3 / +13** in seed 2. Paired story-bootstrap 95% intervals are **−37 to +12 / −51 to +6** and **−21 to +27 / −16 to +43**. These comparisons do not establish a consistent difference. At the selected checkpoints, only **2.43%** and **1.57%** of causally allowed weights are negative, while nearby attention Frobenius norms are **141.66** and **63.33**. The direct high-power sum remains well below matched softmax attention and does not improve reliably on powers 3–5.

## Reproduce and verify

From the repository root, install `experiments/sparse_associative_memory/requirements_polynomial_attention.txt`. The dataset and tokenizer are fetched on first run and cached in the ignored `work/` directory. With `D=experiments/sparse_associative_memory`:

```bash
D=experiments/sparse_associative_memory
python "$D/tinystories_polynomial_attention.py" \
  --sample-cache "$D/work/tinystories_sample_3072_val128.json" \
  --tokenizer-cache "$D/work/tokenizer" \
  --external-test-cache "$D/work/tinystories_validation_10000_80.json" \
  --codebook-checkpoint "$D/tinystories_learned_state_3072_r2_model.npz" \
  --attention cubic --learned-scale --positional --epochs 30 --seed 20261109 \
  --output "$D/work/recheck_results.json" --model-output "$D/work/recheck_model.pt"
python "$D/verify_tinystories_polynomial_attention.py" \
  --sample-cache "$D/work/tinystories_sample_3072_val128.json" \
  --tokenizer-cache "$D/work/tokenizer" \
  --external-test-cache "$D/work/tinystories_validation_10000_80.json"
python "$D/summarize_tinystories_polynomial_attention.py"
python "$D/plot_tinystories_polynomial_attention.py"
```

Use `--attention softmax` for the attention control, `--attention mixed23` for `s³+s²`, `--attention mixed234` for `s²+s³+s⁴`, `--attention mixed2345` for `s²+s³+s⁴+s⁵`, `--attention mixed345` for `s³+s⁴+s⁵`, `--attention mixed45` for `s⁴+s⁵`, and `--attention mixed23_centered` for `s³+s²−1`; `--objective energy_poly_topk2` and optionally `--attention-norm-penalty .001` select the energy extensions. The verifier reloads all 28 saved checkpoints, reproduces their predictions, and checks that future-token changes cannot alter earlier outputs. The sequence is bounded at 64 tokens and the attention matrix is dense, so this experiment does **not** establish context-independent per-token cost or long-context performance.
