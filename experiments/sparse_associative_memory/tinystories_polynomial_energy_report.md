# Polynomial-margin energy training

The [polynomial-attention paper](https://arxiv.org/abs/2410.18613) replaces softmax **over context positions** with scaled polynomial weights. This experiment asks a narrower question: can a polynomial, unnormalized **next-token energy loss** train our existing sparse-code rolling-state reader? These are different operations. The test keeps the same causal rolling state, sparse token codebook, two recent-token roles, and candidate score as the [energy probe](tinystories_energy_report.md), while changing only its training loss.

For cue `z_t`, candidate sparse code `c_v`, target token `y`, and margin `m=1`:

```text
score(v|t) = z_t · c_v / sqrt(5)
E(v|t) = -score(v|t)
violation(v) = max(0, m + score(v|t) - score(y|t))
loss_p = mean_over_competitors(violation(v)^p / p)
```

The correct token is excluded from the competitor set. Prediction still picks the lowest-energy token. Degrees **2** and **3** were tested with (a) all other vocabulary tokens and (b) the 16 strongest wrong tokens. The top-16 set is selected by score on each training example; it is not a combination of model rankings. No exponentiation or probability normalization is used in the polynomial training loss. Dividing by the number of competitors keeps its average gradient scale controlled. This is **not** the paper's `1/sqrt(N)` attention scaling: that factor applies to an attention matrix over sequence positions, while this loss averages over output vocabulary candidates.

## Protocol

The model uses the same first **3,072 TinyStories train stories**, first-64-token prefixes, fixed GPT-2 token codes, 480 development queries, and two separate 1,600-query held-out slices as the earlier reader. Training uses Adam with learning rate 0.003, batches of 16 stories, and up to 30 epochs. The selected checkpoint maximizes development top-one accuracy, using development cross-entropy only to break ties. The strongest quadratic top-16 option is repeated with code/train seed 20261110; the other polynomial losses use seed 20261109. The independent trigram and prior softplus/softmax readers supply matched comparisons only. All predictions are produced by one model at a time.

## Results

Top-one correct out of **1,600**, seed 20261109:

| Training loss | Nearby | Distant |
|---|---:|---:|
| Quadratic, all wrong tokens | 495 | 443 |
| Cubic, all wrong tokens | 462 | 418 |
| **Quadratic, top 16 wrong tokens** | **652** | **586** |
| Cubic, top 16 wrong tokens | 651 | 588 |
| Prior top-16 softplus energy | 635 | 584 |
| Independent trigram backoff | 667 | 618 |
| Full-vocabulary softmax reader | 744 | 656 |

![Polynomial energy accuracy](tinystories_polynomial_energy_graph.png)

The quadratic top-16 loss beats the prior top-16 softplus loss by **17/1,600** nearby and **2/1,600** distant in the first seed. Paired story-bootstrap differences are **+1.06 percentage points** (95% interval **+0.13 to +2.00**) nearby and **+0.13** (**−0.94 to +1.19**) distant. The cubic top-16 loss is effectively tied with quadratic: **−1 nearby, +2 distant** correct, with paired intervals spanning zero. Moving from all competitors to the top 16 has a much larger effect than changing the polynomial degree.

In the second seed, quadratic top-16 gets **650/584**, versus softplus top-16 **655/591**, trigram **667/618**, and softmax **731/645**. The paired quadratic-minus-softmax differences are **−5.06 percentage points** (95% interval **−6.69 to −3.44**) nearby and **−3.81** (**−5.56 to −2.00**) distant. In the first seed they are **−5.75** (**−7.50 to −4.00**) and **−4.38** (**−5.81 to −2.94**). Thus polynomial energy training works and the focused quadratic variant is competitive with the earlier softplus energy loss, but both remain below full-vocabulary softmax on these held-out slices. The second-seed quadratic-versus-softplus intervals span zero on both slices.

All five new selected checkpoints reproduce their saved per-query predictions, and changing future tokens leaves earlier cue representations unchanged. Finite-difference checks agree with the quadratic and cubic energy-loss gradients. Result JSON files record dataset/tokenizer revisions, hashes, seeds, epoch histories, selected checkpoints, model size, and per-query predictions. Each reader has about **1.00 MiB** of float32 learned state/readout weights, excluding tokenizer and sparse codebook.

## Interpretation and boundary

An unnormalized polynomial ranking loss is possible for this memory, and focusing it on difficult alternatives matters substantially. The tested loss is **not polynomial attention**. The paper's mechanism would first form a context vector with something like

```text
h_t = (1 / sqrt(t)) * sum_(i<=t) ((q_t · k_i) / sqrt(d))^3 * v_i
E(y | h_t) = -h_t · c_y
```

and could then use a polynomial energy loss for candidate tokens. That architecture would need learned query/key/value maps and an explicit test of context aggregation. A dense exact third-order running moment would be costly; a low-rank or sketched state would be needed to keep memory bounded. No such attention layer was trained here, and the paper's norm guarantee should not be transferred to our correlated sparse-token stream without measurement.

The top-16 variants still score the entire fixed vocabulary to find hard competitors. These runs do not establish faster training or generation, useful 4,096-token recall, or better performance than attention models. The validation stories have been reused in this research series, so the comparisons are exploratory; the paired intervals describe variation among these 80 tested stories, not uncertainty over all training corpora.

## Reproduce

From this directory, after installing `requirements.txt` into `work/venv`:

```sh
work/venv/bin/python tinystories_learned_state_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --recent 2 --epochs 30 --seed 20261109 \
  --objective energy_poly_topk2 --negatives 16 --margin 1 \
  --output work/poly_energy_results.json --model-output work/poly_energy_model.npz
work/venv/bin/python summarize_tinystories_polynomial_energy.py
work/venv/bin/python plot_tinystories_polynomial_energy.py
work/venv/bin/python verify_tinystories_learned_state.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json
```

Use `--objective energy_poly_topk3` for cubic top-16, or `energy_poly2`/`energy_poly3` for all-competitor losses. The summary, graph, and verifier read the committed snapshots; the training command writes into ignored `work/` so existing snapshots remain intact.
