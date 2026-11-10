# Factorized higher-order associative memory

The [explicit three-factor experiment](tinystories_trilinear_report.md) showed that making every (F^n) interaction quickly increases storage. This follow-up trains a **CP-style factorization**: it keeps a fixed number of rank channels, multiplies the matching coordinate from each learned factor, and maps those channels to the output. It does not materialize all cross-coordinate combinations.

## Model

The input is the same fixed 768-value cue `x` used in the earlier softmax, bilinear, and trilinear probes: 256 rolling-state values, the newest token's five-trit code, and their fixed circular binding. For interaction order `n` and rank `R`,

```text
a_i = normalize(x U_i)                         i = 1,...,n; U_i is 768 × R
h_r = R^((n-1)/2) × product_i a_i[r]           r = 1,...,R
z = x L + h C                                 L is 768 × 256; C is R × 256
logit(token) = z · sparse_code(token) / sqrt(5)
```

The scale keeps the product vector's typical size near one when factors have roughly uniform coordinates. All `U_i`, `C`, and `L` are trained jointly with full-vocabulary softmax cross-entropy. The linear path is part of this one model; no independently ranked predictions are combined. Target codes and the rolling-state update remain fixed. The backward gradients were checked against numerical differences for orders 2, 3, 4, and 8.

For fixed cue width 768, output width 256, and rank `R`, the float32 weight payload is `4 × (768×256 + n×768×R + R×256)` bytes. It grows **linearly in n** at fixed rank. At rank 32, the measured weights are **0.969 MiB** for two factors, **1.062 MiB** for three, **1.156 MiB** for four, and **1.531 MiB** for eight. A hypothetical *full* width-32 map would need (32^4) interaction features and **1 GiB** for its four-factor output matrix, or (32^8) features and **1 PiB** for eight factors. Those full maps were **not** trained or allocated. The factorized model keeps only 32 rank channels, so it is far less expressive than those full maps. All payload figures exclude the tokenizer, codebook, rolling state, temporary arrays, and runtime overhead.

The factor count here is the order of learned interactions **within the same 768-value cue**. It does not turn eight separate tokens into eight independently addressable roles. The cue still compresses earlier context through the existing rolling-state rule.

## Protocol

The first 192, 768, or 3,072 TinyStories train stories supply the same first-64-token associations as the [previous probes](tinystories_softmax_report.md). Development rows 24–47 provide 480 queries for checkpoint selection by top-one accuracy, with cross-entropy breaking ties. Two disjoint 80-story validation slices, rows 48–127 and 10,000–10,079, provide 1,600 matched positions each. Adam uses learning rate 0.005 and batch size 256. At 3,072 stories, rank-32 orders 2 and 3 and rank-64 order 4 train for 12 epochs; rank-32 order 4 trains for 15, and order 8 for 12. Order-4 rank-32 also runs at 192 and 768 stories and with a second code seed at 3,072 stories. Dataset/tokenizer revisions, hashes, seeds, epoch histories, parameter shapes, and compressed per-query predictions are saved with every result.

## Results

Top-one correct out of **1,600**, seed 20261109, 3,072 training stories. The explicit pair model and linear model are separately trained controls; trigram is an independent baseline.

| Reader | Learned weights | Nearby | Distant |
|---|---:|---:|---:|
| Linear softmax | 0.750 MiB | 622 | 536 |
| Explicit two-factor, F=16 | 1.094 MiB | **649** | **559** |
| Factorized two-factor, R=32 | 0.969 MiB | 641 | 550 |
| Factorized three-factor, R=32 | 1.062 MiB | 638 | 534 |
| Factorized four-factor, R=32 | 1.156 MiB | 641 | 534 |
| Factorized four-factor, R=64 | 1.562 MiB | 616 | 538 |
| Factorized eight-factor, R=32 | 1.531 MiB | 628 | 528 |
| Trigram | separate baseline | 667 | 618 |

![Factorized accuracy by interaction order](tinystories_factorized_graph.png)

At rank 32, factorized **two factors** come close to the explicit pair model: −8 nearby and −9 distant correct. Factorized **four factors** lose 8 nearby and 25 distant against the explicit pair. Paired story-bootstrap differences for four minus explicit pair are **−0.50 percentage points** (95% interval **−1.94 to +0.88**) nearby and **−1.56** (**−2.56 to −0.50**) distant. Increasing rank from 32 to 64 does not recover the gap: the four-factor result changes from **641/534** to **616/538**. The eight-factor model trains and makes predictions at 1.53 MiB of weights, but its **628/528** does not improve accuracy.

The four-factor rank-32 learning curve is **471/393** at 192 stories, **542/447** at 768, and **641/534** at 3,072. With code seed **20261110**, it gets **622/557**, versus **621/560** for the explicit pair and **621/530** for linear softmax. Paired intervals for the four-factor versus explicit pair difference span zero on both slices in this second seed; its distant gain over linear is **+1.69 percentage points** (95% interval **+0.38 to +3.00**). Thus the factorized four-factor reader can retain useful predictive signal, but this test does not show a consistent accuracy gain from increasing factor count.

At the first-seed four-factor selected checkpoint, removing the trained interaction path at evaluation drops accuracy from **641 to 387** nearby and **534 to 366** distant. These ablations show the model uses the rank channels, but the linear and interaction paths co-adapt; ablation scores are not fair substitutes for separately trained controls.

## Interpretation and limits

Factorization resolves the **explicit (F^n) storage growth** in this implementation: parameter count is linear in interaction order at fixed rank. It does so by restricting the interactions to a low-rank sum of coordinate-wise products. The 3,072-story results suggest that rank 32 has enough capacity to come close to the explicit two-factor model, while higher orders are harder to learn or do not add useful information to this fixed rolling cue. More training data, other ranks, regularization, factor selection from distinct roles, and learned token/state codes remain open experiments.

The test slices were reused in this research series, so the accuracy comparison is exploratory. These runs do not establish useful 4,096-token language understanding, generation, integer-quantized training, or deployment speed. Per-query interaction work grows roughly with `n × 768 × R + R × 256` at fixed rank, while scoring all target tokens still grows with vocabulary size.

## Reproduce

Install `requirements.txt` into `work/venv`, then run from this directory:

```sh
work/venv/bin/python tinystories_factorized_probe.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --sample-train-stories 3072 --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --train-stories 3072 --order 4 --rank 32 --epochs 15 \
  --output tinystories_factorized_3072_o4_r32_results.json
work/venv/bin/python summarize_tinystories_factorized.py
work/venv/bin/python plot_tinystories_factorized.py
```

Change `--order` to 2, 3, or 8, `--rank` to 64 for the capacity check, or `--seed` to 20261110 for the second-seed check. The result JSON records the exact epoch count used for each snapshot.
