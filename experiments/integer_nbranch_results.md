# Integer FFNs with two, three, and four code branches

This experiment compares factorized products of matching coordinates across
two, three, or four independently normalized code branches. Each factorized
feature is `prod_b code[b, r]`, followed by a learned output matrix. A separate
four-branch model uses the **full** outer product of all code tuples.

| Mode | Codes per branch | Products per output | FFN weights per layer | Total parameters |
| --- | ---: | ---: | ---: | ---: |
| Factorized 2 | 60 | 60 | 11,520 | 72,512 |
| Factorized 3 | 45 | 45 | 11,520 | 72,512 |
| Factorized 4 | 36 | 36 | 11,520 | 72,512 |
| Full outer 4 | 5 | 625 | 41,280 | 132,032 |
| Matched bilinear outer | 25 | 595 of 625 | 41,280 | 132,032 |
| Bilinear + small full outer 4 | 23 + 3 | 506 pairs + 81 quadruples | 41,280 | 132,032 |

All runs use the integer reference trainer, two 64-wide layers, four attention
heads, byte-level TinyStories data, a 90/10 training/validation split, batch
four, length 64, 1,000 steps (256,000 byte tokens), 100 warmup steps, and the
first 32,768 held-out bytes for validation. The three modes use the same seed's
attention and embedding initialization and sampled training windows. All runs
were executed sequentially. Float is used only for offline weight
initialization; training forward, backward, update, and loss are integer.

The output weight initialization is scaled for the number and degree of active
products. Factorized 4 also assigns its product an extra three bits of integer
scale and initializes the output weights eight times smaller. This keeps its
first-step C-to-feature activation gradients inside int32; the unadjusted
version clipped 558 values on the representative seed-0 batch. With this
adjustment, the first step had zero counted saturation in all three
factorized modes. Their first-layer FFN output RMS on that batch was 0.08389,
0.08432, and 0.07880 for two, three, and four branches. The full-outer
5-code and matched bilinear models had zero counted saturation on their
representative first steps.

The full four-way model carries eight guard bits in its integer feature scale
through the output multiplier and removes them after multiplication. Without
these guard bits, early rounding made its output differ by about 67% relative
RMS from a direct calculation using the quantized codes and weights. With the
guard bits, the difference is about 0.2% for five codes per branch. The table
below uses only the corrected full-outer runs.

| Seed | Factorized 2 loss | Factorized 3 loss | Factorized 4 loss | Full outer 4 loss | Matched bilinear loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.68331 | 1.77098 | 1.87805 | **1.82177** | 1.82437 |
| 1 | 1.70770 | 1.77821 | 1.84357 | **1.64944** | 1.68368 |
| 2 | 1.68362 | 1.73030 | 1.83971 | 1.67814 | **1.66391** |
| **Mean** | **1.69154** | **1.75983** | **1.85378** | **1.71645** | **1.72399** |

Among the 72,512-parameter factorized models, two branches have the lowest
loss on all three seeds. At 132,032 parameters, the full four-way model beats
its matched bilinear control by 0.00754 mean loss, with a split two-to-one seed
record. Both larger models trail the smaller factorized two-branch model on
mean loss. The bilinear control uses 595 of 625 pairs, omitting a fixed
symmetric set of 30. This small byte-level test does not establish a general
ranking for model sizes, training duration, or GPU execution.

The generic factorized two-branch path matches the existing elementwise
integer reference bit for bit in logits, loss, and gradients. The matched
bilinear path matches a masked full bilinear tensor bit for bit. The full
four-branch path has forward/backward, sign-dependence, and direct numerical
output tests.

## Bilinear core plus a small full four-way component

The hybrid uses two 23-code branches for a bilinear core with 506 of 529
cross-pairs, plus four independent 3-code branches for all 81 quadruples.
The 23 excluded pairs form a fixed symmetric mask. The two components share
the output projection and add their integer outputs to the residual. Their
projection and output weights total `(2*23 + 4*3 + 506 + 81)*64 = 41,280`
per layer, matching the two controls above. The four-way part uses 93 of the
645 FFN weight units, about 14%. All three seeds were trained sequentially
with the same setup and saved controls above; none of the controls was rerun.

| Seed | Hybrid loss | Full outer 4 loss | Matched bilinear loss |
| ---: | ---: | ---: | ---: |
| 0 | **1.70671** | 1.82177 | 1.82437 |
| 1 | 1.82263 | **1.64944** | 1.68368 |
| 2 | 1.71232 | 1.67814 | **1.66391** |
| **Mean** | 1.74722 | **1.71645** | 1.72399 |

The hybrid wins seed 0 but has higher mean loss than either equal-parameter
control. This three-seed, short byte-level run does not support a performance
gain from adding a small four-way component to this bilinear core. It also
does not rule out other splits, training lengths, or tasks. A focused test
checks the parameter count, gradients through all six branches and both
output blocks, component ablation, and direct quantized integer arithmetic.

Reproduce a seed by changing `--mode` among `rank2`, `rank3`, `rank4`,
`full4_5`, `bi4fullmatch`, and `biquad`, and `--seed` among 0, 1, and 2:

```sh
uv run python experiments/integer_outer_vs_diag.py --mode rank2 \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 1000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
```
