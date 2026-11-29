# Dense trilinear FFN comparison

The integer reference compares two dense trilinear FFNs with the saved
12×12 bilinear outer-product baseline. Each trilinear FFN projects three
separately normalized code branches and uses every product `x_i y_j z_k`.
The 5-code and 6-code models are both run because no integer code width gives
exactly the bilinear baseline's FFN parameter count.

| Model | Codes per branch | FFN weights per layer | Total parameters |
| --- | ---: | ---: | ---: |
| Bilinear outer | 12×2 | 10,752 | 70,976 |
| Dense trilinear 5 | 5×3 | 8,960 | 67,392 |
| Dense trilinear 6 | 6×3 | 14,976 | 79,424 |

The benchmark uses the same byte-level TinyStories data split, 64-wide two-layer
model, 4 attention heads, batch of four 64-byte windows, 4,000 steps,
1,024,000 training tokens, 400 warmup steps, and first 32,768 validation
bytes as the saved long-run bilinear result. Seed 0 and sampled windows are
identical. The bilinear result was reused, not rerun. Trilinear runs were
executed one at a time. Initialization is float; training forward, backward,
updates, and loss use the integer reference.

| Model | Seed 0 held-out loss (nats/byte) |
| --- | ---: |
| Bilinear outer | 1.50692 |
| Dense trilinear 5 | 1.55282 |
| Dense trilinear 6 | **1.48339** |

The 6-code dense trilinear model beats the bilinear outer baseline by 0.02352
nats per byte on this seed, but uses 8,448 more total parameters (11.9%). The
5-code model is 0.04590 worse and uses 3,584 fewer parameters (5.0%). The
initial first-layer FFN output RMS on the same byte window was 0.07978 for
bilinear outer, 0.08291 for trilinear 5, and 0.07715 for trilinear 6.

These are single-seed results from a small model and one validation span.
The dense trilinear variants are not equal-parameter comparisons: 5 codes is
under the baseline budget and 6 codes is over it. CPU reference timings do
not predict GPU performance. This first comparison alone cannot establish
whether a trilinear FFN is better at matched parameters or compute.

## Exact-parameter bilinear controls

Two nearly dense bilinear FFNs were added to match the trilinear models exactly.
The 11-code control keeps 118 of 121 possible pairs, omitting three diagonal
entries. The 15-code control keeps 204 of 225 pairs, omitting seven diagonal
entries and seven symmetric off-diagonal pairs. The omitted columns are fixed
before training. Each control uses the same initialization scale adjusted for
its active pair count. Their first-layer FFN output RMS on the same byte window
was 0.08039 and 0.07950, respectively, compared with 0.08291 and 0.07715 for
their trilinear counterparts. Integer logits, loss, and gradients match a full
bilinear tensor with omitted columns zero, bit for bit.

Both controls used the same seed 0, 4,000-step integer training setup, one
model at a time. The trilinear models and the earlier full outer baseline were
not rerun.

| Total parameters | Dense trilinear | Matched bilinear | Trilinear minus bilinear |
| ---: | ---: | ---: | ---: |
| 67,392 | 1.55282 (5 codes) | **1.52737** (11 codes) | +0.02545 |
| 79,424 | **1.48339** (6 codes) | 1.51117 (15 codes) | -0.02778 |

At the smaller budget bilinear wins; at the larger budget trilinear wins on
this seed. This is not evidence of a general crossover: there is only one
seed, the architectures differ in both polynomial order and code width, and
the bilinear controls omit a small fixed set of interactions. Multiple seeds
and a hardware compute comparison are needed for a broader conclusion.

To reproduce either new run:

```sh
uv run python experiments/integer_outer_vs_diag.py --mode tri5 \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 4000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
uv run python experiments/integer_outer_vs_diag.py --mode tri6 \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 4000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
uv run python experiments/integer_outer_vs_diag.py --mode bi5match \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 4000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
uv run python experiments/integer_outer_vs_diag.py --mode bi6match \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 4000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
```
