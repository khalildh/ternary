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
not predict GPU performance. This test cannot establish whether a trilinear
FFN is better than a bilinear one at matched parameters or compute.

To reproduce either new run:

```sh
uv run python experiments/integer_outer_vs_diag.py --mode tri5 \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 4000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
uv run python experiments/integer_outer_vs_diag.py --mode tri6 \
  --text-path /path/to/TinyStoriesV2-GPT4-valid.txt \
  --steps 4000 --batch 4 --length 64 --eval-tokens 32768 --seed 0
```
