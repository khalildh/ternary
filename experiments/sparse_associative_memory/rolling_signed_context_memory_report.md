# Incremental signed context memory

## What changed

This prototype updates one fixed-width context state as each token arrives. The baseline state follows `base_t = roll(base_(t-1), 17) + code(token_t)`. To predict the next token, it adds a signed clipped-cubic adjustment for the **two most recent earlier tokens**, then divides by the square root of context length. Its sparse signed Hebbian memory scores next-token codes. The query/key token codes still have five active trits; no dense Q/K projection or exact context-count table is used.

The rolling baseline includes the whole prefix, while the content-dependent cubic adjustment sees only a fixed recent window. This is a deliberate bounded-work design, **not full polynomial attention over all earlier tokens**. The program checks its incremental state against a reference that rescans the whole prefix for the *same* fixed-window formula.

## Verification and measured work

The incremental and rescanned context vectors agreed exactly on the tested synthetic prefixes of 16, 64, 256, 1,024, and 4,096 tokens at both widths. The benchmark used three repetitions; rolling measurements average 200 successive **predict-and-append** steps per repetition. Full-rescan measurements time one prediction from each starting prefix. These are local Python/NumPy timings, not optimized-kernel benchmarks.

| Width | Context length | Rolling prediction | Full rescan | Rolling-state array |
|---:|---:|---:|---:|---:|
| 64 | 16 | 0.217 ms | 0.272 ms | 512 bytes |
| 64 | 4,096 | 0.207 ms | 18.499 ms | 512 bytes |
| 256 | 16 | 0.187 ms | 0.199 ms | 2,048 bytes |
| 256 | 4,096 | 0.292 ms | 19.077 ms | 2,048 bytes |

At width 64, the five measured rolling times were 0.207–0.220 ms per prediction; at width 256, 0.187–0.322 ms. This supports **roughly context-length-independent work** for this implementation over the measured range. The mathematical work per step is bounded by the fixed state width, the two-token recent window, and the fixed sparse output memory. It does not imply that arbitrary-length context remains distinguishable.

The output memory trained on all 18 toy sentences had 772 nonzero coordinate cells at width 64 and 1,014 at width 256. A packed coordinate-plus-float64 payload would be about 9.3 KB and 12.2 KB respectively, plus token codes; the actual Python dictionaries use more memory. The rolling state itself is a fixed-width integer vector and becomes increasingly dense as context grows.

## Prediction check

With the same leave-one-sentence-out verb test as the earlier signed-baseline experiment, the rolling implementation obtained **8/24 top-one and 19/24 top-three** at width 64, and **4/24 top-one and 18/24 top-three** at width 256. Those figures match the full-scan signed-baseline rule for three-token contexts because the two-token recent window covers all earlier cue tokens there. This confirms the implementation preserved that short-context behavior; it does **not** demonstrate long-context prediction quality.

## Limits exposed by the benchmark

The position operation is a rotation by 17. At width 64 it repeats after **64** steps; at width 256 after **256**. Tokens farther apart by that period can collide in the positional representation. With repeated synthetic inputs, the context-vector L2 norm rose from 2.18 at 16 tokens to 10.33 at 4,096 tokens for width 64, and from 2.18 to 6.16 for width 256. The `1/sqrt(N)` factor did not keep the resulting context-vector norm constant on this correlated stream. This is distinct from bounding the attention-weight matrix's Frobenius norm.

The immediate next research task is to improve long-range state quality while retaining bounded per-token work: better position mixing, multiple timescales, and a held-out long-context prediction task. The current speed result is a computational proof of concept, not a claim of transformer-level language quality.

## Reproduce

With NumPy, Matplotlib, and Hugging Face Transformers installed:

```sh
python rolling_signed_context_memory.py --corpus concept_space_corpus.txt --output rolling_signed_context_memory_results.json --cache-dir ./hf_cache --width 64
python rolling_signed_context_memory.py --corpus concept_space_corpus.txt --output rolling_signed_context_memory_w256_results.json --cache-dir ./hf_cache --width 256
python plot_rolling_context.py --width64 rolling_signed_context_memory_results.json --width256 rolling_signed_context_memory_w256_results.json --output rolling_signed_context_graph.png
```

The script uses the sparse-code helpers saved alongside it. The JSON files contain per-seed prediction rankings, timing repetitions' medians, fixed-state sizes, error checks, and norm measurements.
