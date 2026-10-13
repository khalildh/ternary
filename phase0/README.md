# Phase 0: baselines at ~100M parameters

All runs use the same ~91M-parameter Llama-style decoder (768 dim, 12 layers, 12 heads, SwiGLU 2048, RoPE, tied embeddings) trained on TinyStories with an 8192-token BPE tokenizer. Every run sees the same data in the same order.

| run | weights | optimizer state | schedule |
|---|---|---|---|
| `float-adamw` | fp32 | AdamW, fp32 m and v (8 B/param) | cosine, lr 6e-4, wd 0.1 |
| `float-adamw8` | fp32 | AdamW, block-wise 8-bit m and v (~2 B/param) | cosine, lr 6e-4, wd 0.1 |
| `float-lion` | fp32 | Lion, bf16 momentum (2 B/param) | cosine, lr 1.5e-4, wd 0.5 |
| `ternary-bitnet` | fp32 latent, ternarized on the forward pass (BitNet b1.58) | AdamW, fp32 (8 B/param) | two-stage LR, wd 0.1 then off (2B4T recipe) |

Matmuls run in bf16 with fp32 master weights and an fp32 residual stream. `ternary-bitnet` quantizes activations to int8 per token and adds the subln RMSNorms from 2B4T. Simulated ternary is not faster than float here; the dense matmul still runs.

## Usage

```sh
uv run python -m phase0.data                                # download, tokenizer, encode (~10 min, ~1 GB of tokens)
uv run --with pyarrow python -m phase0.web_data fineweb-edu # web text instead: then --corpus fineweb-edu (docs/web_data.md)
uv run python -m phase0.train --run float-adamw --bench 20  # throughput and peak memory only
uv run python -m phase0.train --run float-adamw             # 50M tokens by default (--tokens)
uv run python -m phase0.compare                             # table + runs/compare.png
```

Each run writes `runs/<name>/` with `config.json`, `log.jsonl` (train loss every 25 steps, plus eval rows), `summary.json` and `model.safetensors`.

## Metrics

- **val loss / perplexity** on the first 512K tokens of the validation split.
- **train time**: excludes evaluation.
- **peak memory**: MLX's peak allocation for the whole process.
- **bytes/param**: weights + gradients + optimizer state, measured from the arrays themselves. The two-axis comparison from the critique (equal memory, equal wall-clock) is built on these.
- **ternary only**: fraction of trits that changed between evals (overall and per layer), and the fraction of zero trits. Phase 1 needs these numbers as a reference.

## Notes

- `AdamW8bit` follows Dettmers et al. 2021 in spirit, not exactly: m is int8 with a per-256-block absmax scale; v is stored as uint8 in the log2 domain with a per-block range, instead of their dynamic quantization map. Tensors under 4096 elements keep fp32 state.
- Gradients are materialized at full fp32 size in every run (4 B/param). Fusing them away is out of scope for Phase 0.
