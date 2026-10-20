# examples/

tern programs, the tern libraries they import, and a few projects of their own. The top level has all three
side by side, because tern finds `import x` next to the importing file and next to the main file before it tries
`TERN_PATH` and `tern/std/` (`tern/modules.py`), so a program here can import a library here with no setup. Programs
elsewhere that import these libraries (`examples/wire/`, `tests/*.tern`) run with `TERN_PATH=examples`.

```sh
uv run python -m tern examples/demo.tern                    # interpret
uv run python -m tern.compiler examples/demo.tern --run     # compile to examples/demo and run it
```

A compiled program is written next to its source without an extension and is git-ignored (`.gitignore`). Why the
libraries stay here and aren't moved: `docs/organization.md`.

## Libraries (imported by other programs)

| library | what | imported by |
|---|---|---|
| `trit_update` | the integer latent-free trit update (docs/integer_update.md) | 15: `bench_iops`, `dp_train_layers`, `energy_digits`, `energy_ep`, `energy_rbm`, `evo_boost`, `evo_boost_deep`, `int_tensor_trainer`, `sam`, `sam_int`, `wire_graft_train`, `wire/init`, `wire/recover`, `wire/test_init`, `tests/gpu_tu_update.tern` |
| `int_tensor` | the integer training ops on tensors: batched forward, tape | 8: `bench_gpu_ops`, `bench_iops`, `bench_tgpu`, `int_tensor_trainer`, `modelbench_int`, `train_forward_int_tensor`, `tests/gpu_mma.tern`, `tests/gpu_tensor_ops.tern` |
| `attn_model` | float32 attention LM of triadic/train_memory.py on the GPU | 6: `attn_lm`, `chat_attn`, `grpo`, `hybrid_attn_check`, `modelbench_attn`, `nla` |
| `hybrid_model` | the hybrid (ternary K / V attention + triadic FFNs), float32 | 5: `grpo`, `hybrid_attn_check`, `hybrid_int_train`, `hybrid_train`, `nla` |
| `hybrid_kernels` | its float32 GPU kernels | `hybrid_model` |
| `hybrid_int_model` | the integer-only hybrid trainer (docs/integer_hybrid.md) | 5: `edit_eval_hybrid`, `hybrid_int_decode`, `hybrid_int_train`, `modelbench_hybrid`, `tests/hybrid_decode_kernels_check.tern` |
| `hybrid_int_kernels` | its gpu kernels | 5: `hybrid_int_decode`, `hybrid_int_model`, `tests/hybrid_*_check.tern` (3) |
| `hybrid_int_decode` | incremental decoding of the integer hybrid | 4: `edit_eval_hybrid`, `hybrid_int_gen`, `modelbench_hybrid`, `tests/hybrid_decode_kernels_check.tern` |
| `int_params` | the integer SR rule for embeddings, gains, scales | 5: `edit_eval_hybrid`, `hybrid_int_model`, `hybrid_int_train`, `int_tensor_trainer`, `modelbench_hybrid` |
| `int_tensor_trainer` | the float-free trainer as a function (docs/integer_trainer.md) | `train_int_tensor`, `train_tiny_end_to_end` |
| `int_decode` | token-by-token decoding of the integer transformer | `chat_int`, `modelbench_int` |
| `int_gpu` | trainer ops as `gpu parallel for` loops | `bench_gpu_ops` |
| `int_init` | model initialization (port of tern/intref_init.py) | `train_tiny_end_to_end` |
| `chat_gen` | the generation end of the chat harness: options, sampler | 4: `chat_attn`, `chat_int`, `grpo`, `nla` |
| `triadic_memory` | triadic memory on integer tensors | 5: `tri_gen_digits`, `triadic_demo`, `triadic_htm_equations`, `triadic_unlearn`, `vlm_memory` |
| `corpus` | training corpora for the tern trainers (docs/web_data.md) | `hybrid_train`, `train_tiny_end_to_end` |
| `tinystories` | TinyStories text to a uint16 token file | 3: `bpe_train`, `tokenize`, `train_tiny_end_to_end` |
| `bpe_train` | byte-level BPE training | `train_tokenizer` |

## Programs

- **Language:** `demo`, `concurrency`, `parallel`, `parallel_train`, `bitlinear`, `adapt_demo`, `learn_demo`,
  `tparse_dump`.
- **Benchmarks:** `bench_fused_multi`, `bench_gpu_ops`, `bench_iops`, `bench_tensor_gpu`, `bench_tgpu`; model
  benchmarks (docs/modelbench.md): `modelbench_attn`, `modelbench_bigram`, `modelbench_hybrid`, `modelbench_int`,
  `modelbench_compare`.
- **The ternary transformer, forward and decoding:** `forward` (the pre-merge forward check), `forward_int`,
  `forward_int_tensor`, `imodel_tensor`, `chat_int`.
- **Training (integer, float-free):** `train_int_tensor`, `train_forward_int_tensor`, `dp_train_layers`,
  `train_tiny_end_to_end`, `train_tokenizer`, `tokenize`.
- **The hybrid:** `hybrid_train`, `hybrid_attn_check`, `hybrid_int_train`, `hybrid_int_gen`; attention models
  `attn_lm`, `chat_attn`; RL `grpo`; interpretability `nla`; fact editing `edit_eval_hybrid`.
- **Triadic memory:** `triadic_demo`, `triadic_lm`, `triadic_lm_int`, `triadic_predict`, `triadic_unlearn`,
  `triadic_htm_equations`, `tri_gen_digits`, `vlm_memory`.
- **Side projects:** energy-based models `energy_hopfield`, `energy_ep`, `energy_rbm`, `energy_digits`
  (docs/energy.md); gradient-free training `evo_trit_es`, `evo_rl_hybrid`, `evo_boost`, `evo_boost_deep`
  (docs/neuroevolution.md); `sam`, `sam_int` (docs/sam.md); HTM `htm`, `htm_sp` (docs/htm.md); `anomaly_score`
  (docs/anomaly_detection.md); `trit_search` (docs/ternary_search.md); `wire_graft_train` (docs/wire_graft.md).

## Projects

- `wire/`: tern programs as exact ternary-weight nets, no training (docs/wire.md and the other `docs/wire_*.md`).
- `algorithms/`: algorithms where three values are the natural fit (its README).
- `tensor_logic/`: tensor logic, `equations { ... }` (docs/tensor_logic.md).
