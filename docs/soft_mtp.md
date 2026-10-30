# Multi-token prediction and Soft-MTP on the integer hybrid

Multi-token prediction (MTP) heads for the integer hybrid, in two training modes: plain MTP (cross-entropy
against the data) and Soft-MTP (Teoh 2026, "Multi-Token Prediction Done Right", arXiv 2610.38331,
github.com/JaydenTeoh/Soft-MTP). The spec is `tern/intref_mtp.py`. The trainer is `examples/hybrid_int_mtp.tern`,
which uses the CPU tensor code of `examples/hybrid_int_model.tern` and matches the spec bit for bit
(`tests/test_mtp.py`: step lines, every state tensor, the evaluation and the acceptance counts; interpreted and compiled).

## The heads

There are K sequential one-layer blocks, in the style of DeepSeek-V3's MTP modules, built from this model's primitives.
At row t, block k reads

    x_k = satc(embed(tok[t + k]) + y_{k-1})          y_0: the trunk's final residual stream (before its final norm)

and runs one hybrid layer (attention with ternary K / V and a triadic FFN). Then its own final norm and the trunk's tied
head E predict `tgt[t + k]`, the token k + 1 ahead. Rows past the window and rows with masked targets get target
`IGNORE`. Each block is a `Trainer` of `NL = 1` whose E is the trunk's own tensor. E is stepped once, by the trunk,
with the trunk's gradient and the blocks' gradients summed. A new block starts as a copy of the trunk's last layer and
final norm. Each block has its own PRNG streams: its seed is `seed + (2^24 + 4096 k) 2^32`, which cannot collide with
the trunk's streams.

The loss is `L_NTP + lam / K sum_k CE_k`, where every loss is a sum over rows. The blocks' dlogits are scaled by
`w = lam // K` (Q16). One clipping norm covers the trunk and the blocks, with E counted once, over the trunk's N rows.

## Soft-MTP in integers

The gradient of block k's cross-entropy with respect to its hidden state splits into two parts:

    E^T (p_k - onehot) = E^T (p_k - q_k)  +  E^T (q_k - onehot)
                         KL self-distillation   residual

Here `q_k` is the trunk's own next-token distribution at row t + k, which predicts the same token. The paper finds
that the residual has low signal-to-noise and works against both next-token and multi-token learning. Soft-MTP gives
the output head E the full cross-entropy gradient, and gives the MTP blocks and the trunk only the KL part.

The paper reaches that split through autograd with a straight-through trick, `h0 += hk.detach() - hk`, because fused
cross-entropy kernels never expose the dlogits. Our backward is written by hand, and it already reads the head's
dlogits twice: once in `lin_dw` (E's gradient) and once in `lin_dx` (h's gradient). So Soft-MTP here is just a
different dlogits for `lin_dx`:

| mode | E's gradient (`lin_dw`) | the block's / trunk's (`lin_dx`) |
|---|---|---|
| plain MTP (`mode=hard`) | `p_k - onehot` | `p_k - onehot` |
| Soft-MTP (`mode=soft`) | `p_k - onehot` | `p_k - q_k` |

Both are Q24 probabilities that the step already computes. `p_k - q_k` is exactly the block's cross-entropy dlogits
minus the trunk's own dlogits at row t + k, because the one-hot terms cancel. The tern trainer computes it that way;
the spec computes it as `kl_loss`'s `ps - pt`, and a test checks that the two agree. Nothing extra is materialized:
the trunk's dlogits are already kept for its own backward.

The hooks are small. `Trainer.forward(x_in=)` / `Trainer.backward` with `f["dlx"]` and `f["dxin"]`, and `shared` and
`update(clip=)` in `tern/intref_hybrid.py`. `HM.set_dlx`, `HM.set_dxin`, `HM.set_shared_e`, `clip_s2` / `gmul_of` and
`cpu_update_g` in `examples/hybrid_int_model.tern`. Unused, they change nothing: `test_k0_is_the_trainer`, and the
existing `tests/test_hybrid_int.py`.

## Running

    uv run python -m tern.compiler examples/hybrid_int_mtp.tern -o build/mtp
    build/mtp train runs/soft data=DIR K=2 mode=soft lam=1.0 vocab=2048 dim=96 layers=3 heads=2 ffn_dk=8 \
        batch=8 seq=128 tokens=2560000 eval_every=500 accept=8

The `val` lines report the trunk's loss and, for each block, its cross-entropy, KL(q_k || p_k) and TV against the
trunk's distribution (teacher-forced), and the top-1 agreement `argmax p_k == argmax q_k`. The final `accept` line
simulates greedy self-speculative decoding exactly: the trunk verifies, the blocks draft K tokens per round, on the
trunk's own greedy continuations of valid prompts. Because the verifier's tokens are known in advance, one forward
gives every draft (`intref_mtp.greedy_accept`).

## What is not done

- **The GPU path.** The Metal kernels have no hooks yet, so `hybrid_int_mtp` runs on the CPU only. The main
  trainer `hybrid_int_train.tern` has no `mtp=` option; its checkpoints, resume, schedules and other options do not
  apply here.
- **A decoder.** There is no decoder that drafts with the blocks: `hybrid_int_gen.tern spec=1` drafts with the
  diffusion mode. The acceptance above is exact for greedy decoding, but nothing yet turns it into wall-clock speed.
- **Model types.** Two-level heads, images, experts, gates and adapters are not supported (`head_cfg` refuses them).

## A first comparison

RESULTS
