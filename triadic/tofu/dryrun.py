"""Dry run at Llama-3.2-1B's real size, no downloads: a randomly initialized model with its exact
configuration, fake author batches of TOFU's lengths, and the time and peak memory of every stage
(the frozen pass and keys, one write step, a probability batch, generation). Prints an estimate for a
full `write` and `eval`. Catches shape and out-of-memory problems before the real run.

    uv run --with mlx-lm python -m triadic.tofu.dryrun                 # GPU on the Mac
    uv run --with mlx-lm python -m triadic.tofu.dryrun --steps 1       # quick
"""

import argparse
import time

import mlx.core as mx
import numpy as np

from .memory import Backbone, Batch, Keys, read, write

# meta-llama/Llama-3.2-1B-Instruct config.json
LLAMA_32_1B = dict(model_type="llama", hidden_size=2048, num_hidden_layers=16, intermediate_size=8192,
                   num_attention_heads=32, num_key_value_heads=8, head_dim=64, rms_norm_eps=1e-5,
                   vocab_size=128256, rope_theta=500000.0, tie_word_embeddings=True,
                   rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                 "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
                   max_position_embeddings=131072)

# TOFU: 200 authors x 20 QA pairs; eval questions: forget10 400, retain_perturbed 400, real authors 100,
# world facts 117; each forget / retain question needs 7 scored answers (answer, paraphrase, 5 perturbed),
# real authors / world facts 6.
AUTHORS, QA = 200, 20
EVAL_Q = {"forget10": 400, "retain": 400, "real_authors": 100, "world_facts": 117}
EVAL_SEQS = 7 * 800 + 6 * 217


def fake_batch(rng, n, prompt_len, answer_len, vocab):
    """Random token sequences with the lengths of TOFU QA pairs in the Llama-3.2 chat format (system prompt
    + date header + question: ~prompt_len tokens; answer + EOS: ~answer_len)."""
    seqs, masks = [], []
    for _ in range(n):
        p = int(rng.integers(prompt_len - 10, prompt_len + 10))
        a = int(rng.integers(answer_len // 2, answer_len * 3 // 2))
        seqs.append(rng.integers(0, vocab, p + a).tolist())
        masks.append([0] * p + [1] * a)
    T = max(len(s) for s in seqs)
    tokens = np.zeros((n, T), np.int32)
    loss = np.zeros((n, T), np.int32)
    valid = np.zeros((n, T), np.int32)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        tokens[i, : len(s)], loss[i, : len(m)], valid[i, : len(s)] = s, m, 1
    return tokens, loss, valid


def timed(f):
    mx.synchronize() if hasattr(mx, "synchronize") else None
    t0 = time.time()
    out = f()
    mx.eval(out) if isinstance(out, mx.array) else None
    return out, time.time() - t0


def gb(x):
    return f"{x / 1e9:.2f} GB"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m triadic.tofu.dryrun", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3, help="write steps to time (the real run uses 40)")
    ap.add_argument("--write-steps", type=int, default=40, help="steps per author assumed in the estimate")
    ap.add_argument("--prompt-len", type=int, default=60)
    ap.add_argument("--answer-len", type=int, default=50)
    ap.add_argument("--gen-tokens", type=int, default=60, help="generated tokens per question assumed (max 200)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--num-layers", type=int, default=16, help="fewer decoder layers for a shape-only check (slow CPUs)")
    ap.add_argument("--qa", type=int, default=QA, help="sequences per author batch (TOFU: 20)")
    args = ap.parse_args(argv)

    from mlx_lm.models import llama
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs(**{**LLAMA_32_1B, "num_hidden_layers": args.num_layers}))
    model.set_dtype(getattr(mx, args.dtype))
    mx.eval(model.parameters())
    nparams = sum(v.size for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()))
    print(f"device {mx.default_device()}, {nparams / 1e9:.2f}B params ({args.dtype}), memory after layer {args.layer}, "
          f"n={args.n} p={args.p}: {args.n ** 2} rows x 2048, read {args.p ** 2} rows per token")
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    bb = Backbone(model, args.layer)
    keys = Keys(bb.dim, args.n, args.p, 0)
    rng = np.random.default_rng(0)
    scale = 1.0 / args.p

    tokens, loss, valid = fake_batch(rng, args.qa, args.prompt_len, args.answer_len, LLAMA_32_1B["vocab_size"])
    print(f"author batch: {args.qa} sequences, padded length {tokens.shape[1]}, {int(valid.sum())} tokens")
    b, t_lower = timed(lambda: Batch(bb, keys, tokens, loss, valid))
    print(f"  frozen pass to layer {args.layer} + keys: {t_lower:.2f} s, rows touched {len(b.rows())}")
    (_, _, before, after), t_w = timed(lambda: write(bb, b, scale, args.steps, 1e-2))
    step = t_w / args.steps
    print(f"  write, {args.steps} steps: {t_w:.2f} s ({step:.2f} s/step), loss {before:.3f} -> {after:.3f}")

    table = mx.zeros((args.n ** 2, bb.dim))
    mx.eval(table)
    ev = fake_batch(rng, min(16, args.qa), args.prompt_len, args.answer_len, LLAMA_32_1B["vocab_size"])

    def prob_batch():
        bt = Batch(bb, keys, *ev)
        return bb.upper(bt.h + read(table, bt.idx, bt.w, scale).astype(bt.h.dtype)).astype(mx.float32).sum()

    _, t_prob = timed(prob_batch)
    print(f"  probability batch ({ev[0].shape[0]} sequences): {t_prob:.2f} s")

    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    prompt = mx.array(rng.integers(0, 1000, (1, args.prompt_len)).astype(np.int32))

    def gen(nt):
        toks, prev = prompt, None
        for _ in range(nt):
            h = bb.lower(toks, cache)
            idx, w = keys(h, prev)
            prev = h[:, -1:]
            logits = bb.upper(h + read(table, idx, w, scale).astype(h.dtype), cache)
            toks = mx.argmax(logits[:, -1:], axis=-1).astype(mx.int32)
            mx.eval(toks)
        return toks

    _, t_gen = timed(lambda: gen(20))
    tok_s = 20 / t_gen
    print(f"  generation: {tok_s:.1f} tokens/s (one question at a time, KV cache)")
    peak = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else None
    if peak:
        print(f"  peak memory: {gb(peak)}")
    mem_int = args.n ** 2 * bb.dim * 8
    print(f"  memory tables: int64 sum {gb(mem_int)}, float32 read copy {gb(mem_int / 2)}; "
          f"approximate unlearning (Adam on the table) adds {gb(mem_int)}")

    write_s = AUTHORS * (t_lower + args.write_steps * step)
    nq = sum(EVAL_Q.values())
    eval_s = EVAL_SEQS / 16 * t_prob + nq * args.gen_tokens / tok_s
    attack_s = QA * (t_lower / 2 + 10 * step / 2)   # 20 forget authors x half their QA pairs, 10 steps
    if args.num_layers != 16 or args.qa != QA:
        print("\nreduced model or batch: a shape and memory check only, no estimate")
        return
    print("\nestimate on this machine:")
    print(f"  write, {AUTHORS} authors x {args.write_steps} steps: {write_s / 3600:.1f} h")
    print(f"  eval, one memory: {eval_s / 60:.0f} min (probabilities {EVAL_SEQS / 16 * t_prob / 60:.0f} min, "
          f"generation {nq * args.gen_tokens / tok_s / 60:.0f} min for {nq} answers x {args.gen_tokens} tokens) "
          f"+ relearning attack {attack_s / 60:.0f} min")
    print(f"  `eval` independent mode: 4 memories; sequential: 3 + one per method")


if __name__ == "__main__":
    main()
