"""Export an attention model of train_memory.py (--mixer attn, --ffn mlp or tri, any --kv-bits) for
examples/attn_model.tern (the tern GPU forward; examples/modelbench_attn.tern runs it under modelbench), with
MLX's logits as the reference, and compare tern's logits with them.

  export:  python -m triadic.export_attn export RUN OUT [--seqs 4 --len 128]
           OUT/model.npz (weights, cfg = [dim, layers, heads, ffn (0 mlp, 1 tri), ffn width or dk, kv_bits]),
           OUT/ref_tokens.npy (the first seqs windows of len valid tokens, int64) and OUT/mlx_logits.npy
           (MLX's logits after every token, (seqs, len, V))
  compare: python -m triadic.export_attn compare OUT
           tern's OUT/tern_logits.npy (examples/attn_lm.tern OUT) against MLX: max / mean |difference|,
           argmax agreement, and the mean loss of both on the reference tokens
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

import triadic.train_memory as T
from ternary.corpus import TokenStream, vocab_size
from phase0.model import ModelConfig


def load(run, weights=None):
    """The MLX model of a train_memory.py run directory (its model.safetensors, or `weights`)."""
    run = Path(run)
    args = json.load(open(run / "args.json"))
    assert args["mixer"] == "attn" and args["ffn"] in ("mlp", "tri") and not args["token_codes"], args
    T.KV_BITS, T.C_INIT = args["kv_bits"], args["ffn_c_init"]
    cfg = ModelConfig(vocab_size=vocab_size(args.get("corpus")), dim=args["dim"], n_layers=args["layers"], n_heads=args["heads"],
                      ffn_dim=int(args["dim"] * 8 / 3) // 32 * 32, compute_dtype="float32")
    m = T.LM(cfg, "attn", args["tern_p"], args["dk"], args["ffn"], args["ffn_dk"], "")
    m.load_weights(str(weights or run / "model.safetensors"))
    mx.eval(m.parameters())
    return m, args, cfg


def logits(m, tokens):
    """(B, T, V) float32 logits of a (B, T) token array."""
    return np.array(m(mx.array(np.asarray(tokens, dtype=np.int32)), 1.0).astype(mx.float32))


def save_model(m, args, cfg, path):
    """The model file of examples/attn_model.tern: the weights and cfg. Returns (tensors, cfg)."""
    w = {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())}
    tri = args["ffn"] == "tri"
    c = np.array([args["dim"], args["layers"], args["heads"], 1 if tri else 0,
                  args["ffn_dk"] if tri else cfg.ffn_dim, args["kv_bits"]], dtype=np.int64)
    np.savez(path, cfg=c, **w)
    return w, c


def export(run, out, seqs=4, length=128, weights=None, tokens=None):
    """tokens: the reference windows (seqs, len) instead of the first valid tokens."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, args, cfg = load(run, weights)
    w, c = save_model(m, args, cfg, out / "model.npz")
    if tokens is None:
        tokens = np.asarray(TokenStream("valid", args.get("corpus")).tokens[:seqs * length]).reshape(seqs, length)
    toks = np.asarray(tokens, dtype=np.int64)
    np.save(out / "ref_tokens.npy", toks)
    np.save(out / "mlx_logits.npy", logits(m, toks))
    print(f"exported {run} to {out}: {len(w)} tensors, cfg {c.tolist()}, reference {toks.shape[0]} x {toks.shape[1]} tokens")


def nll(lg, toks):
    lg = lg[:, :-1].astype(np.float64)
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    return float(np.mean(lse - np.take_along_axis(lg, toks[:, 1:, None], -1)[..., 0]))


def compare(out):
    """(max |tern - MLX|, argmax agreement); prints them with both losses."""
    out = Path(out)
    ml, tl = np.load(out / "mlx_logits.npy"), np.load(out / "tern_logits.npy")
    toks = np.load(out / "ref_tokens.npy")
    d = np.abs(ml - tl)
    agree = float((ml.argmax(-1) == tl.argmax(-1)).mean())
    print(f"logits {ml.shape}: max |tern - MLX| {d.max():.3g}, mean {d.mean():.3g}, max relative to the logit "
          f"range {d.max() / (ml.max() - ml.min()):.3g}; argmax equal {agree:.4f}; "
          f"loss MLX {nll(ml, toks):.5f} tern {nll(tl, toks):.5f}")
    return float(d.max()), agree


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["export", "compare"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--seqs", type=int, default=4)
    ap.add_argument("--len", type=int, default=128)
    a = ap.parse_args()
    if a.mode == "export":
        export(a.paths[0], a.paths[1], a.seqs, a.len)
    else:
        compare(a.paths[0])
