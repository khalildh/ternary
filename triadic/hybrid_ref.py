"""MLX reference for the hybrid trained in tern (examples/hybrid_train.tern): attention with ternary keys / values
(--kv-bits 2) + triadic FFNs (--ffn tri), triadic/train_memory.py's model.

The tern trainer keeps the parameters as ONE flat float32 tensor (examples/hybrid_model.tern "layout"); this module
converts between that and MLX's model, and checks tern against MLX:

  python -m triadic.hybrid_ref init DIR [--dim 192 --layers 4 --heads 4 --ffn-dk 40 --kv-bits 2 --seed 0 ...]
        MLX's initialization of the model (train_memory.py, same seed => the same weights as an MLX run)
        as DIR/params.npy + DIR/cfg.npy (ints: V D NL H F KVQ B T), for tern to train from
  python -m triadic.hybrid_ref batch DIR [--steps S] [--from-data]
        S batches of tokens (DIR/tok.npy, DIR/tgt.npy: (S, B*T) int64): random, or windows of data/train.bin
  python -m triadic.hybrid_ref grad DIR
        MLX's loss and gradient on batch 0 (DIR/mlx_grad.npy, DIR/mlx_loss.npy)
  python -m triadic.hybrid_ref steps DIR S --lr LR --warmup W --total N
        S AdamW steps of train_memory.py on DIR's batches: DIR/mlx_params_S.npy and the losses
  python -m triadic.hybrid_ref compare A.npy B.npy DIR      relative error per parameter tensor
  python -m triadic.hybrid_ref starts OUT --steps S [--seed 0 --batch-size 8 --seq-len 256]
        the window starts train_memory.py samples (np.random.default_rng(seed)), for tern to train on the same data
  python -m triadic.hybrid_ref val PARAMS.npy DIR [--eval-tokens 65536]   val loss of tern's parameters in MLX
"""

import argparse
import json
import math
import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from phase0.model import ModelConfig
from triadic import train_memory as tm


def names(cfg):
    """(name, shape) of every parameter in tern's flat order (examples/hybrid_model.tern)."""
    V, D, NL, H, F = cfg["V"], cfg["D"], cfg["NL"], cfg["H"], cfg["F"]
    out = [("embed.weight", (V, D))]
    for l in range(NL):
        p = f"layers.{l}."
        out += [(p + "attn_norm.weight", (D,)), (p + "attn.q_proj.weight", (D, D)), (p + "attn.k_proj.weight", (D, D)),
                (p + "attn.v_proj.weight", (D, D)), (p + "attn.o_proj.weight", (D, D)), (p + "mlp_norm.weight", (D,)),
                (p + "mlp.x_proj.weight", (F, D)), (p + "mlp.y_proj.weight", (F, D)), (p + "mlp.C", (F * F, D))]
    out.append(("norm.weight", (D,)))
    return out


def load_cfg(d):
    c = np.load(os.path.join(d, "cfg.npy"))
    return dict(zip(["V", "D", "NL", "H", "F", "KVQ", "B", "T"], [int(x) for x in c]))


def flatten(cfg, tree):
    flat = dict(tree_flatten(tree))
    return np.concatenate([np.asarray(flat[n], dtype=np.float32).reshape(-1) for n, _ in names(cfg)])


def unflatten(cfg, vec):
    out, o = [], 0
    for n, s in names(cfg):
        k = int(np.prod(s))
        out.append((n, mx.array(vec[o:o + k].reshape(s))))
        o += k
    assert o == len(vec), (o, len(vec))
    return tree_unflatten(out)


def model(cfg, seed=0):
    tm.KV_BITS = 2 if cfg["KVQ"] else 0
    tm.C_INIT = 1.0
    mc = ModelConfig(vocab_size=cfg["V"], dim=cfg["D"], n_layers=cfg["NL"], n_heads=cfg["H"],
                     ffn_dim=int(cfg["D"] * 8 / 3) // 32 * 32, compute_dtype="float32")
    mx.random.seed(seed)
    m = tm.LM(mc, "attn", 8, 16, "tri", cfg["F"], "")
    mx.eval(m.parameters())
    return m


def with_params(cfg, vec):
    m = model(cfg)
    m.update(unflatten(cfg, vec))
    mx.eval(m.parameters())
    return m


def grads_of(m, x, y):
    loss, g = nn.value_and_grad(m, tm.loss_fn)(m, x, y)
    return loss, g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn-dk", type=int, default=40)
    ap.add_argument("--kv-bits", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--from-data", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--total", type=int, default=10)
    ap.add_argument("--eval-tokens", type=int, default=65536)
    a = ap.parse_args()

    if a.cmd == "init":
        d = a.args[0]
        os.makedirs(d, exist_ok=True)
        cfg = dict(V=a.vocab, D=a.dim, NL=a.layers, H=a.heads, F=a.ffn_dk, KVQ=1 if a.kv_bits == 2 else 0,
                   B=a.batch_size, T=a.seq_len)
        assert a.kv_bits in (0, 2)
        m = model(cfg, a.seed)
        np.save(os.path.join(d, "cfg.npy"), np.array([cfg[k] for k in ["V", "D", "NL", "H", "F", "KVQ", "B", "T"]],
                                                     dtype=np.int64))
        np.save(os.path.join(d, "params.npy"), flatten(cfg, m.parameters()))
        print(d, cfg, "params", len(flatten(cfg, m.parameters())))
    elif a.cmd == "batch":
        d = a.args[0]
        cfg = load_cfg(d)
        rng = np.random.default_rng(a.seed + 7)
        B, T, S = cfg["B"], cfg["T"], a.steps
        if a.from_data:
            from phase0.data import TokenStream
            ts = TokenStream("train")
            w = np.stack([np.asarray(ts.tokens[s:s + T + 1], dtype=np.int64)
                          for s in rng.integers(0, len(ts) - T - 1, size=S * B)]).reshape(S, B, T + 1)
            assert w.max() < cfg["V"]
        else:
            w = rng.integers(0, cfg["V"], size=(S, B, T + 1))
        np.save(os.path.join(d, "tok.npy"), w[:, :, :-1].reshape(S, B * T).astype(np.int64))
        np.save(os.path.join(d, "tgt.npy"), w[:, :, 1:].reshape(S, B * T).astype(np.int64))
    elif a.cmd == "grad":
        d = a.args[0]
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(os.path.join(d, "params.npy")))
        B, T = cfg["B"], cfg["T"]
        x = mx.array(np.load(os.path.join(d, "tok.npy"))[0].reshape(B, T))
        y = mx.array(np.load(os.path.join(d, "tgt.npy"))[0].reshape(B, T))
        loss, g = grads_of(m, x, y)
        np.save(os.path.join(d, "mlx_grad.npy"), flatten(cfg, g))
        np.save(os.path.join(d, "mlx_loss.npy"), np.array([loss.item()], dtype=np.float64))
        print("mlx loss", loss.item())
    elif a.cmd == "steps":
        d, S = a.args[0], int(a.args[1])
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(os.path.join(d, "params.npy")))
        warm = a.warmup
        sched = optim.join_schedules([optim.linear_schedule(0, a.lr, warm),
                                      optim.cosine_decay(a.lr, a.total - warm, a.lr * 0.1)], [warm])
        opt = optim.AdamW(learning_rate=sched, weight_decay=0.1)
        B, T = cfg["B"], cfg["T"]
        toks, tgts = np.load(os.path.join(d, "tok.npy")), np.load(os.path.join(d, "tgt.npy"))
        losses = []
        for s in range(S):
            x = mx.array(toks[s % len(toks)].reshape(B, T))
            y = mx.array(tgts[s % len(tgts)].reshape(B, T))
            loss, g = grads_of(m, x, y)
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(m, g)
            mx.eval(m.parameters(), opt.state)
            losses.append(loss.item())
        np.save(os.path.join(d, f"mlx_params_{S}.npy"), flatten(cfg, m.parameters()))
        np.save(os.path.join(d, f"mlx_losses_{S}.npy"), np.array(losses))
        print("mlx losses", " ".join(f"{v:.6f}" for v in losses))
    elif a.cmd == "compare":
        pa, pb, d = a.args
        cfg = load_cfg(d)
        A, Bv = np.load(pa).astype(np.float64), np.load(pb).astype(np.float64)
        o, worst = 0, 0.0
        for n, s in names(cfg):
            k = int(np.prod(s))
            x, y = A[o:o + k], Bv[o:o + k]
            rel = np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30)
            mxa = np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-30)
            worst = max(worst, rel)
            print(f"{n:32s} |ref| {np.linalg.norm(y):.4e}  rel L2 {rel:.2e}  max {mxa:.2e}")
            o += k
        print(f"worst rel L2 {worst:.2e}")
    elif a.cmd == "starts":
        out = a.args[0]
        rng = np.random.default_rng(a.seed)
        from phase0.data import TokenStream
        n = len(TokenStream("train"))
        st = np.stack([rng.integers(0, n - a.seq_len - 1, size=a.batch_size) for _ in range(a.steps)])
        np.save(out, st.reshape(-1).astype(np.int64))
        print(out, st.shape)
    elif a.cmd == "import":   # an MLX checkpoint (model.safetensors) as tern's flat params.npy
        st, d, out = a.args
        cfg = load_cfg(d)
        m = model(cfg)
        m.load_weights(st)
        np.save(out, flatten(cfg, m.parameters()))
        print(out)
    elif a.cmd == "val":
        pv, d = a.args
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(pv))
        from phase0.data import TokenStream
        val = TokenStream("valid")
        ls = [tm.loss_fn(m, x, y).item() for x, y in val.sequential(a.batch_size, a.seq_len, a.eval_tokens)]
        print(json.dumps({"val": float(np.mean(ls)), "batches": len(ls)}))
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
