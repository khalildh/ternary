"""MLX reference for the hybrid trained in tern (examples/hybrid_train.tern): attention with ternary keys / values
(--kv-bits 2) + triadic FFNs (--ffn tri), triadic/train_memory.py's model.

The tern trainer keeps the parameters as ONE flat float32 tensor (examples/hybrid_model.tern "layout"); this module
converts between that and MLX's model, and checks tern against MLX:

  python -m triadic.hybrid_ref init DIR [--dim 192 --layers 4 --heads 4 --ffn-dk 40 --kv-bits 2 --seed 0 ...]
        MLX's initialization of the model (train_memory.py, same seed => the same weights as an MLX run)
        as DIR/params.npy + DIR/cfg.npy (ints: V D NL H F KVQ B T), for tern to train from
  python -m triadic.hybrid_ref batch DIR [--steps S] [--from-data] [--weights mask|real]
        S batches of tokens (DIR/tok.npy, DIR/tgt.npy: (S, B*T) int64): random, or windows of data/train.bin;
        --weights: per-token loss weights DIR/w.npy ((S, B*T) float32): random 0 / 1, or reals of both signs
  python -m triadic.hybrid_ref grad DIR
        MLX's loss and gradient on batch 0 (DIR/mlx_grad.npy, DIR/mlx_loss.npy)
  python -m triadic.hybrid_ref wgrad DIR
        the same for finetune_chat.py's weighted loss Σ w ce / max(Σ w, 1) with the weights DIR/w.npy
  python -m triadic.hybrid_ref pggrad DIR
        the policy gradient of examples/grpo.tern: (1 / R) Σ_s adv_s Σ_{reply tokens of s} ce for the sequences
        DIR/pg_tok.npy + pg_tok_off.npy (ragged), prompt lengths DIR/pg_plen.npy, advantages DIR/pg_adv.npy, R the
        reply tokens of all of them (DIR/mlx_grad.npy, DIR/mlx_loss.npy)
  python -m triadic.hybrid_ref sftbatch DIR [--steps S --lr LR --warmup W --total N]
        S fine-tuning batches (examples/hybrid_train.tern sft's input, as finetune_chat.py --dump-batches writes):
        random tokens, rows padded to varying lengths <= T, 0 / 1 weights; DIR/hp.npy
  python -m triadic.hybrid_ref sft DIR S
        S steps of finetune_chat.py's training (masked loss, phase0/optim.py AdamW, cosine) on those batches in MLX:
        DIR/mlx_sft_params_S.npy, DIR/mlx_sft_losses_S.npy
  python -m triadic.hybrid_ref export PARAMS.npy DIR RUN OUT
        tern's parameters as a train_memory.py run directory OUT (model.safetensors, and RUN's args.json with save
        = OUT), which the chat harness serves (--model OUT) and finetune_chat.py fine-tunes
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


def masked_loss(model, x, y, w):
    from phase0.finetune_chat import masked_loss as ml
    return ml(model, x, y, w)


def cfg_of_run(run, batch_size, seq_len):
    """tern's cfg (V D NL H F KVQ B T) of a train_memory.py run (args.json) for batches of B x T tokens."""
    a = json.load(open(os.path.join(run, "args.json")))
    assert a["mixer"] == "attn" and a["ffn"] == "tri" and a["kv_bits"] in (0, 2), a
    return dict(V=8192, D=a["dim"], NL=a["layers"], H=a["heads"], F=a["ffn_dk"], KVQ=1 if a["kv_bits"] == 2 else 0,
                B=batch_size, T=seq_len)


def save_sft(d, cfg, params, lr, warmup, total):
    """examples/hybrid_train.tern sft's input directory: cfg.npy, params.npy (flat float32), hp.npy, batches/."""
    os.makedirs(os.path.join(d, "batches"), exist_ok=True)
    np.save(os.path.join(d, "cfg.npy"), np.array([cfg[k] for k in ["V", "D", "NL", "H", "F", "KVQ", "B", "T"]],
                                                 dtype=np.int64))
    np.save(os.path.join(d, "params.npy"), np.asarray(params, dtype=np.float32))
    np.save(os.path.join(d, "hp.npy"), np.array([lr, warmup, total], dtype=np.float64))


def save_batch(d, s, x, y, w):
    """Step s's batch (from 1): (B, n) tokens, targets and loss weights as flat B n arrays."""
    for k, a, t in (("x", x, np.int64), ("y", y, np.int64), ("w", w, np.float32)):
        np.save(os.path.join(d, "batches", f"{k}_{s:05d}.npy"), np.asarray(a).astype(t).reshape(-1))


def load_batch(d, s, B):
    x, y, w = (np.load(os.path.join(d, "batches", f"{k}_{s:05d}.npy")) for k in "xyw")
    return mx.array(x.reshape(B, -1)), mx.array(y.reshape(B, -1)), mx.array(w.reshape(B, -1))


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
    ap.add_argument("--weights", choices=["mask", "real"])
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
            from ternary.corpus import TokenStream
            ts = TokenStream("train")
            w = np.stack([np.asarray(ts.tokens[s:s + T + 1], dtype=np.int64)
                          for s in rng.integers(0, len(ts) - T - 1, size=S * B)]).reshape(S, B, T + 1)
            assert w.max() < cfg["V"]
        else:
            w = rng.integers(0, cfg["V"], size=(S, B, T + 1))
        np.save(os.path.join(d, "tok.npy"), w[:, :, :-1].reshape(S, B * T).astype(np.int64))
        np.save(os.path.join(d, "tgt.npy"), w[:, :, 1:].reshape(S, B * T).astype(np.int64))
        if a.weights == "mask":   # a prompt part and a reply part per row, and an all-zero row
            wt = np.zeros((S, B, T), np.float32)
            for s in range(S):
                for b in range(B - 1):
                    lo = rng.integers(0, T - 1)
                    wt[s, b, lo:lo + rng.integers(1, T - lo + 1)] = 1
            np.save(os.path.join(d, "w.npy"), wt.reshape(S, B * T))
        elif a.weights == "real":   # advantages: positive and negative, Σ w may be below 1
            np.save(os.path.join(d, "w.npy"), rng.normal(0, 1, size=(S, B * T)).astype(np.float32))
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
    elif a.cmd == "wgrad":
        d = a.args[0]
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(os.path.join(d, "params.npy")))
        B, T = cfg["B"], cfg["T"]
        x, y = (mx.array(np.load(os.path.join(d, f))[0].reshape(B, T)) for f in ("tok.npy", "tgt.npy"))
        w = mx.array(np.load(os.path.join(d, "w.npy"))[0].reshape(B, T))
        loss, g = nn.value_and_grad(m, masked_loss)(m, x, y, w)
        np.save(os.path.join(d, "mlx_grad.npy"), flatten(cfg, g))
        np.save(os.path.join(d, "mlx_loss.npy"), np.array([loss.item()], dtype=np.float64))
        print("mlx loss", loss.item())
    elif a.cmd == "pggrad":
        d = a.args[0]
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(os.path.join(d, "params.npy")))
        flat, off = np.load(os.path.join(d, "pg_tok.npy")), np.load(os.path.join(d, "pg_tok_off.npy"))
        seqs = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        plen, adv = np.load(os.path.join(d, "pg_plen.npy")), np.load(os.path.join(d, "pg_adv.npy"))
        T = max(len(q) for q in seqs) - 1
        x, y, w = (np.zeros((len(seqs), T), t) for t in (np.int64, np.int64, np.float32))
        for i, q in enumerate(seqs):
            x[i, :len(q) - 1], y[i, :len(q) - 1] = q[:-1], q[1:]
            w[i, plen[i] - 1:len(q) - 1] = adv[i]
        R = float(sum(len(q) - p for q, p in zip(seqs, plen)))

        def pg_loss(model, x, y, w):
            return (nn.losses.cross_entropy(model(x), y, reduction="none") * w).sum() / R
        loss, g = nn.value_and_grad(m, pg_loss)(m, mx.array(x), mx.array(y), mx.array(w))
        np.save(os.path.join(d, "mlx_grad.npy"), flatten(cfg, g))
        np.save(os.path.join(d, "mlx_loss.npy"), np.array([loss.item()], dtype=np.float64))
        print("mlx loss", loss.item())
    elif a.cmd == "sftbatch":
        d = a.args[0]
        cfg = load_cfg(d)
        rng = np.random.default_rng(a.seed + 11)
        B, T = cfg["B"], cfg["T"]
        save_sft(d, cfg, np.load(os.path.join(d, "params.npy")), a.lr, a.warmup, a.total)
        for s in range(1, a.steps + 1):
            n = T if s % 2 else T - 8        # two padded lengths, as finetune_chat.py's multiples of 64
            w = rng.integers(0, cfg["V"], size=(B, n + 1))
            wt = np.zeros((B, n), np.float32)
            for b in range(B):
                lo = rng.integers(0, n - 1)
                wt[b, lo:lo + rng.integers(1, n - lo + 1)] = 1
            save_batch(d, s, w[:, :-1], w[:, 1:], wt)
        print(d, a.steps, "batches")
    elif a.cmd == "sft":
        d, S = a.args[0], int(a.args[1])
        from phase0.train import make_optimizer
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(os.path.join(d, "params.npy")))
        lr, warm, total = np.load(os.path.join(d, "hp.npy"))
        opt = make_optimizer({"optimizer": "adamw", "schedule": "cosine", "lr": float(lr), "wd": 0.1}, int(total),
                             int(warm), m)
        losses = []
        for s in range(1, S + 1):
            x, y, w = load_batch(d, s, cfg["B"])
            loss, g = nn.value_and_grad(m, masked_loss)(m, x, y, w)
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(m, g)
            mx.eval(m.parameters(), opt.state)
            losses.append(loss.item())
        np.save(os.path.join(d, f"mlx_sft_params_{S}.npy"), flatten(cfg, m.parameters()))
        np.save(os.path.join(d, f"mlx_sft_losses_{S}.npy"), np.array(losses))
        print("mlx losses", " ".join(f"{v:.6f}" for v in losses))
    elif a.cmd == "export":
        pv, d, run, out = a.args
        cfg = load_cfg(d)
        m = with_params(cfg, np.load(pv))
        os.makedirs(out, exist_ok=True)
        m.save_weights(os.path.join(out, "model.safetensors"))
        args = json.load(open(os.path.join(run, "args.json")))
        args.update(save=os.path.abspath(out), tern_sft=dict(params=os.path.abspath(pv), batches=os.path.abspath(d)))
        with open(os.path.join(out, "args.json"), "w") as f:
            json.dump(args, f, indent=1)
        print(f"saved {out}/model.safetensors and args.json")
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
        from ternary.corpus import TokenStream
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
        from ternary.corpus import TokenStream
        val = TokenStream("valid")
        ls = [tm.loss_fn(m, x, y).item() for x, y in val.sequential(a.batch_size, a.seq_len, a.eval_tokens)]
        print(json.dumps({"val": float(np.mean(ls)), "batches": len(ls)}))
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
