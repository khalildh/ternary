"""Stage 1b: better ternary starting points for SmolLM2-135M (no training), in our format (trits + per-row scale).

    uv run python scripts/research_smol/init.py [method ...] [--save METHOD]

Methods (every matrix: q, k, v, o, gate, up, down; the trit E by the weight-error optimal threshold unless noted):
    naive      our ternarize_rows rule (|w| > 0.7 mean|w|, least-squares scale), E too: stage 1's ours_full
    thr        per-row optimal zero threshold + closed-form scale minimizing the weight error sum (w - s t)^2
    thr_act    the same minimizing the output error on calibration activations, diagonal (AWQ-style):
               sum_j E[x_j^2] (w_j - s t_j)^2 (the optimal support is {|w| > tau}: scan tau)
    gptq       GPTQ / OBQ compensated rounding to {-s, 0, s} column by column (act order, damping 1 % of the mean
               diagonal) with the inverse-Hessian update from X^T X, s from thr_act, then s refit by least squares
               on the full H
    rot_*      the same after online randomized Hadamard rotations (smol.rotate_weights; QuaRot / QuIP#): every
               linear input, q / k per head after RoPE, v per head (folded into W_o)
    *_ffn2     two trits per weight on the FFN (s1 T1 + s2 T2, 9 levels: the method on w, then on the residual)

All evaluated in the full scheme of ours_full (trit E, int8 activations, two-trit q / k / v). Calibration: X^T X per
linear input from the float model on 32 x 512 tokens of data/smol-heal/train.bin (the healing text). Appends to
runs/smol/stage1b.jsonl; --save METHOD writes runs/smol/init_METHOD.safetensors (the masters for heal.py --init)."""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402
import stage1  # noqa: E402

OUT = smol.RUNS / "smol"
SITE = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
        "gate_proj": "ffn_in", "up_proj": "ffn_in", "down_proj": "down_in"}
FFN = ("gate_proj", "up_proj", "down_proj")


def calib_hessians(W, cfg, rot, n_seq=32, T=512, seed=123):
    data = np.memmap(smol.ROOT / "data" / "smol-heal" / "train.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    qc = smol.QCfg(rot=rot, name="calib")
    Q = smol.quantize_weights(W, qc, cfg)
    cap = {}
    for i in range(0, n_seq, 4):
        st = rng.integers(0, len(data) - T, size=4)
        ids = mx.array(np.stack([data[s: s + T] for s in st]).astype(np.int32))
        smol.forward(Q, ids, qc, cfg, return_hidden=True, cap=cap)
        mx.eval(cap)
    return {k: np.array(v, dtype=np.float64) / (n_seq * T) for k, v in cap.items()}


# ---- per-row ternary fits (rows of w: output channels) ----

def tern_thr(w, d=None):
    """optimal support {|w| > tau} and scale per row, minimizing sum_j d_j (w_j - s t_j)^2 (d = 1: weight error)."""
    a = np.abs(w)
    d = np.ones(w.shape[1]) if d is None else d
    order = np.argsort(-a, axis=1)
    asrt = np.take_along_axis(a, order, 1)
    dd = d[order]
    num = np.cumsum(dd * asrt, 1)
    den = np.cumsum(dd, 1)
    k = np.argmax(num * num / den, axis=1)          # the gain (sum d|w|)^2 / sum d of the best support
    s = num[np.arange(len(w)), k] / den[np.arange(len(w)), k]
    keep = np.zeros_like(w, dtype=bool)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(w.shape[1])[None, :].repeat(len(w), 0), 1)
    keep = rank <= k[:, None]
    return np.sign(w) * keep, s


def tern_naive(w):
    a = np.abs(w)
    keep = a > 0.7 * a.mean(1, keepdims=True)
    s = (a * keep).sum(1) / np.maximum(keep.sum(1), 1)
    return np.sign(w) * keep, s


def gptq(w, H, s, damp=0.01):
    """GPTQ with the ternary grid {-s_r, 0, s_r} per row; act order; returns trits and the least-squares scale."""
    W = w.astype(np.float64).copy()
    n = W.shape[1]
    H = H.copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = np.argsort(-np.diag(H))
    W, H = W[:, perm], H[perm][:, perm]
    H += damp * np.mean(np.diag(H)) * np.eye(n)
    U = np.linalg.cholesky(np.linalg.inv(H)).T     # upper: Hinv = U^T U
    Tq = np.zeros_like(W)
    sc = s[:, None]
    blk = 128
    for i0 in range(0, n, blk):
        i1 = min(i0 + blk, n)
        Wb = W[:, i0:i1].copy()
        Eb = np.zeros_like(Wb)
        for j in range(i1 - i0):
            col = Wb[:, j]
            t = np.clip(np.round(col / sc[:, 0]), -1, 1)
            Tq[:, i0 + j] = t
            err = (col - t * sc[:, 0]) / U[i0 + j, i0 + j]
            Wb[:, j:] -= np.outer(err, U[i0 + j, i0 + j: i1])
            Eb[:, j] = err
        W[:, i1:] -= Eb @ U[i0:i1, i1:]
    inv = np.argsort(perm)
    T = Tq[:, inv]
    Hn = H[inv][:, inv]
    num = np.einsum("rj,jk,rk->r", T, Hn, w)
    den = np.einsum("rj,jk,rk->r", T, Hn, T)
    s2 = np.where(den > 0, num / np.maximum(den, 1e-30), s)
    return T, s2


def fit(w, method, H):
    if method == "naive":
        return tern_naive(w)
    if method == "thr":
        return tern_thr(w)
    d = np.diag(H)
    if method == "thr_act":
        return tern_thr(w, d)
    if method == "gptq":
        _, s = tern_thr(w, d)
        return gptq(w, H, s)
    raise ValueError(method)


def build(method, W, cfg, Hs):
    """the quantized ('given') weights of a method: float arrays t * s (+ the second trit's)."""
    base = method.replace("rot_", "").replace("_ffn2", "")
    ffn2 = method.endswith("_ffn2")
    out = {}
    for name, v in W.items():
        out[name] = v
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for n, site in SITE.items():
            key = p + ("mlp." if n in FFN else "self_attn.") + n + ".weight"
            w = np.array(W[key], dtype=np.float64)
            H = Hs[p + site]
            t, s = fit(w, base, H)
            q = t * s[:, None]
            if ffn2 and n in FFN:
                t2, s2 = fit(w - q, base, H)
                q = q + t2 * s2[:, None]
            out[key] = mx.array(q.astype(np.float32))
    E = np.array(W["model.embed_tokens.weight"], dtype=np.float64)
    t, s = tern_naive(E) if base == "naive" else tern_thr(E)
    out["model.embed_tokens.weight"] = mx.array((t * s[:, None]).astype(np.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*", default=["naive", "thr", "thr_act", "gptq", "rot_naive", "rot_thr_act",
                                                    "rot_gptq", "gptq_ffn2", "rot_gptq_ffn2"])
    ap.add_argument("--save", default="")
    ap.add_argument("--no-tasks", action="store_true")
    ap.add_argument("--wonly", action="store_true", help="matrices only: E int8, float activations, no q/k/v levels")
    ap.add_argument("--out", default=str(OUT / "stage1b.jsonl"))
    a = ap.parse_args()
    smol.setup_memory(8.0, 1.0)
    cfg = smol.load_config()
    W = smol.load_weights()
    Wr = None
    Hs = {}
    ev = stage1.eval_set(256)
    for m in a.methods:
        t0 = time.time()
        rot = m.startswith("rot_")
        if rot and Wr is None:
            Wr = smol.rotate_weights(W, cfg)
            mx.eval(Wr)
        Wm = Wr if rot else W
        if rot not in Hs:
            Hs[rot] = calib_hessians(Wm, cfg, rot)
        G = build(m, Wm, cfg, Hs[rot])
        mx.eval(G)
        qc = smol.QCfg(w_attn="given", w_ffn="given", emb="given", act8=True, kvq=4, rot=rot, name=m)
        if a.wonly:
            G["model.embed_tokens.weight"] = Wm["model.embed_tokens.weight"]
            qc = smol.QCfg(w_attn="given", w_ffn="given", emb="int8", rot=rot, name=m + "_wonly")
        Q = smol.quantize_weights(G, qc, cfg)
        r = smol.eval_bpb(Q, qc, cfg, ev)
        r.pop("per_window_bpb")
        rec = {"method": m + ("_wonly" if a.wonly else ""), "rot": rot, "bpb": r["bpb"], "bpb64": smol.eval_bpb(Q, qc, cfg, ev[:64])["bpb"]}
        if not a.no_tasks:
            rec["tasks"] = smol.eval_tasks(Q, qc, cfg)
        rec["secs"] = time.time() - t0
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        t = rec.get("tasks", {})
        print(f"{m:16s} bpb {rec['bpb']:.4f} (64: {rec['bpb64']:.4f}) " +
              " ".join(f"{k} {v['acc'] * 100:.1f}/{v['acc_norm'] * 100:.1f}" for k, v in t.items()) +
              f" ({rec['secs']:.0f}s) | {smol.mem_report()}", flush=True)
        if m in a.save.split(","):
            mx.save_safetensors(str(OUT / f"init_{m}.safetensors"), {k: v for k, v in G.items()})
            print("saved", OUT / f"init_{m}.safetensors", flush=True)
        del Q, G
        mx.clear_cache()


if __name__ == "__main__":
    main()
