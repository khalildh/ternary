"""Activation sparsity of the triadic FFN: zero the weak (or the extreme) pair activations a^_i b^_j before the
cube, by a per-pair threshold, and measure what it costs (docs/bilinear.md, "Activation sparsity").

A pair k = i F + j of a token is kept iff |xy_k| axy >= thr[l, k] (exact integers: xy the int8 code product,
axy the token's pair unit; the product is the real |a^_i b^_j| in units of 2^-32 up to the int8 rounding), else
xy_k := 0. The thresholds are per-pair quantiles of |xy_k| axy over calibration windows. Zeroed pairs are C columns
an integer decoder can skip: the result is the dense product of the zeroed codes, bit for bit.

Modes: weak (zero below the q quantile), extreme (zero above it), topk (per token, keep the (1 - q) F^2 largest
|xy|), code (zero the codes |c8| ac below their per-dimension q quantile in each half: structured, a row / column of
pairs at a time). Measured: held-out loss (nats / token), recitation (the loss of the second half of memorized
passages given the first), and capitals / facts accuracy (data/tasks, the choice of the highest summed log-prob)."""

import json
import time
from pathlib import Path

import numpy as np

I64 = np.int64

PASSAGES = [
    ("We the People of the United States, in Order to form a more perfect Union,",
     " establish Justice, insure domestic Tranquility, provide for the common defence, promote the general Welfare"),
    ("Four score and seven years ago our fathers brought forth on this continent,",
     " a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal."),
    ("To be, or not to be, that is the question:",
     " Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune"),
    ("Twinkle, twinkle, little star,", " how I wonder what you are! Up above the world so high, like a diamond in the sky."),
    ("1, 2, 3, 4, 5, 6, 7, 8,", " 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24"),
    ("A, B, C, D, E, F, G,", " H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z"),
    ("In the beginning God created the heaven and the earth.",
     " And the earth was without form, and void; and darkness was upon the face of the deep."),
    ("Monday, Tuesday, Wednesday,", " Thursday, Friday, Saturday, Sunday, Monday, Tuesday, Wednesday, Thursday"),
    ("January, February, March, April,", " May, June, July, August, September, October, November, December"),
    ("The quick brown fox", " jumps over the lazy dog."),
]
TASK_FILES = ("capitals", "facts")
QS = (0.5, 0.75, 0.9, 0.95, 0.99)
DEFAULT_RUNS = (("weak", 0.5), ("weak", 0.75), ("weak", 0.9), ("topk", 0.9), ("topk", 0.95), ("code", 0.5),
                ("code", 0.75), ("extreme", 0.95), ("extreme", 0.99))


def pair_mag(xy, axy):
    return np.abs(np.asarray(xy, I64)) * np.asarray(axy, I64)[:, None]


def code_mag(m, c8, ac):
    F = m.F
    c8 = np.abs(np.asarray(c8, I64))
    return np.concatenate([c8[:, :F] * ac[:, :1], c8[:, F:] * ac[:, 1:]], axis=1)


def calibrate(m, windows, qs=QS):
    """Per-pair and per-code quantiles over the windows: {"pair": (len(qs), NL, F^2), "code": (len(qs), NL, 2F)}
    int64, and the natural zero fraction of the pair codes per layer."""
    pm = [[] for _ in range(m.NL)]
    cm = [[] for _ in range(m.NL)]

    def hook(l, c8, ac, xy, axy):
        pm[l].append(pair_mag(xy, axy))
        cm[l].append(code_mag(m, c8, ac))
        return xy

    for w in windows:
        m.forward(w, rows=[len(w) - 1], xy_hook=hook)
    q = np.asarray(qs, np.float64)
    pair = np.stack([np.quantile(np.concatenate(pm[l]), q, axis=0, method="higher") for l in range(m.NL)], axis=1)
    code = np.stack([np.quantile(np.concatenate(cm[l]), q, axis=0, method="higher") for l in range(m.NL)], axis=1)
    zero = [float(np.mean(np.concatenate(pm[l]) == 0)) for l in range(m.NL)]
    return {"qs": list(qs), "pair": pair.astype(I64), "code": code.astype(I64), "natural_zero": zero}


def make_hook(m, cal, mode, q, layers=None):
    """xy_hook for Model.forward; hook.zero collects each layer call's zero fraction of the pairs it passes on."""
    qi = cal["qs"].index(q) if mode != "topk" else None
    F = m.F
    zero = []

    def hook(l, c8, ac, xy, axy):
        xy = np.asarray(xy, I64)
        if layers is not None and l not in layers:
            return xy
        if mode == "weak":
            out = np.where(pair_mag(xy, axy) >= cal["pair"][qi, l][None, :], xy, 0)
        elif mode == "extreme":
            out = np.where(pair_mag(xy, axy) > cal["pair"][qi, l][None, :], 0, xy)
        elif mode == "topk":
            k = max(1, int(round((1 - q) * F * F)))
            a = np.abs(xy)
            th = -np.partition(-a, k - 1, axis=1)[:, k - 1:k]
            out = np.where(a >= np.maximum(th, 1), xy, 0)
        elif mode == "code":
            c = np.where(code_mag(m, c8, ac) >= cal["code"][qi, l][None, :], np.asarray(c8, I64), 0)
            out = (c[:, :F, None] * c[:, None, F:]).reshape(-1, F * F)
        else:
            raise ValueError(mode)
        zero.append(float(np.mean(out == 0)))
        return out

    hook.zero = zero
    return hook


def log_softmax(lg):
    lg = np.asarray(lg, np.float64) / 65536.0
    mx = lg.max(-1, keepdims=True)
    return lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))


def cont_lp(m, ctx, cont, hook):
    """The summed and per-token log-probs of cont after ctx."""
    ids = list(ctx) + list(cont)
    lp = log_softmax(m.forward(ids[:-1], xy_hook=hook)[0])
    n = len(ctx)
    return np.array([lp[n - 1 + i, t] for i, t in enumerate(cont)])


def load_tasks(m, root="data/tasks"):
    out = []
    for f in TASK_FILES:
        p = Path(root) / f"{f}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                t = json.loads(line)
                out.append((f, m.encode(t["context"]), [m.tok.encode(ch) for ch in t["choices"]], t["gold"]))
    return out


def evaluate(m, evals, hook, passages=None, tasks=None):
    nll = []
    for s in evals:
        lp = log_softmax(m.forward(s[:-1], xy_hook=hook)[0])
        nll.append(-lp[np.arange(len(s) - 1), s[1:]].mean())
    r = {"loss": float(np.mean(nll))}
    if passages:
        rec = [-float(cont_lp(m, a, b, hook).mean()) for a, b in passages]
        r["recite"], r["recite_each"] = float(np.mean(rec)), [round(x, 3) for x in rec]
    if tasks:
        acc = {}
        for f, ctx, chs, gold in tasks:
            sc = [cont_lp(m, ctx, ch, hook).sum() for ch in chs]
            acc.setdefault(f, []).append(int(np.argmax(sc) == gold))
        r.update({f: 100 * float(np.mean(v)) for f, v in acc.items()})
    return r


def windows_of(path, n, T, seed, V=None):
    """n random windows of T + 1 tokens from a uint16 token file (or, with path None, random ids below V)."""
    rng = np.random.default_rng(seed)
    if path is None:
        return [rng.integers(0, V, T + 1).astype(I64) for _ in range(n)]
    tok = np.memmap(path, dtype=np.uint16, mode="r")
    return [np.asarray(tok[o:o + T + 1], I64) for o in rng.integers(0, len(tok) - T - 1, n)]


def run(m, data="data/mix/valid.bin", n_cal=4, n_eval=32, T=256, runs=DEFAULT_RUNS, seed=0, log=print):
    cal_w = [w[:-1] for w in windows_of(data, n_cal, T, seed + 1, m.cfg.V)]
    evals = windows_of(data, n_eval, T, seed, m.cfg.V)
    t0 = time.time()
    cal = calibrate(m, cal_w)
    log(f"calibrated on {n_cal} x {T} tokens in {time.time() - t0:.0f}s; natural zero fraction of the pairs "
        f"{np.mean(cal['natural_zero']):.3f}")
    text = m.tok is not None and m.tok.vocab <= m.cfg.V          # (a tokenizer of this model's vocabulary)
    passages = [(m.encode(a), m.tok.encode(b)) for a, b in PASSAGES] if text else None
    tasks = load_tasks(m) if text else None
    rows = []
    for mode, q in (("dense", None),) + tuple(runs):
        t0 = time.time()
        hook = None if mode == "dense" else make_hook(m, cal, mode, q)
        r = evaluate(m, evals, hook, passages, tasks)
        r.update(mode=mode, q=q, zero=float(np.mean(hook.zero)) if hook else float(np.mean(cal["natural_zero"])))
        rows.append(r)
        log(f"{mode:8s} {'' if q is None else q:<5} zero {r['zero']:.3f}  loss {r['loss']:.4f}"
            + (f"  recite {r['recite']:.3f}" if "recite" in r else "")
            + "".join(f"  {f} {r[f]:.1f}" for f in TASK_FILES if f in r) + f"   ({time.time() - t0:.0f}s)")
    return {"ckpt": m.ckpt, "data": data, "T": T, "n_cal": n_cal, "n_eval": n_eval, "runs": rows,
            "natural_zero": cal["natural_zero"]}, cal


def export_thresholds(cal, q, path):
    """The weak-mode thresholds of quantile q as int64 (NL, F^2): pair k of layer l kept iff |xy_k| axy >= thr."""
    thr = np.ascontiguousarray(cal["pair"][cal["qs"].index(q)], I64)
    np.save(path, thr)
    return thr


def summary_md(res):
    has = [f for f in TASK_FILES if f in res["runs"][0]]
    head = "| mode | q | zero | loss | recite | " + " | ".join(has) + " |"
    out = [head, "|" + "---|" * (5 + len(has))]
    for r in res["runs"]:
        out.append(f"| {r['mode']} | {'' if r['q'] is None else r['q']} | {r['zero']:.3f} | {r['loss']:.4f} | "
                   f"{r.get('recite', float('nan')):.3f} | " + " | ".join(f"{r[f]:.1f}" for f in has) + " |")
    return "\n".join(out) + "\n"
