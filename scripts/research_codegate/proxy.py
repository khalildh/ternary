"""The code-gate A/B's interpretability measures of a checkpoint (docs/next_pretraining.md "Sparse gate on the FFN
codes"), judge-free, on held-out windows:

- keep: the mean fraction of a half-row's code coordinates that are nonzero (c8 != 0; 1.0 without a gate);
- dead: the fraction of the 2F coordinates nonzero at fewer than 0.1% of the positions (never: at none);
- the proxy of docs/recursive_generalization.md (PR #162, scripts/research_recgen/units.py `conc`): for every raw code
  coordinate (both poles) and 2F random unit directions in the same code halves (both poles), the share of the unit's
  top 100 windows (by its largest activation in the window) taken by its single most common current token, and the
  effective number of distinct tokens there (exp of the entropy). A privileged basis shows as raw coordinates more
  token-selective than random directions; next6 (no gate) had raw 0.20 / 0.16 / 0.15 = random 0.20 / 0.17 / 0.14.
  A pole active in fewer than 100 windows (e.g. relu's negative poles) is not scored, but counted.

    uv run python scripts/research_codegate/proxy.py RUN/step_NNNNN [--windows 2000] [--out RUN/proxy.json]
    uv run python scripts/research_codegate/proxy.py --summary runs/codegate-ab      # the arms' table

The exact integer forward of the training (tern/intref_hybrid.py; the gate from the run's codegate.npy, H.gated_codes),
in chunks of windows, on the CPU. Python, not tern: it reuses the integer reference spec this change extends and PR
#162's proxy (numpy), as scripts/research_recgen/ does.
"""

import argparse
import json
import os
import resource
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # (run as a script: the repository's packages)

from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_hybrid_decode as HD  # noqa: E402
from tern import intref_train as RT  # noqa: E402
from ternary.paths import DATA  # noqa: E402
from ternary.tokens import BOS  # noqa: E402

I64 = np.int64
WLEN = 64


class Ckpt:
    """A checkpoint's int8 forward copies (E as a read-only memmap: only the rows used are read)."""

    def __init__(self, d):
        d = os.path.abspath(str(d))
        run = os.path.dirname(d)
        cfg = IH.Cfg.load(run)
        cfg.yarn = HD.rope_of(d)
        cfg.qlevels = HD.qlevels_of(d)
        cfg.window = HD.window_of(d)
        cfg.codegate = HD.codegate_of(d)
        cfg.ropeint = HD.ropeint_of(d)     # the integer RoPE tables, or libm's (ropeint.npy = [0]): ckpt_tables
        assert HD.rope_glob_of(d) == IH.ROPE_GLOB_DEFAULT and not getattr(cfg, "GATE", 0), \
            "rope_glob / output gates: not handled here (lens/patching.py HybridRef runs them)"
        assert cfg.window is None or not np.any(cfg.window[1:]), "local heads: not handled here"
        self.cfg = cfg
        ld = lambda n: np.load(os.path.join(d, n + ".npy"))  # noqa: E731
        self.E16 = np.load(os.path.join(d, "E.npy"), mmap_mode="r")
        self.Ee = np.asarray(ld("E.e"), I64)
        self.W, self.e, self.g = {}, {}, {}
        for l in range(cfg.NL):
            for m in ("qkv", "o", "xy", "C"):
                n = f"{l}.{m}"
                self.W[n] = IH.w8(np.asarray(ld(n), I64))
                self.e[n] = np.asarray(ld(n + ".e"), I64)
            for gn in ("ga", "gm"):
                self.g[f"{l}.{gn}"] = np.asarray(ld(f"{l}.{gn}"), I64).reshape(-1)

    def codes(self, toks):
        """toks (B, T): per layer the codes' real values a = c8 ac / 2^32 (N, 2F) float32 and c8 (N, 2F) int8."""
        c0 = self.cfg
        B, T = toks.shape
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, B, T, c0.CQ, D0=c0.D0, NG=getattr(c0, "NG", 0))
        D, F, N = c.D, c.F, B * T
        table, tableq = IH.ckpt_tables(c0, T)
        W, e, g = self.W, self.e, self.g
        t = toks.reshape(-1)
        E8 = IH.w8(np.asarray(self.E16[t], I64))
        x = IH.clampc(IH.rshr(E8 * self.Ee[t][:, None], 16), IH.I32MAX)
        out = []
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, g[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W[f"{l}.qkv"], e[f"{l}.qkv"], 20, IH.QKV_MAX)
            q = IH.q_quant(IH.rope(qkv[:, :D], c, tableq), c, c0.qlevels)
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, table), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            O = IH.attend(q, k, v, c)
            o8, ao = IH.quant(O)
            xm = IH.clampc(x + IH.lin(o8, ao, W[f"{l}.o"], e[f"{l}.o"], 16, IH.I32MAX), IH.I32MAX)
            mq, ma, _ = RT.inorm(xm, g[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, W[f"{l}.xy"], e[f"{l}.xy"], 16, IH.P_MAX)
            _, c8, ac, _ = IH.gated_codes(p, c, c0.codegate)
            xy, axy = IH.pair(c8, ac, c)
            x = IH.cube(xy, axy, W[f"{l}.C"], e[f"{l}.C"], xm, c)
            a = np.empty((N, 2 * F), np.float32)
            a[:, :F] = c8[:, :F] * (ac[:, 0:1] / 2.0 ** 32)
            a[:, F:] = c8[:, F:] * (ac[:, 1:2] / 2.0 ** 32)
            out.append((a, c8.astype(np.int8)))
        return out


def windows(path, n, seed=0):
    """n windows of WLEN tokens of a held-out token file (uint32, or uint16 for a .bin of a 16-bit corpus), BOS
    first, at random non-overlapping offsets (a fixed seed)."""
    meta = Path(path).parent / "meta.json"
    dt = np.uint32
    if meta.exists() and json.loads(meta.read_text()).get("dtype", "uint16") == "uint16":
        dt = np.uint16
    v = np.memmap(path, dtype=dt, mode="r")
    L = WLEN - 1
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(len(v) // L, n, replace=False)) * L
    w = np.zeros((n, WLEN), I64)
    w[:, 0] = BOS
    for i, s in enumerate(starts):
        w[i, 1:] = v[s:s + L]
    return w


def conc(v, Wt, nwin, n_top=100):
    """(top-1 token share, effective tokens) of a unit's top n_top windows (by its largest activation at positions
    1..), only windows where that activation is > 0; None with fewer than n_top such windows."""
    Vv = v.reshape(nwin, WLEN)[:, 1:]
    pos = Vv.argmax(1) + 1
    mx = Vv.max(1)
    ws = np.nonzero(mx > 0)[0]
    if len(ws) < n_top:
        return None
    ws = ws[np.argsort(-mx[ws], kind="stable")][:n_top]
    _, cnt = np.unique(Wt[ws, pos[ws]], return_counts=True)
    p = cnt / cnt.sum()
    return float(cnt.max() / cnt.sum()), float(np.exp(-(p * np.log(p)).sum()))


def stats(rows):
    ok = [r for r in rows if r is not None]
    if not ok:
        return {"n": 0, "inactive": len(rows)}
    return {"n": len(ok), "inactive": len(rows) - len(ok),
            "top1_share_mean": float(np.mean([r[0] for r in ok])),
            "top1_share_median": float(np.median([r[0] for r in ok])),
            "eff_tokens_median": float(np.median([r[1] for r in ok])),
            "share_ge_0.5": float(np.mean([r[0] >= 0.5 for r in ok]))}


def measure(ckpt, nwin, chunk, data, seed):
    ck = Ckpt(ckpt)
    F, NL = ck.cfg.F, ck.cfg.NL
    Wt = windows(data, nwin, seed)
    acts = [np.empty((nwin * WLEN, 2 * F), np.float32) for _ in range(NL)]
    nz = [np.zeros(2 * F, I64) for _ in range(NL)]
    for i0 in range(0, nwin, chunk):
        part = ck.codes(Wt[i0:i0 + chunk])
        for l, (a, c8) in enumerate(part):
            acts[l][i0 * WLEN:(i0 + len(a) // WLEN) * WLEN] = a
            body = c8.reshape(-1, WLEN, 2 * F)[:, 1:].reshape(-1, 2 * F)      # (BOS never counts)
            nz[l] += (body != 0).sum(axis=0)
    npos = nwin * (WLEN - 1)
    rng = np.random.default_rng(7)
    res = {"ckpt": str(ckpt), "codegate": ck.cfg.codegate, "windows": nwin, "F": F, "layers": {}}
    for l in range(NL):
        cd = acts[l]
        frac = nz[l] / npos
        raw, rnd = [], []
        for i in range(2 * F):
            for s in (1, -1):
                raw.append(conc(s * cd[:, i], Wt, nwin))
        for _ in range(2 * F):
            half = rng.integers(2)
            r = rng.standard_normal(F)
            r /= np.linalg.norm(r)
            v = cd[:, half * F:(half + 1) * F] @ r.astype(np.float32)
            for s in (1, -1):
                rnd.append(conc(s * v, Wt, nwin))
        res["layers"][l] = {"keep": float(frac.mean()), "dead": float((frac < 1e-3).mean()),
                            "never": float((frac == 0).mean()), "raw": stats(raw), "random_dir": stats(rnd)}
        r_, d_ = res["layers"][l]["raw"], res["layers"][l]["random_dir"]
        print(f"layer {l}: keep {frac.mean():.3f} dead {(frac < 1e-3).mean():.3f} | raw top1 "
              f"{r_.get('top1_share_mean', float('nan')):.3f} eff {r_.get('eff_tokens_median', float('nan')):.1f} "
              f"(n {r_['n']}) | random top1 {d_.get('top1_share_mean', float('nan')):.3f} eff "
              f"{d_.get('eff_tokens_median', float('nan')):.1f} (n {d_['n']})", flush=True)
    res["rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    return res


def val_loss(arm):
    """The last `eval` line's loss in ARM/eval.txt (the trainer's eval of the final checkpoint), or None."""
    f = arm / "eval.txt"
    if not f.exists():
        return None
    ls = [ln.split() for ln in f.read_text().splitlines() if ln.startswith("eval ")]
    return float(ls[-1][3]) if ls else None


def summary(root):
    print(f"{'arm':10} {'val':>7} {'keep':>6} {'dead':>6} {'raw top1':>9} {'rnd top1':>9} {'raw eff':>8} "
          f"{'rnd eff':>8} {'raw>=.5':>8} {'rnd>=.5':>8}")
    for arm in sorted(p for p in Path(root).iterdir() if (p / "proxy.json").exists()):
        r = json.loads((arm / "proxy.json").read_text())
        L = r["layers"].values()
        m = lambda f: float(np.mean([f(x) for x in L]))  # noqa: E731
        g = lambda k, s: m(lambda x: x[k].get(s, float("nan")))  # noqa: E731
        v = val_loss(arm)
        print(f"{arm.name:10} {v if v is not None else float('nan'):7.4f} {m(lambda x: x['keep']):6.3f} "
              f"{m(lambda x: x['dead']):6.3f} {g('raw', 'top1_share_mean'):9.3f} {g('random_dir', 'top1_share_mean'):9.3f} "
              f"{g('raw', 'eff_tokens_median'):8.1f} {g('random_dir', 'eff_tokens_median'):8.1f} "
              f"{g('raw', 'share_ge_0.5'):8.3f} {g('random_dir', 'share_ge_0.5'):8.3f}")
    print("(means over layers; per layer in each ARM/proxy.json)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=32, help="windows per forward chunk (memory)")
    ap.add_argument("--data", default=str(DATA / "next-pile" / "valid.bin"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--summary")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    res = measure(a.ckpt, a.windows, a.chunk, a.data, a.seed)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "proxy.json")
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out, f"(rss {res['rss_gb']:.2f} GB)")


if __name__ == "__main__":
    main()
