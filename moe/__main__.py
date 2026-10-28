"""uv run python -m moe SRC_STEP OUT_STEP --experts N [--k 1|2] [--seed S] [--check K] [--valid FILE]

SRC_STEP: RUN/step_NNNNN of examples/hybrid_int_train.tern. OUT_STEP: NEWRUN/step_NNNNN, with NE copies
of every layer's cube plus a router and balancing bias (moe/core.py). --check K: K windows of --check-len
tokens through the reference forward of both, compared bit for bit -- upcycling is exact, so any
difference is a bug, never a tradeoff. docs/next_pretraining.md "Mixture of experts".
"""
import argparse
import re
import shutil
import time
from pathlib import Path

import numpy as np

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as DEC
from . import core

I64 = np.int64


def forward(cfg, par, groups, yarn, t0, tok, NE=0, k=1):
    """The reference forward; with NE > 0 the FFN is a mixture. Returns the final normed state."""
    T = len(tok)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, DI=cfg.DI, D0=cfg.D0, NG=cfg.NG)
    # Trainer asserts every standard tensor is present, so a mixture dict needs a {l}.C placeholder.
    # It is never read: cube_moe replaces the FFN. Expert 0 is used so the shapes are right.
    # only the expert cubes ({l}.C.<i> and their .e), never {l}.C.e, which the dense path needs
    base = {n: v for n, v in par.items()
            if not re.search(r"[.]C[.][0-9]", n) and not n.endswith((".rt", ".rb"))}
    if NE:
        for l in range(cfg.NL):
            base[f"{l}.C"] = par[f"{l}.C.0"]
            base[f"{l}.C.e"] = par[f"{l}.C.0.e"]
    tr = IH.Trainer(c, base, yarn=yarn, yarn_t0=t0, groups=groups)
    D = c.D
    x = IH.embed(tr.W8("E"), tr.e("E"), tok)
    used = np.zeros((c.NL, max(NE, 1)), I64)
    for l in range(c.NL):
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        kk = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        vv = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, kk, vv, c))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        mq, ma, _ = IH.RT.inorm(xm, tr.g(f"{l}.gm"), c.D0)
        p = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        xy, axy = IH.pair(c8, ac, c)
        if NE:
            # the int8 copy the products read, as Trainer.W8 derives it (w8 = rshr(P, 8), a
            # ROUNDING shift): a plain >> 8 truncates and silently changes every weight
            experts = [IH.w8(par[f"{l}.C.{i}"]) for i in range(NE)]
            scales = [par[f"{l}.C.{i}.e"] for i in range(NE)]
            idx, gates = core.route(mq, par[f"{l}.rt"], par[f"{l}.rb"], k)
            x = core.cube_moe(xy, axy, experts, scales, xm, c, idx, gates)
            for j in range(k):
                used[l] += np.bincount(idx[:, j], minlength=NE)
        else:
            x = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
    fq, fa, _ = IH.RT.inorm(x, tr.g("gf"), c.D0)
    return (np.asarray(fq, I64), np.asarray(fa, I64)), used


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src"); p.add_argument("out")
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--k", type=int, default=1, choices=(1, 2))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--check-len", type=int, default=128)
    a = p.parse_args(argv)

    src, out = Path(a.src), Path(a.out)
    cfg, par = DEC.load_params(str(src)); yarn, t0 = DEC.rope_of(str(src))
    gpath = src.parent / "groups.npy"
    groups = np.load(gpath) if (cfg.NG and gpath.exists()) else None
    t = time.perf_counter()
    moe = core.upcycle(par, cfg, a.experts, a.k, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    for n, v in moe.items():
        np.save(out / f"{n}.npy", v)
    for f in ("groups.npy", "sched.npy", "tokenizer.json"):
        if (src.parent / f).exists():
            shutil.copy(src.parent / f, out.parent / f)
    # cfg.npy gains a 13th entry, the experts per layer, so the trainer loads this as a mixture
    cv = np.load(src.parent / "cfg.npy").astype(I64)
    if len(cv) < 12:
        cv = np.concatenate([cv, np.zeros(12 - len(cv), I64)])
    np.save(out.parent / "cfg.npy", np.concatenate([cv[:12], np.array([a.experts], I64)]))
    print(f"upcycled {src} (d{cfg.D} L{cfg.NL} F{cfg.F}) -> {out}: {a.experts} experts/layer, top-{a.k}, "
          f"{len(moe)} tensors in {time.perf_counter() - t:.1f} s")

    if a.check:
        rng = np.random.default_rng(a.seed)
        ok = True
        for i in range(a.check):
            tok = rng.integers(0, cfg.V, a.check_len).astype(I64)
            d, _ = forward(cfg, par, groups, yarn, t0, tok, 0)
            m, used = forward(cfg, moe, groups, yarn, t0, tok, a.experts, a.k)
            same = np.array_equal(d[0], m[0]) and np.array_equal(d[1], m[1])
            ok &= same
            if i == 0:
                for l in range(cfg.NL):
                    print(f"    layer {l} expert usage: {list(used[l])}")
        print(f"  check: {a.check} x {a.check_len} tokens, dense == mixture bit for bit: {ok}")
        if not ok:
            raise SystemExit("upcycling changed the function -- that is a bug, not a tradeoff")


if __name__ == "__main__":
    main()
