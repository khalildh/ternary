"""FFN code sparsity of a trained hybrid, for splitting the triadic FFN into experts exactly (docs/next_pretraining.md,
mixture of experts, "Dense -> experts by partition"). The exact integer forward (tern/intref_hybrid.py ops, the
checkpoint's RoPE / YaRN tables) over held-out windows; per layer and code side (x, y: F codes each, |code| <= CQ):
the share of codes exactly 0 and |code| <= 1 / 2, and for G groups of F / G codes the share of (token, group) with
every code of the group exactly 0 (an expert that contributes exactly 0 and can be skipped), for groups clustered by
co-zero patterns against random and index-order groups.

    uv run python scripts/research/ffn_sparsity.py CKPT DATA_DIR T N
"""
import json, os, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as DEC
from ternary.paths import RUNS
I64 = np.int64
CK, DD, T, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cfg, par = DEC.load_params(CK)
yarn, t0 = DEC.rope_of(CK)
ids = np.fromfile(os.path.join(DD, "valid.bin"), np.uint16).astype(I64)
rng = np.random.default_rng(0)
wins = [ids[o:o + T] for o in rng.integers(0, len(ids) - T, N)]
F = cfg.F


def layer_codes(tok):
    """The c8 codes (T, 2F) of every layer for one window (Trainer.forward's ops, no tape)."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    D = c.D
    x = IH.embed(tr.W8("E"), tr.e("E"), tok)
    out = []
    for l in range(c.NL):
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, k, v, c))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        mq, ma, _ = IH.RT.inorm(xm, tr.g(f"{l}.gm"), c.D0)
        p = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        out.append(c8)
        xy, axy = IH.pair(c8, ac, c)
        x = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
    return out


codes = [[] for _ in range(cfg.NL)]
for w in wins:
    for l, c8 in enumerate(layer_codes(w)):
        codes[l].append(c8)
codes = [np.concatenate(cs) for cs in codes]


def groups_by_cozero(Z, G):
    """Balanced groups of the F codes: order the codes by the leading eigenvector of their zero-indicator
    correlation and cut into G equal runs (codes that go to 0 together end up together)."""
    Zf = Z.astype(np.float64)
    Zf -= Zf.mean(0)
    C = Zf.T @ Zf
    w, V = np.linalg.eigh(C + 1e-9 * np.eye(C.shape[0]))
    order = np.argsort(V[:, -1])
    return np.array_split(order, G)


def zero_group_share(Z, groups):
    return float(np.mean([Z[:, g].all(axis=1).mean() for g in groups]))


res = {}
Gs = [4, 5, 8, 10, 16, 20, 40]
print("layer side | zero  |c|<=1 |c|<=2 | all-zero groups (clustered / random) for G = " + " ".join(map(str, Gs)))
for l in range(cfg.NL):
    for s, name in ((0, "x"), (1, "y")):
        cc = codes[l][:, s * F:(s + 1) * F]
        Z = cc == 0
        a = np.abs(cc)
        r = {"zero": float(Z.mean()), "le1": float((a <= 1).mean()), "le2": float((a <= 2).mean())}
        for G in Gs:
            r[f"G{G}_clustered"] = zero_group_share(Z, groups_by_cozero(Z, G))
            r[f"G{G}_random"] = zero_group_share(Z, np.array_split(rng.permutation(F), G))
        res[f"{l}{name}"] = r
        gs = "  ".join(f"{r[f'G{G}_clustered']:.3f}/{r[f'G{G}_random']:.3f}" for G in Gs)
        print(f"{l:2d} {name}  | {r['zero']:.3f} {r['le1']:.3f} {r['le2']:.3f} | {gs}", flush=True)
both = []
for l in range(cfg.NL):
    zx, zy = codes[l][:, :F] == 0, codes[l][:, F:] == 0
    pz = 1.0 - (1.0 - zx.mean(1)) * (1.0 - zy.mean(1))   # share of the F^2 pairs exactly 0 per token
    both.append(float(pz.mean()))
print("share of the F^2 pairs exactly 0 per token, by layer:", " ".join(f"{b:.3f}" for b in both))
json.dump({"ckpt": CK, "data": DD, "T": T, "N": N, "res": res, "pairs_zero": both},
          open(RUNS / "ffn_sparsity.json", "w"), indent=1)
