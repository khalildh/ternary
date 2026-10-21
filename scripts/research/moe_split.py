"""The triadic FFN as a sum of experts, exactly: split the cube's F^2 pairs into groups, each expert's partial int64 sum
over its pairs, one scale / round / residual after the sum: every layer and the logits equal the dense model's bit for
bit (and differ when every expert rounds its own output). docs/next_pretraining.md, mixture of experts.

    uv run python scripts/research/moe_split.py [CKPT]
"""
import os, sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as DEC
I64 = np.int64
CK = sys.argv[1] if len(sys.argv) > 1 else "runs/pile5/step_14783"
cfg, par = DEC.load_params(CK); yarn, t0 = DEC.rope_of(CK)
ids = np.fromfile("data/pile-v5/valid.bin", np.uint16).astype(I64)
T = 256; tok = ids[5000:5000 + T]
rng = np.random.default_rng(0)
FF = cfg.F * cfg.F
splits = {"random 8": np.array_split(rng.permutation(FF), 8),
          "contiguous 16": np.array_split(np.arange(FF), 16),
          "by x-code 5": [np.array([i * cfg.F + j for i in range(g0, g0 + 16) for j in range(cfg.F)]) for g0 in range(0, 80, 16)]}

def cube_experts(xy, axy, C8, eC, xm, cfg, groups, round_each=False):
    """The cube as a sum of experts: each expert's partial int64 sum over its pairs; one scale / round / residual."""
    C8 = np.asarray(C8)
    a2 = IH.rshr(axy * IH.sqd(cfg.D0), 14)
    mult = IH.rshr(a2[:, None] * np.asarray(eC, I64)[None, :], 34)
    if not round_each:
        acc = sum(IH.mm(xy[:, g], C8[:, g].T) for g in groups)
        y = IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX)
    else:                                     # the wrong way: every expert rounds its own output
        y = sum(IH.clampc(IH.rshr(IH.mm(xy[:, g], C8[:, g].T) * mult, 22), IH.I32MAX) for g in groups)
    return IH.clampc(np.asarray(xm, I64) + y, IH.I32MAX)

def forward(mode):
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    D = c.D; x = IH.embed(tr.W8("E"), tr.e("E"), tok); per_layer = []
    for l in range(c.NL):
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c); v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, k, v, c))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        mq, ma, _ = IH.RT.inorm(xm, tr.g(f"{l}.gm"), c.D0)
        p = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c); xy, axy = IH.pair(c8, ac, c)
        ref = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
        if mode is not None:
            name, round_each = mode
            out = cube_experts(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c, splits[name], round_each)
            per_layer.append((np.array_equal(out, ref), int(np.abs(out - ref).max())))
            x = out
        else:
            x = ref
    fq, fa, _ = IH.RT.inorm(x, tr.g("gf"), c.D0)
    return IH.lin(fq, fa, tr.W8("E"), tr.e("E"), 16, IH.I32MAX), per_layer

base, _ = forward(None)
for name in splits:
    for round_each in (False, True):
        lg, pl = forward((name, round_each))
        ok = all(e for e, _ in pl)
        print(f"{name:14s} {'round each expert' if round_each else 'one rounding    '}: every layer equal: {ok}, "
              f"max |diff| per layer {max(d for _, d in pl)}, logits identical: {np.array_equal(lg, base)}", flush=True)
