"""Weight-space programming on an integer hybrid: an instrumented exact forward and integer weight edits.

Model(ckpt).forward(ids) runs lens/patching.py HybridRef's forward (tern/intref_hybrid.py Trainer.forward op for op,
the decoder's logits position by position) on one sequence and records, per layer, the attention probabilities
(H, T, T) Q15, the residual before / after each sublayer, the per-head outputs written to the residual (head h's
columns of o applied to its slice of the quantized attention output, linear in o's int8 weights) and the FFN codes.
Edits: weight overrides {name: int16 master array} (the stored dtype), and activation hooks as patching.apply_edits.

save_ckpt(base, out, overrides): a checkpoint directory that decoders read (build/hybrid_int_gen): the run-level files
linked from the base run, the step's files linked except the overridden ones, written as int16 .npy.

Python, not tern: analysis glue over the numpy reference (tern/intref_hybrid*.py) and lens/patching.py.
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_hybrid_decode as HD  # noqa: E402
from tern import intref_train as RT  # noqa: E402

I64 = np.int64
CK = ROOT / "runs" / "next6-l8" / "step_03973"
TOK = ROOT / "runs" / "next6-l8" / "tokenizer.json"


def tokenizer():
    from ternary.tokens import Tokenizer
    return Tokenizer(str(TOK))


class Model:
    def __init__(self, ckpt=CK, overrides=None):
        self.cfg, self.par = HD.load_params(str(ckpt))
        for n, v in (overrides or {}).items():
            self.par[n] = np.asarray(v, I64)
        self.set_weights()

    def set_weights(self):
        cfg, par = self.cfg, self.par
        self.W = {n: IH.w8(par[n]) for n, _, _ in IH.mat_names(cfg)}
        self.e = {n: np.asarray(par[n + ".e"], I64) for n, _, _ in IH.mat_names(cfg)}
        self.g = {n: np.asarray(par[n], I64).reshape(-1) for n in IH.gain_names(cfg)}
        self.table, self.tableq = IH.ckpt_tables(cfg, cfg.T)

    def head(self, fq, fa):
        from lens import inspector as I
        return I.hybrid_head(self.cfg, fq, fa, self.W.__getitem__, self.e.__getitem__)

    def forward(self, ids, keep_probs=True, want_logits=None, edits=None, layers_probs=None):
        """ids: one sequence. Returns dict: logits (positions want_logits, two-level log p Q16), rec."""
        from lens.patching import apply_edits
        c0 = self.cfg
        toks = np.asarray(ids, I64)[None]
        B, T = toks.shape
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, B, T, c0.CQ, D0=c0.D0, NG=getattr(c0, "NG", 0))
        D, N, Hh, DH = c.D, B * T, c.H, c.DH
        W, e, gn = self.W, self.e, self.g
        rec = {"probs": {}, "headout": {}}

        def hook(key, v):
            v = apply_edits(key, v.reshape(B, T, -1), edits)
            rec[key] = v[0]
            return v.reshape(N, -1)

        x = hook("embed", IH.embed(W["E"], e["E"], toks.reshape(-1)))
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, gn[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W[f"{l}.qkv"], e[f"{l}.qkv"], 20, IH.QKV_MAX)
            tk, tq = IH.ckpt_layer_tables(c0, c0.T, l, (self.table, self.tableq))
            q = IH.q_quant(IH.rope(qkv[:, :D], c, tq), c, getattr(c0, "qlevels", 0))
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            lc = IH.ckpt_lcfg(c0, c, l)
            p = IH.probs(q, k, lc)                                     # (B, H, T, T)
            if edits and f"{l}.probs" in edits:
                p = edits[f"{l}.probs"](p)
            if keep_probs and (layers_probs is None or l in layers_probs):
                rec["probs"][l] = p[0].astype(np.int32)
            O = IH.clampc(IH.unheads(IH.rshr(IH.mm(p, IH.heads(v, lc)), IH.head_bits(lc) - 4), lc), IH.I32MAX)
            O = hook(f"{l}.heads", IH.gate_of(W.get(f"{l}.g"), e.get(f"{l}.g"), hq, ha, O, c.H))
            o8, ao = IH.quant(O)
            # per-head contributions (before the final rshr / clamp of lin: linear in o8 and o's rows)
            mult = IH.rshr(np.asarray(ao, I64)[:, None] * e[f"{l}.o"][None, :], 24)        # (N, D)
            Wo = np.asarray(W[f"{l}.o"], I64)                                              # (D out, D in)
            hc = np.stack([IH.rshr(IH.mm(o8[:, h * DH:(h + 1) * DH], Wo[:, h * DH:(h + 1) * DH].T) * mult, 16)
                           for h in range(Hh)], 1)                                         # (N, H, D)
            rec["headout"][l] = hc
            y = hook(f"{l}.attn", IH.lin(o8, ao, W[f"{l}.o"], e[f"{l}.o"], 16, IH.I32MAX))
            xm = hook(f"{l}.mid", IH.clampc(x + y, IH.I32MAX))
            mq, ma, _ = RT.inorm(xm, gn[f"{l}.gm"], c.D0)
            pp = IH.lin(mq, ma, W[f"{l}.xy"], e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(pp, c)
            c8 = hook(f"{l}.hidden", c8)
            xy, axy = IH.pair(c8, ac, c)
            rec[f"{l}.axy"] = axy
            acc = IH.mm(xy, np.asarray(W[f"{l}.C"]).T)
            a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
            mult = IH.rshr(a2[:, None] * e[f"{l}.C"][None, :], 34)
            y = hook(f"{l}.ffn", IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX))
            x = hook(f"{l}.resid", IH.clampc(xm + y, IH.I32MAX))
        out = {"rec": rec}
        if want_logits is not None:
            xl = x[np.asarray(want_logits)]
            fq, fa, _ = RT.inorm(xl, gn["gf"], c.D0)
            out["head"] = self.head(fq, fa)
            out["logits"] = out["head"]["logits"]
        return out


def save_ckpt(out, overrides, base=CK):
    """A decodable checkpoint dir out/step (run files linked) with overrides {name: int16 array}; returns its path."""
    base = Path(base)
    run = Path(out)
    step = run / base.name
    step.mkdir(parents=True, exist_ok=True)
    for f in base.parent.iterdir():
        if f.is_file() and not (run / f.name).exists():
            os.symlink(f, run / f.name)
    for f in base.iterdir():
        dst = step / f.name
        name = f.name[:-4] if f.name.endswith(".npy") else None
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if name in overrides:
            a = np.asarray(overrides[name])
            ref = np.load(f)
            assert a.shape == ref.shape, (name, a.shape, ref.shape)
            info = np.iinfo(ref.dtype)
            assert a.min() >= info.min and a.max() <= info.max, (name, "out of the stored dtype's range")
            np.save(dst, a.astype(ref.dtype))
        else:
            os.symlink(f, dst)
    return step
