"""Stage 3 reference: an integer-only forward of a converted SmolLM2 (Llama: GQA, SwiGLU, RMSNorm, RoPE theta 1e5,
tied head), in the formats of the integer hybrid (tern/intref_hybrid.py) wherever the two models share a part.

A spec in the style of tern/intref*.py (Python is the language of the references). The conversion writes what the
integer trainer stores for every matrix: an int16 master P = W8 << 8 (so the int8 copy rshr(P, 8) is W8) and a per-row
scale e (Q32; real row = W8 e / 2^32); the optimizer state starts at zero.

Formats (as intref_hybrid unless noted):
  residual x                    int32 Q16, saturating
  norm (input, post-attn, final) inorm of tern/intref.py: int8 q + Q24 unit a (1/rms folded into a), gains Q16
  matrices                      W8 (int8, or trits -1..1) + per-row e (Q32); lin(): rshr(acc rshr(a e, 24), s2)
  q, k, v                       Q12, clamped to +-(2^20 - 1); RoPE on halves with Q14 tables (theta 1e5, 8192 pos.)
  q^, k^, v^                    per head vector levels -L..L (L = 4: two trits), as intref_hybrid.levels
  scores, softmax               rshr(q^ . k^ isq, 23) Q16; iexp; p = rdiv_15 (Q15); O = rshr(p v^, 11) Q16
  GQA                           query head h reads key / value head h // (H / KV)
  attention output, SwiGLU out  absmax int8 rows (intref_hybrid.quant), then W_o / W_down added to the residual
  gate, up                      Q12, clamped to +-(2^20 - 1)                                       (new)
  SiLU                          silu(g) = rshr(g sig[clamp(rshr(g, 4), +-4096)], 16): a Q16 sigmoid table over
                                Q8 inputs in [-16, 16] (8193 entries, from iexp: intref_hybrid.sig_tables);
                                h = rshr(silu up, 8) Q16
  logits                        lin() over the tied E (Q16)

This is the Llama block of the hybrid trainer (tern/intref_hybrid.py Cfg KV = 3, FK = 1: gqa_expand, glu_fwd; the
RoPE tables are its integer ones for theta 1e5, intref_rope with base 100000, the trainer's rope_glob_theta=100000).

`convert(W, ...)` builds the integer model from the float weights; `forward(M, tokens)` the integer logits;
`check()` compares them with smol.py's fake-quant float forward of the same variant; `check_hybrid()` with the
trainer's spec (intref_hybrid.Trainer.forward of the converted checkpoint: the same integers); `ckpt` writes the
converted model as a hybrid trainer state (examples/hybrid_int_train.tern from=DIR / teacher=DIR).

    uv run python scripts/research_smol/intref_smol.py [--variant next6fmt] [--T 64] [--n 4]
    uv run python scripts/research_smol/intref_smol.py --hybrid [--variant next6fmt] [--T 64] [--n 2]
    uv run python scripts/research_smol/intref_smol.py --ckpt DIR [--variant next6fmt] [--B 4] [--T 512]
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern import intref as R  # noqa: E402

I64 = np.int64
I32MAX = (1 << 31) - 1
QKV_MAX = (1 << 20) - 1
SIG_IN = 8            # the sigmoid table's input fraction bits (Q8), |x| <= 16
SIG_N = 16 << SIG_IN  # 4096: entries -4096..4096
SIG_F = 16            # its output, Q16
T_MAX = 8192


def rshr(v, s):
    v = np.asarray(v, dtype=I64)
    return v if s == 0 else (v + (I64(1) << (s - 1))) >> s


SAT = {}


def clampc(v, lim, site=None):
    v = np.asarray(v, dtype=I64)
    if site is not None:
        SAT[site] = SAT.get(site, 0) + int(np.count_nonzero(np.abs(v) > lim))
    return np.clip(v, -lim, lim)


def mm(a, b):
    return R._mm(np.asarray(a, I64), np.asarray(b, I64), exact=True)


def quant(v):
    """absmax int8 rows of a Q16 tensor (intref_hybrid.quant): q, a (Q24)."""
    v = np.asarray(v, dtype=I64)
    m = np.abs(v).max(axis=-1)
    Rq = np.where(m > 0, (I64(127) << 32) // np.maximum(m, 1), 0)
    q = np.sign(v) * ((np.abs(v) * Rq[..., None] + (I64(1) << 31)) >> 32)
    return q, (m << 8) // 127


def lin(q8, a, W8, e, s2, lim, res=None, site=None):
    acc = mm(q8, np.asarray(W8, I64).T)
    mult = rshr(np.asarray(a, I64)[:, None] * np.asarray(e, I64)[None, :], 24)
    y = clampc(rshr(acc * mult, s2), lim, site)
    if res is not None:
        y = clampc(np.asarray(res, I64) + y, I32MAX, "residual")
    return y


def levels(z, nh, dh, L):
    N = z.shape[0]
    v = z.reshape(N, nh, dh)
    M = np.abs(v).max(axis=-1, keepdims=True)
    n = (2 * L * np.abs(v) + M) // np.maximum(2 * M, 1)
    s = (2 * M + L) // (2 * L)
    return (np.sign(v) * n * s).reshape(N, nh * dh)


def rope_table(T, dh, theta):
    """The integer RoPE table (T, dh / 2, 2) Q14 for base theta (tern/intref_rope.py: the hybrid trainer's, no float)."""
    from tern import intref_rope as RI
    return RI.rope_tables(T, dh, base=int(theta))[0]


def rope(x, nh, dh, table):
    N = x.shape[0]
    v = x.reshape(N, nh, dh)
    hd = dh // 2
    c, s = table[:N, None, :, 0], table[:N, None, :, 1]
    x1, x2 = v[..., :hd], v[..., hd:]
    o = np.concatenate([rshr(x1 * c - x2 * s, 14), rshr(x1 * s + x2 * c, 14)], axis=-1)
    return clampc(o, QKV_MAX).reshape(N, nh * dh)


def sigmoid_table():
    from tern import intref_hybrid as IH
    return IH.sig_tables()[0]


def isilu(g, table):
    i = clampc(rshr(g, 12 - SIG_IN), SIG_N) + SIG_N
    return rshr(g * table[i], SIG_F)


def attend(q, k, v, H, KV, dh):
    """causal GQA attention: q (T, H dh), k, v (T, KV dh) Q12 -> O (T, H dh) Q16."""
    T = q.shape[0]
    qh = q.reshape(T, H, dh).transpose(1, 0, 2)
    rep = H // KV
    kh = np.repeat(k.reshape(T, KV, dh).transpose(1, 0, 2), rep, axis=0)
    vh = np.repeat(v.reshape(T, KV, dh).transpose(1, 0, 2), rep, axis=0)
    isq = math.isqrt((1 << 30) // dh)
    S = rshr(mm(qh, kh.transpose(0, 2, 1)) * isq, 23)
    mask = np.tril(np.ones((T, T), dtype=bool))
    S = np.where(mask, S, np.iinfo(I64).min // 4)
    mxs = S.max(axis=-1, keepdims=True)
    e = np.where(mask, R.iexp(np.where(mask, S - mxs, 0)), 0)
    Ss = e.sum(axis=-1, keepdims=True)
    p = ((e << 15) + (Ss >> 1)) // Ss
    O = rshr(mm(p, vh), 11)
    return clampc(O.transpose(1, 0, 2).reshape(T, H * dh), I32MAX)


# ---- conversion ----

def rows_int8(w):
    s = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
    return np.clip(np.round(w / s[:, None]), -127, 127).astype(I64), s


def rows_tern(w):
    """our ternarize_rows rule: sign(w) where |w| > 0.7 mean|w|, least-squares row scale."""
    a = np.abs(w)
    keep = a > 0.7 * a.mean(axis=1, keepdims=True)
    t = (np.sign(w) * keep).astype(I64)
    s = (a * keep).sum(axis=1) / np.maximum(keep.sum(axis=1), 1)
    return t, s


def to_mat(w, kind):
    W8, s = (rows_tern if kind.startswith("tern") else rows_int8)(np.asarray(w, np.float64))
    e = np.round(s * 2**32).astype(I64)
    if kind.startswith("tern"):
        # a trit row whose scale passes the trainer's E_MAX (2^29, real 0.125) is stored as +-2^k in int8 with e / 2^k
        k = np.clip(np.ceil(np.log2(np.maximum(e, 1) / ((1 << 29) - 1))), 0, 6).astype(I64)
        W8 = W8 << k[:, None]
        e = np.round(s * 2**32 / 2.0**k).astype(I64)
    assert e.max() < (1 << 29), "row scale beyond the trainer's E_MAX bound"
    return {"W8": W8, "e": e, "P": (W8 << 8).astype(np.int16)}  # P: the int16 master the trainer stores


def residual_scale(W, emb):
    """r (a power of two): the residual stream carried as x / r, so that a trit E's row scales stay below the trainer's
    E_MAX (2^29: 0.125 per trit; SmolLM2's embedding rows reach 0.34, 85 % of them above 0.125). E, W_o and W_down
    are divided by r, the final norm's gain multiplied by r: the same float function (the RMSNorms are scale invariant
    but for their epsilon; the logits are gf r norm(x) . E / r), with the first-token sink's residual r times further
    from Q16's bound. 1 for an int8 E."""
    if not emb.startswith("tern"):
        return 1
    _, sc = rows_tern(np.asarray(W["model.embed_tokens.weight"], np.float64))
    r = 1
    while sc.max() / r * 2**32 >= (1 << 29) - 1:
        r *= 2
    return r


def rotate_float(W, cfg, sD, sF):
    """SmolLM2's float weights in the basis of the integer rotations (tern/intref_hybrid.py inorm_rot, rot_in,
    rot_heads): an input rotated online to u = s (.) (H v) / 2^r = (sqrt(n) / 2^r) R v (R = diag(s) H / sqrt(n), r =
    rot_shift(n)) reads W R^T 2^r / sqrt(n) = W H^T diag(s) 2^r / n; v's rows per KV head by B = H_DH / sqrt(DH)
    (symmetric), folded back by W_o B (q and k are rotated online after RoPE by the same B). The same float function."""
    from tern import intref_hybrid as IH
    D, F = cfg["hidden_size"], cfg["intermediate_size"]
    H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    dh = D // H
    HD = IH.hmul(np.eye(D, dtype=I64), D).T.astype(np.float64)      # (H_D itself: hmul's rows are H e_i)
    HF = IH.hmul(np.eye(F, dtype=I64), F).T.astype(np.float64)
    hh = IH.sylvester(dh).astype(np.float64) / math.sqrt(dh)
    RD = HD.T * np.asarray(sD, np.float64)[None, :] * 2.0 ** IH.rot_shift(D) / D      # W -> W RD
    RF = HF.T * np.asarray(sF, np.float64)[None, :] * 2.0 ** IH.rot_shift(F) / F
    Bq, Bkv = np.kron(np.eye(H), hh), np.kron(np.eye(KV), hh)
    out = dict(W)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        a, m = p + "self_attn.", p + "mlp."
        for n in ("q_proj", "k_proj"):
            out[a + n + ".weight"] = np.asarray(W[a + n + ".weight"], np.float64) @ RD
        out[a + "v_proj.weight"] = Bkv @ np.asarray(W[a + "v_proj.weight"], np.float64) @ RD
        out[a + "o_proj.weight"] = np.asarray(W[a + "o_proj.weight"], np.float64) @ Bq @ RD
        for n in ("gate_proj", "up_proj"):
            out[m + n + ".weight"] = np.asarray(W[m + n + ".weight"], np.float64) @ RD
        out[m + "down_proj.weight"] = np.asarray(W[m + "down_proj.weight"], np.float64) @ RF
    return out


def convert(W, cfg, w_attn="int8", w_ffn="int8", emb="tern_ours", kvq=4, rscale=None, rot=False):
    """The integer model from float weights W (name -> float array, SmolLM2's names); rscale: residual_scale's r
    (None: the smallest that fits); rot: in the basis of the online rotations (rotate_float; signs M["rot"])."""
    r = residual_scale(W, emb) if rscale is None else rscale
    M = {"cfg": dict(cfg), "kvq": kvq, "rscale": r, "rot": None}
    if rot:
        from tern import intref_hybrid as IH
        sD, sF = IH.rot_signs(cfg["hidden_size"], 1), IH.rot_signs(cfg["intermediate_size"], 2)
        W = rotate_float(W, cfg, sD, sF)
        M["rot"] = (sD, sF)
    M["E"] = to_mat(np.asarray(W["model.embed_tokens.weight"], np.float64) / r, emb)
    M["lnf"] = np.round(np.asarray(W["model.norm.weight"], np.float64) * r * 2**16).astype(I64)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w = np.asarray(W[p + "self_attn." + n + ".weight"], np.float64)
            M[p + n] = to_mat(w / r if n == "o_proj" else w, w_attn)
        for n in ("gate_proj", "up_proj", "down_proj"):
            w = np.asarray(W[p + "mlp." + n + ".weight"], np.float64)
            M[p + n] = to_mat(w / r if n == "down_proj" else w, w_ffn)
        M[p + "ln1"] = np.round(np.asarray(W[p + "input_layernorm.weight"], np.float64) * 2**16).astype(I64)
        M[p + "ln2"] = np.round(np.asarray(W[p + "post_attention_layernorm.weight"], np.float64) * 2**16).astype(I64)
    M["rope"] = rope_table(T_MAX, cfg["hidden_size"] // cfg["num_attention_heads"], cfg["rope_theta"])
    M["sig"] = sigmoid_table()
    return M


HYB_NAMES = {"q_proj": "qkv", "o_proj": "o", "gate_proj": "xy", "down_proj": "C"}


def hybrid_params(M):
    """The converted model as the hybrid trainer's parameters {name: P (int16 master), name.e, gains Q16}: qkv = the
    rows of q, k, v; xy = the rows of gate, up; C = W_down (D x F); gains ga (input norm), gm (post-attention), gf."""
    cfg = M["cfg"]
    par = {"E": M["E"]["P"].astype(I64), "E.e": M["E"]["e"], "gf": M["lnf"]}
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for n, parts in (("qkv", ("q_proj", "k_proj", "v_proj")), ("o", ("o_proj",)), ("xy", ("gate_proj", "up_proj")),
                         ("C", ("down_proj",))):
            par[f"{l}.{n}"] = np.concatenate([M[p + q]["P"].astype(I64) for q in parts])
            par[f"{l}.{n}.e"] = np.concatenate([M[p + q]["e"] for q in parts])
        par[f"{l}.ga"], par[f"{l}.gm"] = M[p + "ln1"], M[p + "ln2"]
    return par


def hybrid_cfg(M, B, T):
    from tern import intref_hybrid as IH
    c = M["cfg"]
    return IH.Cfg(c["vocab_size"], c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                  c["intermediate_size"], M["kvq"] or 4, B, T, KV=c["num_key_value_heads"], FK=1)


def hybrid_trainer(M, B, T):
    """intref_hybrid's Trainer of the converted model (qlevels = KVQ: q quantized as k and v; theta 1e5)."""
    from tern import intref_hybrid as IH
    cfg = hybrid_cfg(M, B, T)
    assert M["kvq"], "the hybrid trainer quantizes k and v (KVQ >= 1): a variant with kvq"
    return IH.Trainer(cfg, hybrid_params(M), qlevels=M["kvq"], rope_glob=(0, int(M["cfg"]["rope_theta"])),
                      etrit=int(IH.is_trit_master(M["E"]["P"].astype(I64))), rot=M.get("rot"))


def save_ckpt(M, out, B, T, tokenizer=None):
    """A hybrid trainer state (examples/hybrid_int_train.tern save_state's files without the optimizer state: from=DIR
    starts a fresh optimizer, teacher=DIR reads the weights): cfg.npy, NAME.npy (int16) / NAME.e.npy, the gains,
    qlevels.npy, rope_glob.npy (full, theta), the tokenizer."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = hybrid_cfg(M, B, T)
    np.save(out / "cfg.npy", cfg.vec())
    for n, v in hybrid_params(M).items():
        if n.endswith(".e"):
            np.save(out / f"{n}.npy", np.asarray(v, I64))
        elif "." in n and n.split(".")[1] in ("ga", "gm") or n == "gf":
            np.save(out / f"{n}.npy", np.asarray(v, I64))
        else:
            assert np.abs(v).max() <= 32512
            np.save(out / f"{n}.npy", np.asarray(v, np.int16))
    np.save(out / "qlevels.npy", np.array([M["kvq"]], I64))
    np.save(out / "rope_glob.npy", np.array([0, int(M["cfg"]["rope_theta"])], I64))
    if M.get("rot") is not None:        # the online rotations' signs [s_D | s_F] (the trainer's RUN/rot.npy)
        np.save(out / "rot.npy", np.concatenate(M["rot"]).astype(I64))
    if tokenizer is not None:
        (out / "tokenizer.json").write_bytes(Path(tokenizer).read_bytes())
    return cfg


def forward(M, tokens):
    cfg = M["cfg"]
    H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    D = cfg["hidden_size"]
    dh = D // H
    L = M["kvq"]
    tok = np.asarray(tokens)
    E = M["E"]
    x = clampc(rshr(E["W8"][tok] * E["e"][tok][:, None], 16), I32MAX)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        q8, a = R.inorm(x, M[p + "ln1"])
        q = rope(lin(q8, a, M[p + "q_proj"]["W8"], M[p + "q_proj"]["e"], 20, QKV_MAX, site="q"), H, dh, M["rope"])
        k = rope(lin(q8, a, M[p + "k_proj"]["W8"], M[p + "k_proj"]["e"], 20, QKV_MAX, site="k"), KV, dh, M["rope"])
        v = lin(q8, a, M[p + "v_proj"]["W8"], M[p + "v_proj"]["e"], 20, QKV_MAX, site="v")
        if L:
            q, k, v = levels(q, H, dh, L), levels(k, KV, dh, L), levels(v, KV, dh, L)
        O = attend(q, k, v, H, KV, dh)
        x = lin(*quant(O), M[p + "o_proj"]["W8"], M[p + "o_proj"]["e"], 16, I32MAX, res=x)
        q8, a = R.inorm(x, M[p + "ln2"])
        g = lin(q8, a, M[p + "gate_proj"]["W8"], M[p + "gate_proj"]["e"], 20, QKV_MAX, site="gate")
        u = lin(q8, a, M[p + "up_proj"]["W8"], M[p + "up_proj"]["e"], 20, QKV_MAX, site="up")
        h = clampc(rshr(isilu(g, M["sig"]) * u, 8), I32MAX)  # Q12 x Q12 = Q24 -> Q16
        x = lin(*quant(h), M[p + "down_proj"]["W8"], M[p + "down_proj"]["e"], 16, I32MAX, res=x)
    q8, a = R.inorm(x, M["lnf"])
    return lin(q8, a, E["W8"], E["e"], 16, I32MAX)  # logits Q16


def load_converted(variant, rot=False, kvq=None):
    sys.path.insert(0, str(Path(__file__).parent))
    import smol
    cfg = smol.load_config()
    W = {k: np.array(v) for k, v in smol.load_weights().items()}
    qc = smol.VARIANTS[variant]
    M = convert(W, cfg, qc.w_attn if qc.w_attn != "f" else "int8", qc.w_ffn if qc.w_ffn != "f" else "int8",
                qc.emb if qc.emb != "f" else "int8", qc.kvq if kvq is None else kvq, rot=rot)
    return M, smol


def check_hybrid(variant="next6fmt", T=64, n=2):
    """forward (this file's) against intref_hybrid's Trainer.forward of the converted state: equal logits."""
    import pickle
    M, smol = load_converted(variant)
    ev = pickle.loads((smol.RUNS / "smol" / "eval_mixnext_256.pkl").read_bytes())
    tr = hybrid_trainer(M, 1, T)
    for c, t, _ in ev[:n]:
        ids = np.asarray((c + t)[:T + 1], I64)
        li = forward(M, ids[:T])
        f = tr.forward(ids[:T], ids[1:T + 1])
        same = np.array_equal(li, f["logits"])
        print(f"T {T}: logits equal: {same} (max |d| {np.abs(li - f['logits']).max()}), loss sum {int(f['loss'].sum())}",
              flush=True)
        assert same


def check(variant="next6fmt", T=64, n=4):
    """Integer logits vs smol.py's fake-quant float forward (same variant) on n windows of the eval set."""
    import pickle
    import mlx.core as mx
    sys.path.insert(0, str(Path(__file__).parent))
    import smol
    smol.setup_memory(4.0, 0.5)
    cfg = smol.load_config()
    W = smol.load_weights()
    qc = smol.VARIANTS[variant]
    Wn = {k: np.array(v) for k, v in W.items()}
    M = convert(Wn, cfg, qc.w_attn if qc.w_attn != "f" else "int8", qc.w_ffn if qc.w_ffn != "f" else "int8",
                qc.emb if qc.emb != "f" else "int8", qc.kvq)
    Qf = smol.quantize_weights(W, qc, cfg)
    ev = pickle.loads((smol.RUNS / "smol" / "eval_mixnext_256.pkl").read_bytes())
    for c, t, _ in ev[:n]:
        ids = (c + t)[:T]
        li = forward(M, ids).astype(np.float64) / 2**16
        lf = np.array(smol.forward(Qf, mx.array([ids]), qc, cfg)[0], dtype=np.float64)

        def lsm(z):
            z = z - z.max(-1, keepdims=True)
            return z - np.log(np.exp(z).sum(-1, keepdims=True))
        a, b = lsm(lf), lsm(li)
        kl = (np.exp(a) * (a - b)).sum(-1)
        nll_f = -a[np.arange(T - 1), ids[1:]].mean()
        nll_i = -b[np.arange(T - 1), ids[1:]].mean()
        print("clamped entries:", dict(SAT))
        SAT.clear()
        print(f"T {T}: max|dlogit| {np.abs(li - lf).max():.3f}, mean KL(float sim || int) {kl.mean():.5f}, "
              f"same top {np.mean(a.argmax(-1) == b.argmax(-1)):.3f}, nll sim {nll_f:.4f} int {nll_i:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="next6fmt")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--rot", action="store_true", help="in the basis of the online rotations (rotate_float)")
    ap.add_argument("--kvq", type=int, default=None, help="q / k / v levels (default: the variant's)")
    a = ap.parse_args()
    if a.ckpt:
        M, smol = load_converted(a.variant, a.rot, a.kvq)
        c = save_ckpt(M, a.ckpt, a.B, a.T, smol.MODEL_DIR / "tokenizer.json")
        print(f"{a.ckpt}: cfg {c.vec().tolist()}")
    elif a.hybrid:
        check_hybrid(a.variant, a.T, a.n)
    else:
        check(a.variant, a.T, a.n)
