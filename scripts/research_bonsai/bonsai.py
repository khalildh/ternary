"""Ternary-Bonsai-1.7B (PrismML, Qwen3-1.7B made ternary) in MLX, with our integer hybrid's activation formats
simulated, on the windows next6 and SmolLM2 were measured on (docs/smollm_conversion.md).

Python, not tern: MLX evaluation and Hugging Face downloads / tokenizers are on CLAUDE.md's list of Python's uses.
The forward is written here (no mlx-lm) so every quantization site is explicit; the evaluation text, quantizers and
multiple-choice scoring are smol.py's (scripts/research_smol/), so the numbers compare with that doc's.

Bonsai's weights are ternary already (checked by `inspect`), so the question here is what our *activation* formats
cost a strong ternary model, with no training:

    act8   int8 per-token absmax at every matrix input (our forward's quant / inorm outputs)
    kvq    q, k (after RoPE) and v per head vector to -L..L levels (L = 4: two balanced trits, next6's qlevels)
    w      "given": Bonsai's weights as stored; "trow": re-fit to our format (trits with one scale per output row,
           least squares on Bonsai's own trits); "tern_ours": our ternarize_rows rule on the stored values
    emb    the tied embedding / head: "f" (as stored: also ternary per group), "int8" (per row), "trow" (its trits,
           one scale per row: the hybrid's trit E format), "tern_ours" (our ternarize_rows rule on it)

`inspect` shows Bonsai's format: every matrix and the embedding are trits times one fp16 scale per group of 128
inputs (31-43 % zeros); ours is trits (or int8) times one scale per output row.

    uv run python scripts/research_bonsai/bonsai.py inspect
    uv run --with torch --with transformers python scripts/research_bonsai/bonsai.py check
    uv run python scripts/research_bonsai/bonsai.py eval [--variants float,act8,...] [--windows 64] [--tasks]
"""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research_smol"))
import smol  # noqa: E402
from ternary.paths import DATA, RUNS  # noqa: E402

MODEL_DIR = DATA / "bonsai" / "Ternary-Bonsai-1.7B-unpacked"
OUT = RUNS / "bonsai"

LIN_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
LIN_FFN = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class V:
    name: str
    act8: bool = False
    kvq: int = 0
    w: str = "given"
    emb: str = "f"
    hrot: bool = False   # q, k, v rotated per head by H_dh / sqrt(dh) before kvq, the output rotated back: exact in
                         # float (q.k unchanged; attention mixes positions only), no weight changes


VARIANTS = {v.name: v for v in [
    V("float"),
    V("act8", act8=True),
    V("kvq4", kvq=4),
    V("act8_kvq4", act8=True, kvq=4),
    V("act8_kvq8", act8=True, kvq=8),
    V("act8_kvq16", act8=True, kvq=16),
    V("hrot", hrot=True),   # must equal float (the rotation alone is exact)
    V("act8_kvq4_hrot", act8=True, kvq=4, hrot=True),
    V("act8_kvq8_hrot", act8=True, kvq=8, hrot=True),
    V("trow", w="trow"),
    V("int8E", emb="int8"),
    V("tritE", emb="tern_ours"),
    V("trowE", emb="trow"),
    V("trow_all", w="trow", emb="trow"),
    V("act8_kvq4_trow", act8=True, kvq=4, w="trow"),
    V("ours_full", act8=True, kvq=4, w="trow", emb="trow"),
    V("ours_int8E", act8=True, kvq=4, w="trow", emb="int8"),
    V("ours_full_hrot", act8=True, kvq=4, w="trow", emb="trow", hrot=True),
    V("int8w", w="int8", emb="int8"),   # next6's matrices: int8 per row (absmax), E int8 per row
    V("next6fmt_kvq8_hrot", act8=True, kvq=8, w="int8", emb="tern_ours", hrot=True),
    V("next6fmt_int8E_kvq8_hrot", act8=True, kvq=8, w="int8", emb="int8", hrot=True),
    V("next6fmt_kvq4_hrot", act8=True, kvq=4, w="int8", emb="tern_ours", hrot=True),
    V("ours_kvq8_hrot", act8=True, kvq=8, w="trow", emb="trow", hrot=True),
]}


def load_config():
    return json.loads((MODEL_DIR / "config.json").read_text())


def load_weights():
    return mx.load(str(MODEL_DIR / "model.safetensors"))   # as stored (fp16): 3.4 GB


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


# ---- the weights' structure ----

def trit_structure(w, group=None):
    """How ternary a stored matrix is: per row (or per group of `group` inputs), the distinct |w| values.
    Returns (fraction of rows / groups with one nonzero magnitude, fraction of zeros, scale spread)."""
    w = np.asarray(w.astype(mx.float32))
    if group:
        w = w.reshape(w.shape[0], -1, group).reshape(-1, group)
    a = np.abs(w)
    mx_ = a.max(axis=1, keepdims=True)
    nz = a > 0
    # one magnitude per row: every nonzero |w| equals the row's max (up to fp16 rounding)
    one = np.all(~nz | (np.abs(a - mx_) <= 1e-3 * mx_), axis=1)
    return float(one.mean()), float(1 - nz.mean())


def inspect():
    cfg = load_config()
    W = load_weights()
    keys = sorted(W)
    print(f"{len(keys)} tensors; dtypes {sorted({str(W[k].dtype) for k in keys})}")
    for k in keys[:3] + [k for k in keys if "layers.0." in k]:
        print(f"  {k:55s} {tuple(W[k].shape)} {W[k].dtype}")
    print("\nternary structure (fraction of rows / groups with a single nonzero magnitude; zeros):")
    for name in ["model.embed_tokens.weight"] + [f"model.layers.{l}.{m}.weight" for l in (0, 13, 27)
                                                for m in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")]:
        w = W[name]
        r = {"row": trit_structure(w)}
        for g in (64, 128, 256):
            if w.shape[1] % g == 0:
                r[f"g{g}"] = trit_structure(w, g)
        print(f"  {name:45s} " + "  ".join(f"{k}: {a:.3f}/{z:.3f}" for k, (a, z) in r.items()))
    print("\nnot-matrices:", [k for k in keys if "layers.0." in k and W[k].ndim == 1])
    return cfg


# ---- quantizers ----

def trow(w):
    """Bonsai's trits with one least-squares scale per output row (our matrices' format: trits + a row scale).
    The trits are Bonsai's own (sign where the stored value is nonzero); the row scale minimizes |w - s t|^2."""
    t = mx.sign(w)
    s = mx.sum(w * t, axis=-1, keepdims=True) / mx.maximum(mx.sum(mx.abs(t), axis=-1, keepdims=True), 1.0)
    return s * t


def qw(w, kind):
    if kind in ("given", "f"):
        return w
    if kind == "trow":
        return trow(w)
    return smol.WQ[kind](w)


# ---- RoPE: Qwen3's YaRN tables, as transformers computes them ----

def yarn_tables(T, cfg):
    """cos, sin (T, head_dim) of transformers' 'yarn' rope (_compute_yarn_parameters, truncate=True): the blended
    inverse frequencies, and the attention factor 0.1 ln(factor) + 1 multiplied into cos and sin."""
    dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    base = cfg["rope_theta"]
    rs = cfg.get("rope_scaling") or {}
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    inv = 1.0 / pos_freqs
    att = 1.0
    if rs.get("rope_type") == "yarn":
        f = rs["factor"]
        omax = rs["original_max_position_embeddings"]
        bf, bs = rs.get("beta_fast", 32), rs.get("beta_slow", 1)
        att = rs.get("attention_factor") or (0.1 * math.log(f) + 1.0)

        def corr(nrot):
            return (dim * math.log(omax / (nrot * 2 * math.pi))) / (2 * math.log(base))
        lo, hi = max(math.floor(corr(bf)), 0), min(math.ceil(corr(bs)), dim - 1)
        if lo == hi:
            hi += 0.001
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - lo) / (hi - lo), 0, 1)
        extra = 1 - ramp
        inv = (1.0 / (f * pos_freqs)) * (1 - extra) + inv * extra
    # transformers computes inv_freq in float32 and the angles in float32
    inv = inv.astype(np.float32)
    ang = np.arange(T, dtype=np.float32)[:, None] * inv[None, :]
    emb = np.concatenate([ang, ang], axis=-1)
    return mx.array(np.cos(emb) * att, dtype=mx.float32), mx.array(np.sin(emb) * att, dtype=mx.float32)


def rope(x, cos, sin):
    """x (B, H, T, dh), rotate_half (non-interleaved halves)."""
    h = x.shape[-1] // 2
    rot = mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)
    return x * cos + rot * sin


# ---- the model ----

def prepare(W, v: V, cfg):
    """The weights the forward reads: the stored fp16 matrices and E, re-fit per v.w / v.emb where they are used
    (lin(), embed(), head(): one layer / one vocabulary chunk at a time, so no variant keeps a second copy; every
    re-fit is per row, so chunking does not change it), norms float32."""
    Q = {"E": W["model.embed_tokens.weight"]}
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for n in LIN_ATTN:
            Q[p + n] = W[p + "self_attn." + n + ".weight"]
        for n in LIN_FFN:
            Q[p + n] = W[p + "mlp." + n + ".weight"]
        for a, b in (("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"),
                     ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")):
            Q[p + a] = W[p + b + ".weight"].astype(mx.float32)
    Q["lnf"] = W["model.norm.weight"].astype(mx.float32)
    mx.eval(Q)
    return Q


def lin(x, w, kind="given"):
    return x @ qw(w.astype(mx.float32), kind).T


VCHUNK = 16384  # vocabulary rows of E per head matmul: 16384 x 2048 x 4 B = 128 MB


def embed(Q, ids, kind):
    return qw(Q["E"][ids].astype(mx.float32), kind)


def head(Q, h, kind):
    """logits h @ E^T (E re-fit per row as kind), VCHUNK vocabulary rows at a time."""
    E = Q["E"]
    return mx.concatenate([h @ qw(E[i: i + VCHUNK].astype(mx.float32), kind).T
                           for i in range(0, E.shape[0], VCHUNK)], axis=-1)


def hidden(Q, ids, v: V, cfg, tabs):
    """Final normed hidden states (B, T, D) of ids (B, T), float32 compute."""
    D = cfg["hidden_size"]
    H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    dh = cfg.get("head_dim") or D // H
    eps = cfg["rms_norm_eps"]
    B, T = ids.shape
    cos, sin = tabs[0][:T], tabs[1][:T]
    act = smol.q_act8 if v.act8 else (lambda z: z)
    Bh = mx.array(smol.hadamard(dh) / math.sqrt(dh), mx.float32) if v.hrot else None
    x = embed(Q, ids, v.emb)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        h = act(mx.fast.rms_norm(x, Q[p + "ln1"], eps))
        q = lin(h, Q[p + "q_proj"], v.w).reshape(B, T, H, dh)
        k = lin(h, Q[p + "k_proj"], v.w).reshape(B, T, KV, dh)
        vv = lin(h, Q[p + "v_proj"], v.w).reshape(B, T, KV, dh).transpose(0, 2, 1, 3)
        q = mx.fast.rms_norm(q, Q[p + "qn"], eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k, Q[p + "kn"], eps).transpose(0, 2, 1, 3)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if v.hrot:
            q, k, vv = q @ Bh, k @ Bh, vv @ Bh
        if v.kvq:
            q, k, vv = smol.q_levels(q, v.kvq), smol.q_levels(k, v.kvq), smol.q_levels(vv, v.kvq)
        o = mx.fast.scaled_dot_product_attention(q, k, vv, scale=1.0 / math.sqrt(dh), mask="causal")
        if v.hrot:
            o = o @ Bh   # symmetric and orthogonal: its own inverse
        o = act(o.transpose(0, 2, 1, 3).reshape(B, T, H * dh))
        x = x + lin(o, Q[p + "o_proj"], v.w)
        h = act(mx.fast.rms_norm(x, Q[p + "ln2"], eps))
        g = lin(h, Q[p + "gate_proj"], v.w)
        m = act(mx.sigmoid(g) * g * lin(h, Q[p + "up_proj"], v.w))
        x = x + lin(m, Q[p + "down_proj"], v.w)
        mx.eval(x)   # one layer at a time: the fp16 -> f32 copies of its matrices are freed before the next
    return act(mx.fast.rms_norm(x, Q["lnf"], eps))


def logits(Q, ids, v, cfg, tabs):
    return head(Q, hidden(Q, ids, v, cfg, tabs), v.emb)


# ---- evaluation: bits per byte on modelbench's windows, KL and top-1 agreement with the float model ----

SPECIAL_MAP = {"<|endoftext|>": "<|endoftext|>", "<|system|>": "<|im_start|>", "<|user|>": "<|im_start|>",
               "<|assistant|>": "<|im_start|>", "<|end|>": "<|im_end|>"}


def build_eval(n_windows=64, length=256):
    """smol.build_eval's windows (next6's modelbench windows: the first n_windows x 257 tokens of
    data/mix-next/valid.bin) decoded to bytes and re-encoded for Qwen3; specials one token each (counted 1 byte)."""
    tok = tokenizer()
    sid = {k: tok.token_to_id(s) for k, s in SPECIAL_MAP.items()}
    assert all(i is not None for i in sid.values()), sid
    data = DATA / "mix-next" / "valid.bin"
    our_tok = DATA / "mix-next" / "tokenizer.json"
    arr = np.fromfile(data, dtype=np.uint32)[: n_windows * (length + 1)].reshape(n_windows, length + 1)
    pieces, specials = smol.piece_bytes(our_tok)

    out = []
    for w in arr:
        nbytes = sum(1 if pieces[int(t)] is None else len(pieces[int(t)]) for t in w[1:])
        segs = []
        for part in (w[:1], w[1:]):
            ids = []
            buf = bytearray()
            for t in part:
                t = int(t)
                if pieces[t] is None:
                    if buf:
                        ids += tok.encode(bytes(buf).decode("utf-8", errors="replace"), add_special_tokens=False).ids
                        buf = bytearray()
                    ids.append(sid.get(specials.get(t, ""), sid["<|endoftext|>"]))
                else:
                    buf += pieces[t]
            if buf:
                ids += tok.encode(bytes(buf).decode("utf-8", errors="replace"), add_special_tokens=False).ids
            segs.append(ids)
        out.append((segs[0], segs[1], nbytes))
    return out


ROWS = 256  # head rows at once: 256 x 151669 x 4 B = 155 MB per logits chunk


def eval_lm(W, cfg, ev, names, batch=4):
    """bits per byte of every variant, and per variant the KL(float || variant) per token and top-1 agreement."""
    tabs = yarn_tables(max(len(c) + len(t) for c, t, _ in ev) + 1, cfg)
    res = {n: {"nll": 0.0, "kl": 0.0, "agree": 0.0} for n in names}
    ntok = nbytes = 0
    Qs = {}
    t0 = time.time()
    for i in range(0, len(ev), batch):
        chunk = ev[i: i + batch]
        seqs = [c + t for c, t, _ in chunk]
        L = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), L), dtype=np.int32)
        mask = np.zeros((len(seqs), L - 1), dtype=bool)
        for j, (s, (c, _, _)) in enumerate(zip(seqs, chunk)):
            ids[j, : len(s)] = s
            mask[j, len(c) - 1: len(s) - 1] = True
        x = mx.array(ids)
        rows = np.nonzero(mask.reshape(-1))[0]
        tgt = mx.array(ids[:, 1:].reshape(-1)[rows])
        rows_m = mx.array(rows.astype(np.int32))
        ntok += len(rows)
        nbytes += sum(b for _, _, b in chunk)
        hs = {}
        for n in names:
            if n not in Qs:
                Qs[n] = prepare(W, VARIANTS[n], cfg)
            h = hidden(Qs[n], x[:, :-1], VARIANTS[n], cfg, tabs)
            hs[n] = h.reshape(-1, h.shape[-1])[rows_m]
            mx.eval(hs[n])
        for r in range(0, len(rows), ROWS):
            sl = slice(r, r + ROWS)
            lf = head(Qs["float"], hs["float"][sl], "f")
            lf = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
            pf = mx.exp(lf)
            af = mx.argmax(lf, axis=-1)
            for n in names:
                lv = lf if n == "float" else head(Qs[n], hs[n][sl], VARIANTS[n].emb)
                if n != "float":
                    lv = lv - mx.logsumexp(lv, axis=-1, keepdims=True)
                nll = -mx.sum(mx.take_along_axis(lv, tgt[sl][:, None], axis=-1))
                kl = mx.sum(pf * (lf - lv))
                ag = mx.sum(mx.argmax(lv, axis=-1) == af)
                mx.eval(nll, kl, ag)
                res[n]["nll"] += nll.item()
                res[n]["kl"] += kl.item()
                res[n]["agree"] += ag.item()
        print(f"  windows {i + len(chunk)}/{len(ev)}  {time.time() - t0:.0f}s  " + "  ".join(
            f"{n} {res[n]['nll'] / math.log(2) / nbytes:.4f}" for n in names), flush=True)
    out = {}
    for n in names:
        r = res[n]
        out[n] = {"bpb": r["nll"] / math.log(2) / nbytes, "nll_tok": r["nll"] / ntok, "kl_tok": r["kl"] / ntok,
                  "top1_agree": r["agree"] / ntok, "tokens": ntok, "bytes": nbytes}
    return out, Qs


def eval_tasks(Qs, cfg, names, tasks):
    """smol.eval_mc's multiple choice (modelbench's scoring) through our forward and Qwen3's tokenizer."""
    tok = tokenizer()
    tabs = yarn_tables(2048, cfg)

    out = {}
    orig = smol.score_batch   # smol.eval_mc scores through smol.score_batch: routed to our forward below
    try:
        for n in names:
            v = VARIANTS[n]

            def score(Q, qc, cfg_, seqs, n_ctx, v=v):
                L = max(len(s) for s in seqs)
                ids = np.zeros((len(seqs), L), dtype=np.int32)
                mask = np.zeros((len(seqs), L - 1), dtype=np.float32)
                for i, s in enumerate(seqs):
                    ids[i, : len(s)] = s
                    mask[i, n_ctx[i] - 1: len(s) - 1] = 1.0
                x = mx.array(ids)
                h = hidden(Q, x[:, :-1], v, cfg, tabs)
                B, T, D = h.shape
                hh, tt = h.reshape(B * T, D), x[:, 1:].reshape(-1)
                lp = []
                for r in range(0, B * T, ROWS):
                    lg = head(Q, hh[r: r + ROWS], v.emb)
                    lp.append(mx.take_along_axis(lg, tt[r: r + ROWS][:, None], axis=-1)[:, 0]
                              - mx.logsumexp(lg, axis=-1))
                lp = mx.concatenate(lp).reshape(B, T)
                s = mx.sum(lp * mx.array(mask), axis=-1)
                mx.eval(s)
                return np.array(s, dtype=np.float64)
            smol.score_batch = score
            out[n] = {}
            for t, limit in tasks.items():
                t0 = time.time()
                out[n][t] = smol.eval_mc(Qs[n], None, cfg, DATA / "tasks" / f"{t}.jsonl", limit, batch=8, tok=tok)
                print(f"  {n} {t}: acc {out[n][t]['acc']:.3f} acc_norm {out[n][t]['acc_norm']:.3f} "
                      f"({out[n][t]['items']} items, {time.time() - t0:.0f}s)", flush=True)
    finally:
        smol.score_batch = orig
    return out


# ---- the check against transformers ----

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    if n < 2:\n        return n\n",
           "Once upon a time, there was a little girl named Lily. She loved to play outside in the"]


def check():
    """The float forward against transformers' Qwen3ForCausalLM (CPU, float32) on three prompts."""
    import torch
    from transformers import AutoModelForCausalLM
    tok = tokenizer()
    cfg = load_config()
    refs = []
    hf = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32).eval()
    for p in PROMPTS:
        ids = tok.encode(p, add_special_tokens=False).ids
        with torch.no_grad():
            refs.append((ids, hf(torch.tensor([ids])).logits[0].numpy()))
    del hf
    W = load_weights()
    Q = prepare(W, VARIANTS["float"], cfg)
    tabs = yarn_tables(256, cfg)
    worst = 0.0
    for ids, ref in refs:
        got = np.array(logits(Q, mx.array([ids]), VARIANTS["float"], cfg, tabs)[0])
        d = np.abs(ref - got).max()
        worst = max(worst, d)
        print(f"{len(ids):3d} tokens  max|dlogit| {d:.2e} (logit range {ref.min():.1f}..{ref.max():.1f})  "
              f"argmax agree {np.mean(ref.argmax(-1) == got.argmax(-1)):.3f}  "
              f"next {tok.decode([int(ref[-1].argmax())])!r} / {tok.decode([int(got[-1].argmax())])!r}")
    print("worst", worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "check", "eval"])
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tasks", default="", help="comma-separated variants to run multiple choice on")
    ap.add_argument("--hellaswag", type=int, default=2000)
    ap.add_argument("--mem", type=float, default=9.0)
    a = ap.parse_args()
    smol.setup_memory(a.mem, 1.0)
    if a.cmd == "inspect":
        inspect()
        return
    if a.cmd == "check":
        check()
        return
    cfg = load_config()
    names = a.variants.split(",")
    if "float" not in names:
        names = ["float"] + names
    ev = build_eval(a.windows)
    print(f"{len(ev)} windows, {sum(len(t) for _, t, _ in ev)} scored Qwen3 tokens, "
          f"{sum(b for _, _, b in ev)} bytes", flush=True)
    W = load_weights()
    res, Qs = eval_lm(W, cfg, ev, names, a.batch)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"model": MODEL_DIR.name, "windows": a.windows, "lm": res}
    if a.tasks:
        tasks = dict(smol.TASKS)
        tasks["hellaswag"] = a.hellaswag
        rec["tasks"] = eval_tasks(Qs, cfg, a.tasks.split(","), tasks)
    path = OUT / f"eval_w{a.windows}_{int(time.time())}.json"
    path.write_text(json.dumps(rec, indent=1))
    print(f"\n{'variant':16s} {'bpb':>7s} {'KL/tok':>8s} {'top1':>6s}")
    for n in names:
        r = res[n]
        print(f"{n:16s} {r['bpb']:7.4f} {r['kl_tok']:8.4f} {r['top1_agree']:6.3f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
