"""Learnable knobs of the integer softmax in the integer hybrid itself (scaled down), trained by its own trainer.

The model and trainer are tern/intref_hybrid.py's Trainer (the spec of examples/hybrid_int_train.tern): ternary
per-head keys and values, the integer attention forward and backward (probs / attn_bwd), the triadic FFN, integer
masters with row scales, the "srm" rule. The knobs ride on each layer's attention cfg (Trainer.lcfg); probs and
attn_bwd are wrapped to apply them, the spec itself is unchanged. On the integer scores S = rshr(q.k^ isq, 23):

  base      nothing (the hybrid as it is)
  temp      S' = rshr(S g_h, 16): a per-layer, per-head Q16 gain, init 1, trained by the gains' rule (PR.update,
            f = 16, as the RMSNorm gains); its gradient sum_ij rshr(dS_ij rshr(S_ij L_i, 16), 16) >> GS_SHIFT, dS the
            integer backward's gradient of S' (attn_bwd's rshr(p (dP - rd), 15))
  ssmax     S' = rshr(S rshr(g_h L_i, 16), 16), L_i = round(2^16 log(i + 1) / log T_train) (query i sees i + 1 keys):
            SSMax (s log n) with s = g_h learned
  logn      SSMax's L_i with nothing learned (g = 1)
  cut=θ     keys more than θ nats below the row's max get e = 0 before the sum (renormalized), in training and eval
  +len      at evaluation only: scores times max(1, log(i + 1) / log T_train) (1 inside the training window: the same
            model there), any trained variant

Task: multi-query associative recall as next-token prediction: P (key, value) pairs then Qn queries (key, value);
only the queried values are targets (the rest IGNORE). Trained at T = 64, evaluated at T = 64, 128, 256 (RoPE past
its training window, as the decoders would run it). Accuracy: argmax of the logits at the queried positions.

Corpus mode (--corpus DIR): next-token loss on TinyStories (its validation file, 22 MB: 90% trains a 512-token BPE
and the model, the last 10% is held out), windows of T = 64 sampled at random; evaluated as the mean held-out loss
(nats per token) over windows of 64, 128, 256, and over the positions past 64 alone.

usage: python scripts/research_isoftmax_knobs/hybrid.py --variants base,temp --seeds 3 --steps 3000 [--out f.jsonl]
       python scripts/research_isoftmax_knobs/hybrid.py prep TinyStoriesV2-GPT4-valid.txt DIR   (the corpus files)
       python scripts/research_isoftmax_knobs/hybrid.py --corpus DIR --variants ...
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_params as PR  # noqa: E402
from tern import intref_trainstep as TS  # noqa: E402

I64 = np.int64
KEYS, VALS = 64, 32
VOCAB = 2 + KEYS + VALS          # 0: pad, 1: query marker (unused), then keys, then values
GS_SHIFT = 0
_probs, _attn_bwd = IH.probs, IH.attn_bwd


# ------------------------------------------------------------------ the knobs on the integer scores

def factor(cfg, kn):
    """The fixed per-query-position factor f_i (T,) Q16: log(i + 1) / log T_train for ssmax / logn, max(1, that) at
    evaluation with +len, else 1."""
    i = np.arange(cfg.T)
    L = np.round(65536 * np.log(i + 1) / math.log(kn["T0"])).astype(I64)
    if kn["v"] in ("ssmax", "logn"):
        return L
    if kn.get("len"):
        return np.maximum(L, 65536)
    return np.full(cfg.T, 65536, I64)


def mult(cfg, kn):
    """(m (1, H, T, 1) Q16 multiplier of each head's scores or None, f (T,)): m = rshr(g_h f_i, 16)."""
    f = factor(cfg, kn)
    g = kn["g"]
    m = IH.rshr(g[:, None] * f[None, :], 16) if g is not None else np.broadcast_to(f[None, :], (cfg.H, cfg.T))
    return (None if (m == 65536).all() else m[None, :, :, None]), f


def kprobs(q, k, cfg):
    kn = getattr(cfg, "kn", None)
    if kn is None:
        return _probs(q, k, cfg)
    qh, kh = IH.heads(q, cfg), IH.heads(k, cfg)
    S = IH.rshr(IH.mm(qh, kh.transpose(0, 1, 3, 2)) * IH.isq(cfg.DH), 23)
    m, f = mult(cfg, kn)
    S2 = S if m is None else IH.rshr(S * m, 16)
    mask = IH.attn_mask(cfg)
    S2 = np.where(mask, S2, np.iinfo(I64).min // 4)
    mx = S2.max(axis=-1, keepdims=True)
    keep = mask
    if kn.get("cut"):
        keep = mask & (S2 - mx >= -round(kn["cut"] * 65536))
    e = np.where(keep, IH.R.iexp(np.where(keep, S2 - mx, 0)), 0)
    kn["_S"], kn["_m"], kn["_f"] = S, m, f
    return IH.qprobs(e, e.sum(axis=-1, keepdims=True), 15)


def kattn_bwd(q, k, v, dO, cfg):
    kn = getattr(cfg, "kn", None)
    if kn is None:
        return _attn_bwd(q, k, v, dO, cfg)
    p = kprobs(q, k, cfg)
    S, m = kn["_S"], kn["_m"]
    qh, kh, vh, dh = IH.heads(q, cfg), IH.heads(k, cfg), IH.heads(v, cfg), IH.heads(dO, cfg)
    mask = IH.attn_mask(cfg)
    dV = IH.satc(IH.rshr(IH.mm(p.transpose(0, 1, 3, 2), dh), 15))
    dP = IH.satc(np.where(mask, IH.rshr(IH.mm(dh, vh.transpose(0, 1, 3, 2)), 12), 0))
    rd = IH.rshr((p * dP).sum(axis=-1, keepdims=True), 15)
    dS = IH.rshr(p * (dP - rd), 15)                                    # gradient of S' (the integer backward's)
    if kn["g"] is not None and kn.get("train"):
        SL = IH.rshr(S * kn["_f"][None, None, :, None], 16)          # dS'/dg_h (Q16 g units)
        dg = IH.rshr(dS * SL, 16).sum(axis=(0, 2, 3))                  # (H,)
        kn["dg"] = IH.satc(IH.rshr(dg, GS_SHIFT))
    if m is not None:
        dS = IH.rshr(dS * m, 16)                                        # through S' = rshr(S m, 16)
    dS = IH.rshr(dS * IH.isq(cfg.DH), 15)
    dQ = IH.satc(IH.rshr(IH.mm(dS, kh), 12))
    dK = IH.satc(IH.colsum_dk(dS, qh))
    return IH.unheads(dQ, cfg), IH.unheads(dK, cfg), IH.unheads(dV, cfg)


IH.probs, IH.attn_bwd = kprobs, kattn_bwd


class KTrainer(IH.Trainer):
    def __init__(self, cfg, par, v="base", T0=64, cut=0.0, length=False, gains=None, **kw):
        super().__init__(cfg, par, **kw)
        self.v, self.T0, self.cut, self.length = v, T0, cut, length
        self.learn = v in ("temp", "ssmax")
        self.kns = {}
        self.gs = {}
        for l in range(cfg.NL):
            if self.learn:
                P = np.full((1, cfg.H), 65536, I64) if gains is None else gains[l].reshape(1, -1).copy()
                self.gs[l] = PR.ParamState(P, self.rseed(f"{l}.ga") + 7919, self.rule, f=16)

    def g_of(self, l):
        if self.learn:
            return self.gs[l].P.reshape(-1).astype(I64)
        return np.full(self.cfg.H, 65536, I64) if self.v == "logn" else None

    def lcfg(self, l):
        c = copy.copy(super().lcfg(l))
        kn = dict(v=self.v, T0=self.T0, cut=self.cut, len=self.length, g=self.g_of(l), train=self.learn)
        c.kn = kn
        self.kns[l] = kn
        return c

    def update(self, G, t, erows=None, clip=None):
        info = super().update(G, t, erows, clip)
        if self.learn:
            for l, st in self.gs.items():
                dg = self.kns[l].get("dg")
                if dg is not None:
                    PR.update(st, dg.reshape(1, -1), info["lr"], 0, lag=False, gmul=info["gmul"])
        return info


# ------------------------------------------------------------------ task

def mqar(rng, B, T, Qn=None):
    """B windows of T + 1 tokens and their targets (IGNORE but at the queried values)."""
    Qn = Qn or T // 4
    P = (T + 1 - 2 * Qn) // 2
    tok = np.zeros((B, T + 1), I64)
    tgt = np.full((B, T), -1, I64)
    for b in range(B):
        ks = rng.choice(KEYS, P, replace=False)
        vs = rng.integers(0, VALS, P)
        qi = rng.integers(0, P, Qn)
        seq = np.empty(2 * P + 2 * Qn, I64)
        seq[0:2 * P:2], seq[1:2 * P:2] = 2 + ks, 2 + KEYS + vs
        seq[2 * P::2], seq[2 * P + 1::2] = 2 + ks[qi], 2 + KEYS + vs[qi]
        tok[b, :len(seq)] = seq
        for j in range(Qn):
            pos = 2 * P + 2 * j                     # the query key; its next token is the value
            tgt[b, pos] = seq[pos + 1]
    return tok[:, :T], tgt


def evaluate(tr, T, B, n_batches, seed):
    rng = np.random.default_rng(seed)
    cfg = IH.Cfg(tr.cfg.V, tr.cfg.D, tr.cfg.NL, tr.cfg.H, tr.cfg.F, tr.cfg.KVQ, B, T)
    gains = {l: st.P.reshape(-1) for l, st in tr.gs.items()} if tr.learn else None
    out = {}
    for length in (False, True):
        ev = KTrainer(cfg, tr.params(), v=tr.v, T0=tr.T0, cut=tr.cut, length=length, gains=gains)
        hit = n = loss = 0
        r = np.random.default_rng(seed)
        for _ in range(n_batches):
            tok, tgt = mqar(r, B, T)
            f = ev.forward(tok.reshape(-1), tgt.reshape(-1))
            m = tgt.reshape(-1) >= 0
            hit += int((f["logits"].argmax(-1)[m] == tgt.reshape(-1)[m]).sum())
            n += int(m.sum())
            loss += int(f["loss"].sum())
        out["len" if length else "plain"] = dict(acc=hit / n, loss=loss / n / 65536)
    return out


def prep(txt, out, vocab=512):
    """DIR/tokenizer.json, DIR/train.npy, DIR/val.npy (uint16) from the TinyStories text: documents split on
    <|endoftext|>, the last 10% held out."""
    from phase0.data import bpe_tokenizer
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    docs = [d.strip() for d in Path(txt).read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
    cut = int(len(docs) * 0.9)
    tok = bpe_tokenizer(iter(docs[:cut]), vocab, out / "tokenizer.json")
    for name, part in (("train", docs[:cut]), ("val", docs[cut:])):
        ids = []
        for enc in tok.encode_batch(part):
            ids += [0] + enc.ids
        np.save(out / f"{name}.npy", np.asarray(ids, np.uint16))
        print(name, len(part), "docs", len(ids), "tokens")


def lm_batch(rng, toks, B, T):
    st = rng.integers(0, len(toks) - T - 1, B)
    w = np.stack([toks[s:s + T + 1] for s in st]).astype(I64)
    return w[:, :T], w[:, 1:]


def evaluate_lm(tr, toks, T, B, n_batches, seed, T0):
    cfg = IH.Cfg(tr.cfg.V, tr.cfg.D, tr.cfg.NL, tr.cfg.H, tr.cfg.F, tr.cfg.KVQ, B, T)
    gains = {l: st.P.reshape(-1) for l, st in tr.gs.items()} if tr.learn else None
    out = {}
    for length in (False, True):
        if length and T <= T0:
            out["len"] = out["plain"]
            continue
        ev = KTrainer(cfg, tr.params(), v=tr.v, T0=tr.T0, cut=tr.cut, length=length, gains=gains)
        r = np.random.default_rng(seed)
        tot = far = nf = n = 0
        for _ in range(n_batches):
            tok, tgt = lm_batch(r, toks, B, T)
            lv = ev.forward(tok.reshape(-1), tgt.reshape(-1))["loss"].reshape(B, T)
            tot += int(lv.sum())
            n += lv.size
            if T > T0:
                far += int(lv[:, T0:].sum())
                nf += lv[:, T0:].size
        out["len" if length else "plain"] = dict(loss=tot / n / 65536, far=(far / nf / 65536) if nf else None)
    return out


def float_params(cfg, rng):
    """Random float parameters in the float trainer's flat layout (as tests/test_grow.py)."""
    V, D, NL, H, F = cfg[:5]
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    return np.concatenate(parts).astype(np.float32)


def run(v, seed, a):
    if a.corpus:
        return run_lm(v, seed, a)
    cut = float(v.split("=")[1]) if v.startswith("cut=") else 0.0
    kind = "base" if cut else v
    shape = [VOCAB, a.dim, a.layers, a.heads, a.ffn, 1, a.batch, a.T]
    cfg = IH.Cfg(*shape)
    rng = np.random.default_rng(seed)
    tr = KTrainer(cfg, IH.from_float(cfg, float_params(shape, rng)), v=kind, T0=a.T, cut=cut, seed=seed,
                  steps=a.steps, warmup=a.steps // 20, lr=a.lr)
    data = np.random.default_rng(1000 + seed)
    t0 = time.time()
    curve = []
    for s in range(1, a.steps + 1):
        tok, tgt = mqar(data, a.batch, a.T)
        info = tr.step(tok.reshape(-1), tgt.reshape(-1))
        if s % max(1, a.steps // 10) == 0:
            curve.append(round(info["loss"] / max(info["n"], 1) / 65536, 4))
    res = {T: evaluate(tr, T, 4, a.eval_batches, 50_000 + seed) for T in a.lengths}
    row = dict(variant=v, seed=seed, curve=curve, eval=res, secs=round(time.time() - t0, 1))
    if tr.learn:
        row["g"] = [[round(int(x) / 65536, 3) for x in tr.gs[l].P.reshape(-1)] for l in range(cfg.NL)]
    return row


def run_lm(v, seed, a):
    cut = float(v.split("=")[1]) if v.startswith("cut=") else 0.0
    kind = "base" if cut else v
    train_t = np.load(Path(a.corpus) / "train.npy")
    val_t = np.load(Path(a.corpus) / "val.npy")
    V = int(max(train_t.max(), val_t.max())) + 1
    shape = [V, a.dim, a.layers, a.heads, a.ffn, 1, a.batch, a.T]
    cfg = IH.Cfg(*shape)
    rng = np.random.default_rng(seed)
    tr = KTrainer(cfg, IH.from_float(cfg, float_params(shape, rng)), v=kind, T0=a.T, cut=cut, seed=seed,
                  steps=a.steps, warmup=a.steps // 20, lr=a.lr)
    data = np.random.default_rng(1000 + seed)
    t0 = time.time()
    curve = []
    for s in range(1, a.steps + 1):
        tok, tgt = lm_batch(data, train_t, a.batch, a.T)
        info = tr.step(tok.reshape(-1), tgt.reshape(-1))
        if s % max(1, a.steps // 10) == 0:
            curve.append(round(info["loss"] / max(info["n"], 1) / 65536, 4))
    res = {T: evaluate_lm(tr, val_t, T, max(1, 512 // T), a.eval_batches, 50_000, a.T) for T in a.lengths}
    row = dict(variant=v, seed=seed, task="lm", curve=curve, eval=res, secs=round(time.time() - t0, 1))
    if tr.learn:
        row["g"] = [[round(int(x) / 65536, 3) for x in tr.gs[l].P.reshape(-1)] for l in range(cfg.NL)]
    return row


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "prep":
        return prep(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="base,temp,ssmax,logn,cut=3,cut=6")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=int, default=IH.LR, help="peak lr, Q32 (the trainer's default: 2e-3)")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--lengths", default="64,128,256")
    ap.add_argument("--eval-batches", type=int, default=25)
    ap.add_argument("--corpus", default="", help="a prep'd TinyStories dir: next-token loss instead of recall")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.lengths = [int(x) for x in a.lengths.split(",")]
    for v in a.variants.split(","):
        for seed in range(a.seed0, a.seed0 + a.seeds):
            row = run(v, seed, a)
            print(json.dumps(row), flush=True)
            if a.out:
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
