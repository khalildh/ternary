"""Multi-token prediction (MTP) heads on the integer hybrid, plain and Soft-MTP: the exact reference (the spec of
examples/hybrid_int_mtp.tern; docs/soft_mtp.md).

Heads (DeepSeek-V3's sequential MTP modules, on this model's primitives): K one-layer hybrid blocks; block k
(1..K) reads, at row t of a window, x_k = satc(embed(tok[t + k]) + y_{k-1}) where y_0 is the trunk's final residual
stream (before its final norm) and y_k block k's output, then its own final norm and the trunk's tied head E: logits
l_k predict tok[t + k + 1] (= tgt[t + k]). Rows with t + k >= T (past the window) and rows whose target is masked have
the target IGNORE. Each block is a Trainer of cfg NL = 1 (head_cfg) whose E is the trunk's (one tensor, stepped once by
the trunk with the summed gradient). The block's PRNG streams: its Trainer's own seed, seed + (MTP_STREAM + 4096 k)
2^32 (no collision with the trunk's streams: the error quantizers' 1, the rule's 1000 + k).

Loss: L_NTP + lam / K sum_k CE_k (sum over rows, as the trunk). The heads' dlogits are scaled by w = lam // K (Q16):
rshr(dl w, 16).
    mode "hard" (plain MTP): dl_k = p_k - onehot (intref_train.loss) for both of E's gradient and the block's.
    mode "soft" (Soft-MTP, Teoh 2026 "Multi-Token Prediction Done Right"): E's gradient from p_k - onehot as
        "hard", but h_k's gradient (into the block and through it the trunk) from p_k - q_k, q_k the trunk's own
        next-token distribution at row t + k (the same Q24 probabilities: kl_loss(l_k, l_0 shifted by k)'s dlogits).
        That is the KL self-distillation part of the hard gradient without the residual W^T (q_k - onehot); the
        paper reaches it with a straight-through trick because autograd's fused cross-entropy hides the dlogits,
        here the backward takes the two dlogits directly (Trainer.backward f["dlx"]).
Clipping: one norm over the trunk's and the blocks' gradients (E once), the trunk's N.

Evaluation (mtp_eval): the trunk's loss; per head its cross-entropy, KL(q_k || p_k) (kl_loss, Q16), TV (sum |p_k - q_k|
/ 2, Q24) and the top-1 agreement argmax p_k == argmax q_k; greedy_accept: exact greedy self-speculative decoding
(the trunk verifies, the heads draft K tokens) simulated on the trunk's own greedy continuation, where the verifier's
tokens are known, so one MTP forward over it gives every draft."""

import numpy as np

from . import intref_hybrid as IH
from .intref_hybrid import I64, IGNORE, Cfg, Trainer, clip_of, kl_loss, masked_loss, rshr, satc

MTP_STREAM = 1 << 24


def head_cfg(cfg):
    """The cfg of one MTP block: cfg with NL = 1 (a plain dense model: no images, groups, experts, gates)."""
    assert not cfg.DI and not getattr(cfg, "NG", 0) and not getattr(cfg, "NE", 0) and not getattr(cfg, "GATE", 0), \
        "mtp: a dense model without images, two-level head or gates"
    return Cfg(cfg.V, cfg.D, 1, cfg.H, cfg.F, cfg.KVQ, cfg.B, cfg.T, cfg.CQ, 0, cfg.D0)


def head_seed(seed, k):
    return seed + ((MTP_STREAM + 4096 * k) << 32)


def head_names(k):
    """Block k's tensors in a checkpoint: mtp{k}.0.qkv ... mtp{k}.gf (E is the trunk's)."""
    return [f"mtp{k}.{n}" for n in ("0.qkv", "0.o", "0.xy", "0.C", "0.ga", "0.gm", "gf")]


def init_heads(par, cfg, K):
    """K blocks, each a copy of the trunk's last layer and final norm (par: the trunk's integer parameters)."""
    L = cfg.NL - 1
    out = []
    for _ in range(K):
        h = {"E": par["E"], "E.e": par["E.e"], "gf": par["gf"].copy()}
        for s in ("qkv", "o", "xy", "C"):
            h[f"0.{s}"], h[f"0.{s}.e"] = par[f"{L}.{s}"].copy(), par[f"{L}.{s}.e"].copy()
        for g in ("ga", "gm"):
            h[f"0.{g}"] = par[f"{L}.{g}"].copy()
        out.append(h)
    return out


def shifted(tok, tgt, cfg, k):
    """Block k's inputs and targets: tok[t + k], tgt[t + k] per window (past the window: token 0, IGNORE)."""
    B, T = cfg.B, cfg.T
    a = np.asarray(tok, I64).reshape(B, T)
    b = np.asarray(tgt, I64).reshape(B, T)
    tk = np.zeros((B, T), I64)
    tg = np.full((B, T), IGNORE, I64)
    if k < T:
        tk[:, :T - k], tg[:, :T - k] = a[:, k:], b[:, k:]
    return tk.reshape(-1), tg.reshape(-1)


def shift_rows(v, cfg, k):
    """Rows t + k of each window of v (N, ...) at row t (past the window: zeros)."""
    B, T = cfg.B, cfg.T
    a = np.asarray(v, I64).reshape((B, T) + v.shape[1:])
    out = np.zeros_like(a)
    if k < T:
        out[:, :T - k] = a[:, k:]
    return out.reshape(v.shape)


class MTPTrainer:
    """The trunk (a Trainer) and K MTP blocks; step(tok, tgt) as Trainer.step for an AR step."""

    def __init__(self, cfg, par, heads, mode="soft", lam=1 << 16, seed=0, steps=1, warmup=1, lr=IH.LR, clip=1):
        assert mode in ("hard", "soft"), "mode: hard (plain MTP) or soft (Soft-MTP)"
        self.cfg, self.mode, self.lam, self.K, self.clip = cfg, mode, lam, len(heads), clip
        self.tr = Trainer(cfg, par, seed=seed, steps=steps, warmup=warmup, lr=lr, clip=clip)
        hc = head_cfg(cfg)
        self.heads = []
        for k, hp in enumerate(heads, 1):
            h = Trainer(hc, hp, seed=head_seed(seed, k), steps=steps, warmup=warmup, lr=lr, clip=clip)
            h.st["E"] = self.tr.st["E"]
            h.shared = ("E",)
            self.heads.append(h)
        self.w = lam // max(1, self.K)
        self.last = {}

    def params(self):
        out = self.tr.params()
        for k, h in enumerate(self.heads, 1):
            for n, v in h.params().items():
                if not n.startswith("E"):
                    out[f"mtp{k}.{n}"] = v
        return out

    def forward(self, tok, tgt):
        """The trunk's forward and every block's (with its dlogits as the step uses them); [f0, f1, ..., fK]."""
        cfg = self.cfg
        f0 = self.tr.forward(tok, tgt)
        fs = [f0]
        y = f0["x"]
        for k, h in enumerate(self.heads, 1):
            tk, tg = shifted(tok, tgt, cfg, k)
            f = h.forward(tk, tg, x_in=y)
            f["tok"], f["tgt"] = tk, tg
            f["dlogits"] = rshr(f["dlogits"] * self.w, 16)
            if self.mode == "soft":
                _, dq = kl_loss(f["logits"], shift_rows(f0["logits"], cfg, k), tg)
                f["dlx"] = rshr(dq * self.w, 16)
            y = f["x"]
            fs.append(f)
        return fs

    def step(self, tok, tgt):
        tr = self.tr
        tr.t += 1
        t = tr.t
        IH.B.sat_count()
        IH.SAT["fwd"] = 0
        IH.SAT_G["n"] = 0
        fs = self.forward(tok, tgt)
        Gs = [None] * (self.K + 1)
        dxin = None
        for k in range(self.K, 0, -1):
            h = self.heads[k - 1]
            h.t = t
            fs[k]["dxin"] = dxin
            Gs[k] = h.backward(fs[k], fs[k]["tok"], t)
            dxin = fs[k]["dx0"]
        fs[0]["dxin"] = dxin
        G = tr.backward(fs[0], tok, t)
        if self.K:
            G["E"] = satc(G["E"] + sum(Gk["E"] for Gk in Gs[1:]))
        Gs[0] = G
        clip = clip_of(tr.clip_s2(G) + sum(h.clip_s2(Gk) for h, Gk in zip(self.heads, Gs[1:])), self.cfg.N) \
            if self.clip else (1 << 16, 0)
        info = tr.update(G, t, clip=clip)
        for h, Gk in zip(self.heads, Gs[1:]):
            h.update(Gk, t, clip=clip)
        info.update(loss=int(fs[0]["loss"].sum()), n=int((np.asarray(tgt) >= 0).sum()),
                    mtp=[int(f["loss"].sum()) for f in fs[1:]], mtp_n=[int((f["tgt"] >= 0).sum()) for f in fs[1:]],
                    sat=IH.B.sat_count(), sat_fwd=IH.SAT["fwd"], sat_g=IH.SAT_G["n"])
        self.last = dict(fs=fs, Gs=Gs)
        return info

    def state(self):
        out = self.tr.state()
        for k, h in enumerate(self.heads, 1):
            for n, v in h.state().items():
                if not n.startswith("E"):
                    out[f"mtp{k}.{n}"] = v
        return out


def argmax_rows(l):
    """argmax of each row, the first on ties."""
    return np.asarray(l).argmax(axis=-1)


def mtp_eval(mt, valid, eval_tokens):
    """Over Trainer.evaluate's windows: sums [ntp loss, n] and per head [CE, KL(q || p), TV, top-1 agree, n] (CE and
    KL Q16, TV Q24, n the rows with a target)."""
    cfg = mt.cfg
    nb = max(1, eval_tokens // cfg.N)
    ntp = [0, 0]
    hs = [[0, 0, 0, 0, 0] for _ in mt.heads]
    for b in range(nb):
        st = [b * cfg.N + i * cfg.T for i in range(cfg.B)]
        w = np.stack([np.asarray(valid[s:s + cfg.T + 1], I64) for s in st])
        tok, tgt = w[:, :-1].reshape(-1), w[:, 1:].reshape(-1)
        fs = mt.forward(tok, tgt)
        ntp[0] += int(fs[0]["loss"].sum())
        ntp[1] += int(tgt.size)
        a0 = argmax_rows(fs[0]["logits"])
        for k, f in enumerate(fs[1:], 1):
            keep = f["tgt"] >= 0
            ql = shift_rows(fs[0]["logits"], cfg, k)
            kv, dq = kl_loss(f["logits"], ql, f["tgt"])
            s = hs[k - 1]
            s[0] += int(masked_loss(f["logits"], f["tgt"])[0].sum())
            s[1] += int(kv.sum())
            s[2] += int((np.abs(dq).sum(axis=-1) // 2).sum())
            s[3] += int((keep & (argmax_rows(f["logits"]) == shift_rows(a0, cfg, k))).sum())
            s[4] += int(keep.sum())
    return ntp, hs


def greedy_accept(mt, prompts, n_new):
    """Greedy self-speculative decoding of n_new tokens after each of the B prompts (B, P), P + n_new <= T: the trunk's
    greedy continuation g (one forward per token, the window's later rows ignored by the causal mask), then rounds from
    the last prompt row r: the verifier's token g[r + 1], drafts d_k = argmax of block k at row r (its inputs the
    tokens g[r + 1 .. r + k], which are the drafts as long as every earlier one was accepted), accepted while d_k ==
    g[r + k + 1]; the round moves r by 1 + accepted. Returns (rounds, accepted drafts, tokens emitted)."""
    cfg = mt.cfg
    B, T = cfg.B, cfg.T
    prompts = np.asarray(prompts, I64)
    P = prompts.shape[1]
    assert prompts.shape[0] == B and P + n_new <= T
    g = np.zeros((B, T), I64)
    g[:, :P] = prompts
    zero = np.zeros(B * T, I64)
    for r in range(P - 1, P - 1 + n_new):
        f = mt.tr.forward(g.reshape(-1), zero)
        g[:, r + 1] = argmax_rows(f["logits"].reshape(B, T, -1)[:, r])
    fs = mt.forward(g.reshape(-1), np.concatenate([g[:, 1:], np.zeros((B, 1), I64)], axis=1).reshape(-1))
    drafts = [argmax_rows(f["logits"]).reshape(B, T) for f in fs[1:]]
    rounds = acc = 0
    last = P + n_new - 1                               # the last token emitted
    for b in range(B):
        r = P - 1
        while r + 1 <= last:
            a = 0
            while a < len(drafts) and r + a + 2 <= last and drafts[a][b, r] == g[b, r + a + 2]:
                a += 1
            rounds += 1
            acc += a
            r += 1 + a
    return rounds, acc, B * n_new
