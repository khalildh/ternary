"""A natural language autoencoder (NLA) in tern (examples/nla.tern, docs/nla_tern.md): the Python end. tern trains and
runs both halves (the activation verbalizer AV and the activation reconstructor AR) on the reader's own float32
kernels; Python prepares the input directory, exports the trained weights and loads them for the chat harness.

    uv run python -m phase0.nla_prep prep DIR --run RUN --layer 3 --corpus tinystories     # or --text FILE
    TERN_DEVICE=auto build/nla sft DIR DIR/out ...;  build/nla rl DIR DIR/out ...;  build/nla eval DIR DIR/out
    uv run python -m phase0.nla_prep export DIR DIR/out [--stage rl]       # -> <model dir>/nla/tern/

The target model and the reader are the same model: a hybrid (attention with ternary K / V + triadic FFNs) that
examples/attn_model.tern / hybrid_model.tern run, either a tern run (examples/hybrid_train.tern: RUN/cfg.npy and the
flat RUN/params.npy) or a triadic/train_memory.py run (RUN/model.safetensors + args.json; flattening it needs MLX).

The target a is the residual after layer L at position t (hybrid_model.tern's X[L + 1] row t), real units. It is
computed here by `forward` below: a float64 numpy transcription of hybrid_model.tern's forward on the flat parameters
(the chat inspector's numpy references cover only the integer models; for an attention run it has no trace). It
matches the tern forward to float32 rounding (tests/test_nla_tern.py), so the targets are the activations of the
model tern runs.

prep writes DIR/:
  cfg.npy, params.npy        the reader (grpo.tern's layout: [V, D, NL, H, F, KVQ, B, T] and the flat float32 vector);
                             T = the longest AV sequence (prompt + max_new + 1), B = rows per chunk
  nla_cfg.npy                [layer, k, ph, Dt, max_new, eos, n_train, n_held]: k soft tokens at prompt positions
                             ph .. ph + k, Dt the target's width, eos the stop token
  prompt.npy                 the AV's prompt (the placeholder rows' ids are ignored: the soft tokens replace them)
  z.npy, a.npy               targets normalized ((a - mean) / std, float32) and real (float64), (N, Dt)
  mean.npy, std.npy          the layer's stats (float64; std floored at 1e-3 of its mean)
  split.npy                  0 train, 1 held out (by window; explanations.jsonl records by a hash of their context)
  ex_tok(+_off).npy          the warm-start explanation's tokens per target (record of explanations.jsonl, "claude"
                             first then the highest fve, else the logit-lens template), at most max_new
  tm_tok(+_off).npy          the template's tokens (an eval baseline)
  vocab(+_off).npy           every token's bytes (to print explanations in tern)
  texts.json, meta.json      the warm-start / template texts, and where everything came from
  out/                       an empty output directory (tern has no mkdir without libc)
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "nla.tern"
NLA_DIR = "nla"
TERN_DIR = "tern"
NOTES = "explanations.jsonl"
PROMPT = "Describe this activation:"


# ------------------------------------------------------------------ the reader's layout and forward (float64)

def cfg_dict(c):
    return dict(zip(["V", "D", "NL", "H", "F", "KVQ", "B", "T"], [int(x) for x in c]))


def layout(c):
    """hybrid_model.tern layout: offsets in the flat vector."""
    D, F = c["D"], c["F"]
    an, qkv = 0, D
    wo = qkv + 3 * D * D
    mn = wo + D * D
    xy = mn + D
    cc = xy + 2 * F * D
    ls = cc + F * F * D
    l0 = c["V"] * D
    norm = l0 + c["NL"] * ls
    return dict(layer0=l0, lsize=ls, an=an, qkv=qkv, wo=wo, mn=mn, xy=xy, c=cc, norm=norm, total=norm + D)


def rmsnorm(x, g):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g


def rope_table(T, DH):
    hd = DH // 2
    f = np.exp(-np.arange(hd) * 2.0 / DH * math.log(10000.0))
    a = np.arange(T)[:, None] * f[None]
    return np.cos(a).astype(np.float32).astype(np.float64), np.sin(a).astype(np.float32).astype(np.float64)


def ternary(v, DH):
    """quantize_vec(., 2) per head vector (rope_quant): s = mean |v| + 1e-12, s * [v / s > 0.5] - s * [v / s < -0.5]."""
    sh = v.shape
    v = v.reshape(sh[0], -1, DH)
    s = np.abs(v).mean(-1, keepdims=True) + 1e-12
    r = v / s
    return (np.where(r > 0.5, s, 0.0) - np.where(r < -0.5, s, 0.0)).reshape(sh)


def forward(c, P, tok, rows=None, emb=None):
    """hybrid_model.tern's forward of one window tok (T,) in float64: input rows `rows` replaced by emb (len(rows), D)
    (soft tokens). Returns {"X": [residual into layer l, l = 0 .. NL], "HF": the final normed hidden (T, D),
    "logits": (T, V)}."""
    P = np.asarray(P, np.float64)
    L = layout(c)
    V, D, NL, H, F = c["V"], c["D"], c["NL"], c["H"], c["F"]
    DH, hd = D // H, D // H // 2
    tok = np.asarray(tok, np.int64)
    T = len(tok)
    E = P[:V * D].reshape(V, D)
    x = E[tok].copy()
    if rows is not None and len(rows):
        x[np.asarray(rows)] = np.asarray(emb, np.float64).reshape(len(rows), D)
    cs, sn = rope_table(T, DH)
    mask = np.tril(np.ones((T, T), bool))
    xs = [x]
    for layer in range(NL):
        o = L["layer0"] + layer * L["lsize"]
        g_an = P[o + L["an"]:o + L["an"] + D]
        Wqkv = P[o + L["qkv"]:o + L["qkv"] + 3 * D * D].reshape(3 * D, D)
        Wo = P[o + L["wo"]:o + L["wo"] + D * D].reshape(D, D)
        g_mn = P[o + L["mn"]:o + L["mn"] + D]
        Wxy = P[o + L["xy"]:o + L["xy"] + 2 * F * D].reshape(2 * F, D)
        C = P[o + L["c"]:o + L["c"] + F * F * D].reshape(F * F, D)
        h = rmsnorm(x, g_an)
        qkv = h @ Wqkv.T
        q, k, v = qkv[:, :D].copy(), qkv[:, D:2 * D].copy(), qkv[:, 2 * D:].copy()
        for z in (q, k):
            zz = z.reshape(T, H, DH)
            x1, x2 = zz[..., :hd].copy(), zz[..., hd:].copy()
            zz[..., :hd] = x1 * cs[:, None] - x2 * sn[:, None]
            zz[..., hd:] = x1 * sn[:, None] + x2 * cs[:, None]
        if c["KVQ"]:
            k, v = ternary(k, DH), ternary(v, DH)
        out = np.zeros((T, D))
        for hh in range(H):
            sl = slice(hh * DH, (hh + 1) * DH)
            s = q[:, sl] @ k[:, sl].T / math.sqrt(DH)
            s = np.where(mask, s, -np.inf)
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            out[:, sl] = p @ v[:, sl]
        xm = x + out @ Wo.T
        hm = rmsnorm(xm, g_mn)
        pxy = hm @ Wxy.T
        cx = pxy[:, :F] / np.sqrt((pxy[:, :F] ** 2).sum(-1, keepdims=True) + 1e-6)
        cy = pxy[:, F:] / np.sqrt((pxy[:, F:] ** 2).sum(-1, keepdims=True) + 1e-6)
        xy = (cx[:, :, None] * cy[:, None, :]).reshape(T, F * F)
        x = xm + math.sqrt(D) * (xy @ C)
        xs.append(x)
    HF = rmsnorm(x, P[L["norm"]:L["norm"] + D])
    return {"X": xs, "HF": HF, "logits": HF @ E.T}


def emb_rms(c, P):
    """The RMS of the reader's token embeddings: the soft tokens' scale."""
    E = np.asarray(P[:c["V"] * c["D"]], np.float64)
    return float(np.sqrt((E * E).mean()))


# ------------------------------------------------------------------ the shared NLA math (chat/nla_train.py's)

def fve(a_hat, a, mean):
    """The contract: 1 - sum |a - a_hat|^2 / sum |a - mean|^2 over all rows."""
    a, a_hat, mean = (np.asarray(v, np.float64) for v in (a, a_hat, mean))
    return float(1.0 - ((a - a_hat) ** 2).sum() / max(((a - mean) ** 2).sum(), 1e-30))


def fve_rows(a_hat, a, mean):
    a, a_hat, mean = (np.asarray(v, np.float64) for v in (a, a_hat, mean))
    return 1.0 - ((a - a_hat) ** 2).sum(-1) / np.maximum(((a - mean) ** 2).sum(-1), 1e-30)


def grpo_advantages(rewards, eps=1e-6):
    """chat/nla_train.py: (r - group mean) / (group std + eps), 0 for a group of equal rewards. rewards (B, G)."""
    r = np.asarray(rewards, np.float64)
    m = r.mean(-1, keepdims=True)
    s = r.std(-1, keepdims=True)
    return np.where(s > 1e-12, (r - m) / (s + eps), 0.0)


def rewards(fve_r, lengths, kl, max_new, len_penalty=0.0, beta=0.0, floor=-1.0):
    """chat/nla_train.py: clip(FVE, floor, 1) - len_penalty * length / max_new - beta * KL."""
    f = np.clip(np.asarray(fve_r, np.float64), floor, 1.0)
    return f - len_penalty * np.asarray(lengths, np.float64) / max(1, max_new) - beta * np.asarray(kl, np.float64)


def kl_k1(logp, logp_ref, mask):
    """chat/nla_train.py kl_estimate(kind="k1"): sum over a sequence's tokens of logp - logp_ref."""
    return ((np.asarray(logp, np.float64) - np.asarray(logp_ref, np.float64)) * np.asarray(mask)).sum(-1)


def std_floor(std):
    std = np.asarray(std, np.float64)
    return np.maximum(std, 1e-3 * max(float(std.mean()), 1e-12))


# ------------------------------------------------------------------ files

def save_ragged(d, name, rows):
    off = np.zeros(len(rows) + 1, np.int64)
    off[1:] = np.cumsum([len(r) for r in rows])
    np.save(Path(d) / f"{name}.npy", np.array([x for r in rows for x in r], np.int64))
    np.save(Path(d) / f"{name}_off.npy", off)


def load_ragged(d, name):
    flat, off = np.load(Path(d) / f"{name}.npy"), np.load(Path(d) / f"{name}_off.npy")
    return [flat[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]


def prompt_ids(encode, k, bos=0):
    """The AV's prompt in the chat format (chat/prompts.py render): "<bos>User: Describe this activation: S..S\\n"
    "Assistant:" with k placeholder rows S (id bos; the soft tokens replace them). Returns (ids, ph)."""
    ids = [bos] + encode("User:") + encode(" " + PROMPT)
    ph = len(ids)
    ids += [bos] * k + encode("\n") + encode("Assistant:")
    return ids, ph


def write_dir(d, cfg, P, *, layer, k, prompt, ph, A, mean, std, split, ex_rows, tm_rows, vocab_rows, max_new, eos=0,
              rows=8, texts=None, meta=None):
    """An examples/nla.tern input directory (the layout in this module's docstring)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "out").mkdir(exist_ok=True)
    A = np.asarray(A, np.float64)
    std = std_floor(std)
    T = max(len(prompt) + max_new + 1, max_new + 2)
    c = [cfg["V"], cfg["D"], cfg["NL"], cfg["H"], cfg["F"], cfg["KVQ"], rows, T]
    np.save(d / "cfg.npy", np.array(c, np.int64))
    np.save(d / "params.npy", np.asarray(P, np.float32))
    split = np.asarray(split, np.int64)
    np.save(d / "nla_cfg.npy", np.array([layer, k, ph, A.shape[1], max_new, eos, int((split == 0).sum()),
                                         int((split == 1).sum())], np.int64))
    np.save(d / "prompt.npy", np.array(prompt, np.int64))
    np.save(d / "a.npy", A)
    np.save(d / "z.npy", ((A - mean) / std).astype(np.float32))
    np.save(d / "mean.npy", np.asarray(mean, np.float64))
    np.save(d / "std.npy", std)
    np.save(d / "split.npy", split)
    save_ragged(d, "ex_tok", [list(r)[:max_new] for r in ex_rows])
    save_ragged(d, "tm_tok", [list(r)[:max_new] for r in tm_rows])
    save_ragged(d, "vocab", vocab_rows)
    if texts is not None:
        (d / "texts.json").write_text(json.dumps(texts))
    (d / "meta.json").write_text(json.dumps(meta or {}, indent=1))


# ------------------------------------------------------------------ prep

def load_reader(run):
    """(cfg dict, flat float32 params) of a tern hybrid run (cfg.npy + params.npy or resume/params.npy) or a
    train_memory.py run (needs MLX)."""
    run = Path(run)
    if (run / "cfg.npy").exists() and not (run / "args.json").exists():
        p = run / "params.npy"
        if not p.exists():
            p = run / "resume" / "params.npy"
        return cfg_dict(np.load(run / "cfg.npy")), np.load(p).astype(np.float32)
    from triadic import hybrid_ref as H
    a = json.loads((run / "args.json").read_text())
    cfg = H.cfg_of_run(run, 1, a["seq_len"])
    m = H.model(cfg)
    m.load_weights(str(run / "model.safetensors"))
    return cfg, H.flatten(cfg, m.parameters())


def token_bytes(tok):
    """Every token id's bytes (phase0/babi_rl.py's, without its MLX imports): byte-level BPE pieces through the GPT-2
    byte <-> unicode table inverted."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    out = []
    for i in range(tok.vocab):
        piece = tok.tok.id_to_token(i)
        out.append(bytes(inv[ch] for ch in piece) if all(ch in inv for ch in piece) else piece.encode())
    return out


def model_dir(run):
    p = Path(run)
    return p if p.is_dir() else p.parent


def piece(s):
    return "'" + s.replace("\n", "\\n").replace("'", "`") + "'"


def template_explanation(cur, prev, lens_top):
    """chat/nla_train.py's logit-lens template."""
    nxt = ", ".join(piece(p) for p in lens_top)
    before = f" after {piece(prev)}" if prev is not None else ""
    return f"The current token is {piece(cur)}{before}. At this layer the state already predicts {nxt} as the next token."


def read_notes(run, layer):
    """explanations.jsonl records of the layer, one per (ids, pos): source "claude" first, then the highest fve."""
    f = model_dir(run) / NLA_DIR / NOTES
    best = {}
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("layer") != layer or not r.get("explanation") or "ids" not in r or "pos" not in r:
                continue
            key = (tuple(int(t) for t in r["ids"]), int(r["pos"]))
            score = (r.get("source") == "claude", r.get("fve") if r.get("fve") is not None else -1e9)
            if key not in best or score > best[key][0]:
                best[key] = (score, r)
    return [r for _, r in best.values()]


def split_key(ids, pos, frac):
    h = hashlib.sha1(f"{list(map(int, ids))}:{int(pos)}".encode()).digest()
    return int.from_bytes(h[:4], "little") / 2 ** 32 < frac


def load_stats(run, layer):
    """chat/nla.py's (mean, std) of the layer when that module (NLA-lite) has them, else None."""
    try:
        from chat import nla
        s = nla.load_stats(run, layer)
    except Exception:                                           # noqa: BLE001 - no NLA-lite: the targets' own stats
        return None
    if s is None:
        return None
    if isinstance(s, dict):
        return np.asarray(s["mean"], np.float64), np.asarray(s["std"], np.float64)
    return np.asarray(s[0], np.float64), np.asarray(s[1], np.float64)


def prep(d, run, layer=None, k=4, text=None, corpus=None, windows=64, length=64, positions=8, heldout=0.2,
         max_new=48, rows=8, seed=0, tokenizer=None):
    from chat.engine import run_tokenizer
    from chat.prompts import BOS, Tokenizer
    cfg, P = load_reader(run)
    layer = cfg["NL"] // 2 if layer is None else layer
    tok = Tokenizer(tokenizer or run_tokenizer(run) or ROOT / "data" / "tokenizer.json")
    rng = np.random.default_rng(seed)
    if text:
        ids = np.array([BOS] + tok.encode(Path(text).read_text()), np.int64)
    else:
        from chat.tuned_lens import corpus_tokens
        ids = np.asarray(corpus_tokens(corpus or "tinystories", "train"))
    n = max(2, min(length, len(ids)))
    starts = rng.integers(0, len(ids) - n + 1, size=windows)
    wins = [[BOS] + [int(t) for t in ids[s + 1:s + n]] for s in starts]
    order = rng.permutation(len(wins))
    held_w = set(order[:round(len(wins) * heldout)].tolist()) if len(wins) > 1 else set()
    L = layout(cfg)
    E = P[:cfg["V"] * cfg["D"]].astype(np.float64).reshape(cfg["V"], cfg["D"])
    g_norm = P[L["norm"]:L["norm"] + cfg["D"]].astype(np.float64)

    def targets(w, ps):
        f = forward(cfg, P, w)
        x = f["X"][layer + 1]
        lens = rmsnorm(x, g_norm) @ E.T
        out = []
        for t in ps:
            top = [int(i) for i in np.argsort(-lens[t], kind="stable")[:3]]
            prev = tok.pieces([w[t - 1]])[0] if t > 0 else None
            out.append((x[t], template_explanation(tok.pieces([w[t]])[0], prev, tok.pieces(top))))
        return out

    A, split, warm, tmpl, src = [], [], [], [], []
    for i, w in enumerate(wins):
        cand = np.arange(1, len(w))
        ps = sorted(int(t) for t in rng.choice(cand, size=min(positions, len(cand)), replace=False))
        for a, s in targets(w, ps):
            A.append(a)
            split.append(int(i in held_w))
            warm.append(s)
            tmpl.append(s)
            src.append("template")
    notes = read_notes(run, layer)
    for r in notes:
        (a, s), = targets([int(t) for t in r["ids"]], [int(r["pos"])])
        A.append(a)
        split.append(int(split_key(r["ids"], r["pos"], heldout)))
        warm.append(r["explanation"])
        tmpl.append(s)
        src.append(r.get("source") or "notes")
    A = np.array(A)
    st = load_stats(run, layer)
    mean, std = st if st is not None else (A[np.array(split) == 0].mean(0), A[np.array(split) == 0].std(0))
    enc = lambda s: tok.encode(" " + " ".join(s.split()))
    prompt, ph = prompt_ids(tok.encode, k, BOS)
    vocab = [list(b) for b in token_bytes(tok)][:cfg["V"]]
    vocab += [[] for _ in range(cfg["V"] - len(vocab))]         # ids the tokenizer lacks decode to nothing
    meta = {"run": str(Path(run).resolve()), "layer": layer, "k": k, "tokenizer": tok.path, "targets":
            "phase0/nla_prep.py forward (float64 numpy transcription of hybrid_model.tern)",
            "stats": "chat.nla" if st is not None else "train targets", "notes": len(notes), "windows": len(wins),
            "positions": positions, "len": n, "emb_rms": emb_rms(cfg, P), "prompt": PROMPT}
    write_dir(d, cfg, P, layer=layer, k=k, prompt=prompt, ph=ph, A=A, mean=mean, std=std, split=split,
              ex_rows=[enc(s) for s in warm], tm_rows=[enc(s) for s in tmpl],
              vocab_rows=vocab, max_new=max_new, rows=rows,
              texts={"warm": warm, "template": tmpl, "source": src}, meta=meta)
    long = np.mean([len(enc(s)) > max_new for s in warm])
    print(f"{d}: {len(A)} targets ({int(np.sum(split))} held out, {len(notes)} from {NOTES}), layer {layer}, D "
          f"{A.shape[1]}, k {k}, prompt {len(prompt)} tokens, {long:.0%} of the warm texts cut at max_new {max_new}")


# ------------------------------------------------------------------ export and loading

STAGE_FILES = ["params.npy", "adapter.npy", "ar_head.npy", "ar_params.npy"]
DIR_FILES = ["cfg.npy", "nla_cfg.npy", "prompt.npy", "mean.npy", "std.npy", "vocab.npy", "vocab_off.npy"]


def export(d, out, stage=None, dest=None):
    """The trained weights of OUT (stage rl if it exists, else sft) -> <model dir>/nla/tern/ (or dest): params.npy (the
    AV's reader, grpo.tern's layout), adapter.npy, ar_head.npy, ar_params.npy (the AR's reader), the DIR files tern
    needs to run them, config.json."""
    d, out = Path(d), Path(out)
    stage = stage or ("rl" if (out / "rl_params.npy").exists() else "sft")
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    dest = Path(dest) if dest else model_dir(meta["run"]) / NLA_DIR / TERN_DIR
    dest.mkdir(parents=True, exist_ok=True)
    for f in DIR_FILES:
        shutil.copy(d / f, dest / f)
    for f in STAGE_FILES:
        src = out / f"{stage}_{f}"
        if f == "ar_params.npy" and not src.exists():
            src = d / "params.npy"                       # the AR's reader is the frozen original
        shutil.copy(src, dest / f)
    nc = [int(x) for x in np.load(d / "nla_cfg.npy")]
    tcfg = json.loads((out / f"{stage}_config.json").read_text()) if (out / f"{stage}_config.json").exists() else {}
    cfg = {**tcfg, "layer": nc[0], "k": nc[1], "ph": nc[2], "D": nc[3], "max_new": nc[4], "stage": stage,
           "reader": meta.get("run"), "tokenizer": meta.get("tokenizer"), "source_dir": str(d.resolve()),
           "out": str(out.resolve())}
    (dest / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"exported {out} ({stage}) -> {dest}")
    return dest


def find_tern(model_path, layer=None):
    d = model_dir(model_path) / NLA_DIR / TERN_DIR
    f = d / "config.json"
    if f.exists() and (layer is None or json.loads(f.read_text()).get("layer") == layer):
        return d
    return None


class TernNLA:
    """A trained tern NLA in real units: verbalize(a, n, temperature) -> [str], reconstruct(texts) -> (n, D), fve.
    Runs examples/nla.tern's verbalize / reconstruct modes on the exported directory, compiled (binary=) or
    interpreted."""

    def __init__(self, path, binary=None, tokenizer=None, timeout=600):
        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.layer, self.D = self.cfg["layer"], self.cfg["D"]
        self.mean, self.std = np.load(self.path / "mean.npy"), np.load(self.path / "std.npy")
        self.binary, self.timeout = binary, timeout
        self._tok = tokenizer
        self.lock = threading.Lock()

    @property
    def tok(self):
        if self._tok is None:
            from chat.prompts import Tokenizer
            self._tok = Tokenizer(self.cfg.get("tokenizer") or ROOT / "data" / "tokenizer.json")
        return self._tok

    def _run(self, *args):
        cmd = [str(self.binary)] if self.binary else [sys.executable, "-m", "tern", str(PROG)]
        r = subprocess.run(["perl", "-e", f"alarm {self.timeout}; exec @ARGV", *cmd, *map(str, args)],
                           capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"nla.tern {args[0]}: {r.stderr.strip()}")
        return r.stdout

    def verbalize_ids(self, z, n=1, temperature=1.0, seed=0):
        """Token ids of n explanations per row of z (normalized, (m, D))."""
        with self.lock, tempfile.TemporaryDirectory() as q:
            np.save(Path(q) / "z.npy", np.asarray(z, np.float32).reshape(-1, self.D))
            self._run("verbalize", self.path, self.path, q, f"n={n}", f"temp={temperature}", f"seed={seed}",
                      "stage=")
            rows = load_ragged(q, "v_tok")
        return [rows[i * n:(i + 1) * n] for i in range(len(rows) // n)]

    def verbalize(self, a, n=1, temperature=1.0, seed=0):
        z = (np.asarray(a, np.float64).reshape(1, -1) - self.mean) / self.std
        return [self.tok.decode(t).strip() for t in self.verbalize_ids(z, n, temperature, seed)[0]]

    def reconstruct_ids(self, rows):
        with self.lock, tempfile.TemporaryDirectory() as q:
            save_ragged(q, "r_tok", rows)
            self._run("reconstruct", self.path, self.path, q, "stage=")
            return np.load(Path(q) / "zhat.npy").astype(np.float64)

    def reconstruct(self, texts):
        rows = [self.tok.encode(" " + " ".join(t.split()))[:self.cfg["max_new"]] for t in texts]
        return self.reconstruct_ids(rows) * self.std + self.mean

    def fve(self, texts, a):
        return fve_rows(self.reconstruct(texts), np.asarray(a)[None], self.mean)


def load_tern_nla(model_path, layer, binary=None):
    """The exported tern NLA of a model's layer (TernNLA) or None. binary: a compiled examples/nla.tern (else the
    interpreter runs it)."""
    d = find_tern(model_path, layer)
    return TernNLA(d, binary) if d is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prep", "export"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--run", help="prep: the reader / target (a tern run or a train_memory.py run)")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--k", type=int, default=4, help="soft tokens")
    ap.add_argument("--text")
    ap.add_argument("--corpus")
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--len", type=int, default=64)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--heldout", type=float, default=0.2)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--rows", type=int, default=8, help="rows per training chunk")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer")
    ap.add_argument("--stage", choices=["sft", "rl"])
    ap.add_argument("--dest")
    a = ap.parse_args()
    if a.mode == "prep":
        prep(a.args[0], a.run, a.layer, a.k, a.text, a.corpus, a.windows, a.len, a.positions, a.heldout, a.max_new,
             a.rows, a.seed, a.tokenizer)
    else:
        export(a.args[0], a.args[1], a.stage, a.dest)


if __name__ == "__main__":
    main()
