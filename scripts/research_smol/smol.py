"""SmolLM2-135M in MLX with simulated (fake-quant) conversions to our integer / ternary formats.

Python, not tern: MLX training and Hugging Face downloads are on CLAUDE.md's list of Python's uses. The forward is
written here (no mlx-lm dependency) so that every quantization site is explicit:

    weights   per output row (W is out x in): "f" float, "int8" absmax int8 (our int16 master's int8 copy
              W8 = rshr(P, 8) with a per-row scale), "tern_bitnet" BitNet b1.58 absmean (round(w / mean|w|)
              clipped to -1..1, scale mean|w|), "tern_ours" our ternarize_rows rule (sign(w) where
              |w| > 0.7 mean|w|, least-squares row scale sum_kept|w| / count; intref_hybrid.ternarize_rows)
    emb       the tied embedding / head E: "f", "int8", "tern_ours" (a trit E), "tern_bitnet"
    act8      int8 per-token absmax at every matrix input (the inorm output q, the attention output before W_o,
              the SwiGLU hidden before W_down, the final norm before the head), as our forward's quant()
    kvq       L > 0: q and k (after RoPE) and v quantized per head vector to -L..L times max|z| / L
              (our qlevels / KVQ; L = 4 is two balanced trits)

Every quantizer has a straight-through backward (x + stop_gradient(q(x) - x)), so the same forward is the QAT proxy.
"""

import json
import math
import sys
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ternary.paths import RUNS  # noqa: E402  (the main checkout's runs/ from a worktree)

MODEL_DIR = ROOT / "data" / "smollm2-135m"

LINEARS_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
LINEARS_FFN = ("gate_proj", "up_proj", "down_proj")


def setup_memory(limit_gb=8.0, cache_gb=1.5):
    """Cap MLX (the default cache limit is the whole working set, ~17.8 GB here: buffers of every batch shape were
    kept, and with a concurrent eval the machine ran out of memory and panicked). Call at startup."""
    mx.set_memory_limit(int(limit_gb * 2**30))
    mx.set_cache_limit(int(cache_gb * 2**30))


def rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS: bytes


def mem_report(tag=""):
    return (f"{tag} active {mx.get_active_memory() / 2**30:.2f} GB, peak {mx.get_peak_memory() / 2**30:.2f} GB, "
            f"cache {mx.get_cache_memory() / 2**30:.2f} GB, max RSS {rss_mb() / 1024:.2f} GB")


@dataclass(frozen=True)
class QCfg:
    w_attn: str = "f"
    w_ffn: str = "f"
    emb: str = "f"
    act8: bool = False
    kvq: int = 0
    rot: bool = False   # online randomized Hadamard rotations (QuaRot / QuIP#): masters live in the rotated basis
    name: str = "float"

    def tag(self):
        return self.name


def load_config(d=MODEL_DIR):
    return json.loads((Path(d) / "config.json").read_text())


def load_weights(d=MODEL_DIR, dtype=mx.float32):
    w = mx.load(str(Path(d) / "model.safetensors"))
    return {k: v.astype(dtype) for k, v in w.items()}


# ---- quantizers (forward values; ste() wraps them) ----

def ste(x, q):
    return x + mx.stop_gradient(q - x)


def q_int8_rows(w):
    s = mx.maximum(mx.max(mx.abs(w), axis=-1, keepdims=True), 1e-12) / 127.0
    return mx.clip(mx.round(w / s), -127, 127) * s


def q_tern_bitnet(w):
    g = mx.maximum(mx.mean(mx.abs(w), axis=-1, keepdims=True), 1e-8)
    return mx.clip(mx.round(w / g), -1, 1) * g


def q_tern_ours(w):
    a = mx.abs(w)
    m = mx.mean(a, axis=-1, keepdims=True)
    keep = (a > 0.7 * m).astype(w.dtype)
    cnt = mx.maximum(mx.sum(keep, axis=-1, keepdims=True), 1.0)
    s = mx.sum(a * keep, axis=-1, keepdims=True) / cnt
    return mx.sign(w) * keep * s


def q_tern2(w):
    """two trits per weight: s1 T1 + s2 T2 (our rule on w, then on the residual), 9 levels."""
    t1 = q_tern_ours(w)
    return t1 + q_tern_ours(w - t1)


WQ = {"f": None, "given": None, "int8": q_int8_rows, "tern_bitnet": q_tern_bitnet, "tern_ours": q_tern_ours,
      "tern2": q_tern2}


# ---- Hadamard rotations ----

def _paley12():
    q = 11
    res = {(i * i) % q for i in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)  # noqa: E731
    Q = np.array([[chi(j - i) for j in range(q)] for i in range(q)], dtype=np.float64)
    S = np.zeros((12, 12))
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Q
    return np.eye(12) + S


def hadamard(n):
    """an n x n +-1 Hadamard matrix (Sylvester x Paley 12), n = 2^k or 12^a 2^k."""
    H = np.ones((1, 1))
    m = n
    while m % 12 == 0:
        H = np.kron(H, _paley12())
        m //= 12
    assert m & (m - 1) == 0, n
    S = np.ones((1, 1))
    while S.shape[0] < m:
        S = np.block([[S, S], [S, -S]])
    H = np.kron(H, S)
    assert np.allclose(H @ H.T, n * np.eye(n))
    return H


_ROT = {}


def rotation(n, seed=0):
    """the orthogonal randomized Hadamard diag(signs) H / sqrt(n) (float32), cached."""
    if n not in _ROT:
        sg = np.random.default_rng(1000 + n + seed).choice([-1.0, 1.0], size=n)
        _ROT[n] = mx.array((sg[:, None] * hadamard(n) / math.sqrt(n)).astype(np.float32))
    return _ROT[n]


def head_rot(dh, H):
    """block-diagonal per-head rotation (H heads of dh), symmetric Sylvester / sqrt(dh): its own inverse."""
    h = hadamard(dh) / math.sqrt(dh)
    return mx.array(np.kron(np.eye(H), h).astype(np.float32))


def rotate_weights(W, cfg):
    """SmolLM2's float weights in the rotated basis of a rot=True forward (the same function in float):
    every linear reads its input through an online rotation R_n (W -> W R_n); the attention's v and q, k (after
    RoPE) are rotated per head by the symmetric B = blockdiag(H_64 / 8), which W_o's input folds back (W_o -> W_o B)."""
    D = cfg["hidden_size"]
    H = cfg["num_attention_heads"]
    dh = D // H
    R = rotation(D)
    Rf = rotation(cfg["intermediate_size"])
    B = head_rot(dh, H)
    Bkv = head_rot(dh, cfg["num_key_value_heads"])
    out = dict(W)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for n in ("q_proj", "k_proj"):
            out[p + "self_attn." + n + ".weight"] = W[p + "self_attn." + n + ".weight"] @ R
        out[p + "self_attn.v_proj.weight"] = Bkv @ W[p + "self_attn.v_proj.weight"] @ R
        out[p + "self_attn.o_proj.weight"] = W[p + "self_attn.o_proj.weight"] @ B @ R
        for n in ("gate_proj", "up_proj"):
            out[p + "mlp." + n + ".weight"] = W[p + "mlp." + n + ".weight"] @ R
        out[p + "mlp.down_proj.weight"] = W[p + "mlp.down_proj.weight"] @ Rf
    return out


def qw(w, kind):
    f = WQ[kind]
    return w if f is None else ste(w, f(w))


def q_act8(x):
    s = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), 1e-12) / 127.0
    return ste(x, mx.round(x / s) * s)


def q_levels(z, L):
    m = mx.maximum(mx.max(mx.abs(z), axis=-1, keepdims=True), 1e-12)
    return ste(z, mx.round(z * (L / m)) * (m / L))


# ---- the model ----

def quantize_weights(W, qc: QCfg, cfg):
    """The weights the forward reads, quantized per qc (with the STE, so gradients reach the float masters)."""
    out = {}
    out["E"] = qw(W["model.embed_tokens.weight"], qc.emb)
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        for n in LINEARS_ATTN:
            out[p + n] = qw(W[p + "self_attn." + n + ".weight"], qc.w_attn)
        for n in LINEARS_FFN:
            out[p + n] = qw(W[p + "mlp." + n + ".weight"], qc.w_ffn)
        out[p + "ln1"] = W[p + "input_layernorm.weight"]
        out[p + "ln2"] = W[p + "post_attention_layernorm.weight"]
    out["lnf"] = W["model.norm.weight"]
    return out


def _cap(cap, key, z):
    if cap is not None:
        z = z.reshape(-1, z.shape[-1]).astype(mx.float32)
        cap[key] = cap.get(key, 0) + z.T @ z


def forward(Q, ids, qc: QCfg, cfg, return_hidden=False, cap=None):
    """Logits (B, T, V) of ids (B, T) from quantized weights Q (quantize_weights)."""
    D = cfg["hidden_size"]
    H = cfg["num_attention_heads"]
    KV = cfg["num_key_value_heads"]
    dh = D // H
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    B, T = ids.shape
    act = q_act8 if qc.act8 else (lambda x: x)
    if qc.rot:
        R, Rf, Bh = rotation(D), rotation(cfg["intermediate_size"]), mx.array(hadamard(dh) / math.sqrt(dh), mx.float32)
        R, Rf, Bh = R.astype(Q["E"].dtype), Rf.astype(Q["E"].dtype), Bh.astype(Q["E"].dtype)
        rin, rf = (lambda z: z @ R), (lambda z: z @ Rf)
    else:
        rin = rf = (lambda z: z)
    x = Q["E"][ids]
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        h = act(rin(mx.fast.rms_norm(x, Q[p + "ln1"], eps)))
        _cap(cap, p + "attn_in", h)
        q = (h @ Q[p + "q_proj"].T).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        k = (h @ Q[p + "k_proj"].T).reshape(B, T, KV, dh).transpose(0, 2, 1, 3)
        v = (h @ Q[p + "v_proj"].T).reshape(B, T, KV, dh).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, dh, traditional=False, base=theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, dh, traditional=False, base=theta, scale=1.0, offset=0)
        if qc.rot:   # per head: q.k unchanged (B orthogonal); v's rotation is folded into W_o
            q, k = q @ Bh, k @ Bh
        if qc.kvq:
            q, k, v = q_levels(q, qc.kvq), q_levels(k, qc.kvq), q_levels(v, qc.kvq)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(dh), mask="causal")
        o = act(rin(o.transpose(0, 2, 1, 3).reshape(B, T, D)))
        _cap(cap, p + "o_in", o)
        x = x + o @ Q[p + "o_proj"].T
        h = act(rin(mx.fast.rms_norm(x, Q[p + "ln2"], eps)))
        _cap(cap, p + "ffn_in", h)
        m = act(rf(mx.sigmoid(g := h @ Q[p + "gate_proj"].T) * g * (h @ Q[p + "up_proj"].T)))
        _cap(cap, p + "down_in", m)
        x = x + m @ Q[p + "down_proj"].T
    x = act(mx.fast.rms_norm(x, Q["lnf"], eps))
    if return_hidden:
        return x
    return x @ Q["E"].T


# ---- the variants of stage 1 ----

VARIANTS = {
    "float": QCfg(name="float"),
    "int8w": QCfg(w_attn="int8", w_ffn="int8", emb="int8", name="int8w"),
    "int8w_act8": QCfg(w_attn="int8", w_ffn="int8", emb="int8", act8=True, name="int8w_act8"),
    "next6fmt": QCfg(w_attn="int8", w_ffn="int8", emb="tern_ours", act8=True, kvq=4, name="next6fmt"),
    "bitnet": QCfg(w_attn="tern_bitnet", w_ffn="tern_bitnet", emb="int8", name="bitnet"),
    "bitnet_act8": QCfg(w_attn="tern_bitnet", w_ffn="tern_bitnet", emb="int8", act8=True, name="bitnet_act8"),
    "tern_ours": QCfg(w_attn="tern_ours", w_ffn="tern_ours", emb="int8", name="tern_ours"),
    "ours_full": QCfg(w_attn="tern_ours", w_ffn="tern_ours", emb="tern_ours", act8=True, kvq=4, name="ours_full"),
    "ours_int8E": QCfg(w_attn="tern_ours", w_ffn="tern_ours", emb="int8", act8=True, kvq=4, name="ours_int8E"),
    "tern_ffn": QCfg(w_ffn="tern_ours", emb="int8", name="tern_ffn"),
    "tern_attn": QCfg(w_attn="tern_ours", emb="int8", name="tern_attn"),
    "trit_E": QCfg(emb="tern_ours", name="trit_E"),
    "kvq4": QCfg(kvq=4, name="kvq4"),
    "act8": QCfg(act8=True, name="act8"),
}


# ---- tokenizers and evaluation text ----

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def piece_bytes(tokenizer_json):
    """bytes of every token of a byte-level BPE (specials: None)."""
    t = json.loads(Path(tokenizer_json).read_text())
    inv = {v: k for k, v in bytes_to_unicode().items()}
    vocab = t["model"]["vocab"]
    out = [None] * (max(vocab.values()) + 1)
    for s, i in vocab.items():
        out[i] = bytes(inv[c] for c in s)
    specials = {a["id"]: a["content"] for a in t["added_tokens"]}
    for i in specials:
        if i < len(out):
            out[i] = None
    return out, specials


def smol_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


# our specials -> one SmolLM2 special token each (a special counts one byte, as modelbench counts it)
SPECIAL_MAP = {"<|endoftext|>": 0, "<|system|>": 1, "<|user|>": 1, "<|assistant|>": 1, "<|end|>": 2}


def window_segments(win, pieces, specials):
    """A window of our token ids -> list of segments: bytes (text) or int (a SmolLM2 special id)."""
    segs = []
    buf = bytearray()
    for t in win:
        t = int(t)
        if pieces[t] is None:
            if buf:
                segs.append(bytes(buf))
                buf = bytearray()
            segs.append(SPECIAL_MAP.get(specials.get(t, ""), 0))
        else:
            buf += pieces[t]
    if buf:
        segs.append(bytes(buf))
    return segs


def encode_segments(tok, segs):
    ids = []
    for s in segs:
        if isinstance(s, int):
            ids.append(s)
        elif s:
            ids += tok.encode(s.decode("utf-8", errors="replace"), add_special_tokens=False).ids
    return ids


def build_eval(n_windows=64, length=256, data=ROOT / "data" / "mix-next" / "valid.bin",
               our_tok=ROOT / "data" / "mix-next" / "tokenizer.json"):
    """modelbench's windows (the first n_windows x (length + 1) tokens of data) re-tokenized for SmolLM2.

    Returns a list of (ctx_ids, target_ids, bytes): the first piece of the window is the context (unscored, as in
    modelbench), the rest is scored; bytes counts the targets as modelbench does (piece bytes, a special = 1)."""
    v = np.fromfile(data, dtype=np.uint32)[: n_windows * (length + 1)].reshape(n_windows, length + 1)
    pieces, specials = piece_bytes(our_tok)
    tok = smol_tokenizer()
    out = []
    for w in v:
        nbytes = sum(1 if pieces[int(t)] is None else len(pieces[int(t)]) for t in w[1:])
        ctx = encode_segments(tok, window_segments(w[:1], pieces, specials))
        tgt = encode_segments(tok, window_segments(w[1:], pieces, specials))
        out.append((ctx, tgt, nbytes))
    return out


HEAD_ROWS = 1024  # rows of the head's logits at once: 1024 x 49152 x 4 B = 200 MB


def target_logprobs(Q, h, tgt):
    """log p(tgt) per row from final hidden states h (N, D) through the tied head, HEAD_ROWS rows at a time."""
    out = []
    for i in range(0, h.shape[0], HEAD_ROWS):
        lg = h[i: i + HEAD_ROWS] @ Q["E"].T
        t = tgt[i: i + HEAD_ROWS]
        out.append(mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0] - mx.logsumexp(lg, axis=-1))
    return mx.concatenate(out)


def score_batch(Q, qc, cfg, seqs, n_ctx):
    """Sum of log p of each sequence's tokens after its first n_ctx[i] tokens (and the per-sequence count)."""
    L = max(len(s) for s in seqs)
    ids = np.zeros((len(seqs), L), dtype=np.int32)
    mask = np.zeros((len(seqs), L - 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
        mask[i, n_ctx[i] - 1: len(s) - 1] = 1.0
    x = mx.array(ids)
    h = forward(Q, x[:, :-1], qc, cfg, return_hidden=True)
    B, T, D = h.shape
    lp = target_logprobs(Q, h.reshape(B * T, D), x[:, 1:].reshape(-1)).reshape(B, T)
    s = mx.sum(lp * mx.array(mask), axis=-1)
    mx.eval(s)
    return np.array(s, dtype=np.float64)


def eval_bpb(Q, qc, cfg, ev, batch=8):
    total_nll = 0.0
    total_bytes = 0
    ntok = 0
    per = []
    for i in range(0, len(ev), batch):
        chunk = ev[i: i + batch]
        seqs = [c + t for c, t, _ in chunk]
        s = score_batch(Q, qc, cfg, seqs, [len(c) for c, _, _ in chunk])
        for (c, t, b), v in zip(chunk, s):
            total_nll -= v
            total_bytes += b
            ntok += len(t)
            per.append((-v / math.log(2)) / b)
    return {"bpb": total_nll / math.log(2) / total_bytes, "nll_tok": total_nll / ntok, "tokens": ntok,
            "bytes": total_bytes, "bytes_per_token": total_bytes / ntok, "per_window_bpb": per}


# ---- multiple choice, modelbench's scoring ----

def load_items(path, limit=0):
    items = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        v = json.loads(line)
        if "sentence_good" in v:
            it = ([""], [v["sentence_good"], v["sentence_bad"]], 0)
        elif "endings" in v:
            it = ([v["ctx"]], [" " + e for e in v["endings"]], int(v["label"]))
        elif "contexts" in v:
            it = (v["contexts"], [v["continuation"]], int(v["gold"]))
        elif "choices" in v:
            it = ([v["context"]], v["choices"], int(v["gold"]))
        else:
            continue
        items.append(it)
        if limit and len(items) >= limit:
            break
    return items


def _pick(scores, gold):
    best = max(scores)
    if scores[gold] < best:
        return 0.0
    return 1.0 / sum(1 for s in scores if s == best)


def eval_mc(Q, qc, cfg, path, limit=0, batch=16, tok=None):
    tok = tok or smol_tokenizer()
    items = load_items(path, limit)
    enc = {}

    def e(s):
        if s not in enc:
            enc[s] = tok.encode(s, add_special_tokens=False).ids
        return enc[s]

    rows = []  # (item index, option, ctx ids, cont ids)
    for k, (ctxs, chs, gold) in enumerate(items):
        n = max(len(ctxs), len(chs))
        for i in range(n):
            c = e(ctxs[i] if len(ctxs) > 1 else ctxs[0]) or [0]
            ch = chs[i] if len(chs) > 1 else chs[0]
            rows.append((k, i, c, e(ch), ch))
    order = sorted(range(len(rows)), key=lambda r: len(rows[r][2]) + len(rows[r][3]))
    ll = [0.0] * len(rows)
    for j in range(0, len(order), batch):
        idx = order[j: j + batch]
        s = score_batch(Q, qc, cfg, [rows[r][2] + rows[r][3] for r in idx], [len(rows[r][2]) for r in idx])
        for r, v in zip(idx, s):
            ll[r] = v
    acc = accn = chance = 0.0
    n_mc = 0
    by_item = {}
    for r, (k, i, c, ct, ch) in enumerate(rows):
        by_item.setdefault(k, []).append((ll[r], ll[r] / max(len(ch.encode("utf-8")), 1)))
    for k, (ctxs, chs, gold) in enumerate(items):
        res = by_item[k]
        acc += _pick([a for a, _ in res], gold)
        accn += _pick([b for _, b in res], gold)
        chance += 1.0 / len(res)
        n_mc += 1
    n = max(n_mc, 1)
    p = acc / n
    return {"acc": p, "acc_norm": accn / n, "chance": chance / n, "items": n_mc, "acc_se": math.sqrt(p * (1 - p) / n)}


TASKS = {"hellaswag": 2000, "arc_easy": 0, "arc_challenge": 0, "piqa": 0, "winogrande": 0}


def eval_tasks(Q, qc, cfg, tasks=TASKS, task_dir=ROOT / "data" / "tasks"):
    tok = smol_tokenizer()
    return {name: eval_mc(Q, qc, cfg, task_dir / f"{name}.jsonl", limit, tok=tok) for name, limit in tasks.items()}
