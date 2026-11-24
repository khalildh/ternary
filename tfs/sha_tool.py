"""SHA-256 round-serial through the context, a compiled tool (docs/wire_sha256.md, mode b): its meaning (the spec the
net examples/wire/sha_tool_net.tern is checked against), token layout and the net's token embedding.

Tokens, ids LO .. LO + 260:

    LO + 0..255   <|sha_00|> .. <|sha_ff|>   bytes (the model writes them in a call; the rows are forced bytes too)
    LO + 256      <|sha|>                    the model writes
    LO + 257      <|sha_go|>                 the model writes
    LO + 258..260 <|sha_ans|> <|sha_done|> <|sha_err|>     reserved: only forced

    <|sha|> B_0 .. B_{n-1} <|sha_go|>  ->  rows <|sha_ans|> D_0 .. D_31 <|sha_done|>      0 <= n <= NMAX
                                       ->  <|sha_err|>                                    anything else

The rows (sha_tool_net.tern's header): per block 68 rows of 12 bytes [W A E], 4 pre-rows (the chaining value) then
64 rounds. The spec is positional, the stream read the way the net reads it (every read clamped to 0 .. p): at a
position whose latest call marker (<|sha|>, <|sha_go|>, <|sha_done|>, <|sha_err|>) is <|sha_go|> at e, the forced
token is computed from o = p - e and the bytes at the positions the net reads. A transcript that follows the forced
tokens gets the true digest (checked against hashlib). Python because the runner (tfs/circuit.py) and the merge are.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

S = 261
NMAX = 1000
NBMAX = 16
BLK = 816
M32 = 0xFFFFFFFF
K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
     0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
     0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
     0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
     0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
     0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
     0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
     0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


class Layout:
    def __init__(self, lo):
        self.lo = lo
        self.CALL, self.GO, self.ANS, self.DONE, self.ERR = (lo + 256 + i for i in range(5))
        self.markers = {self.CALL, self.GO, self.DONE, self.ERR}

    def byte(self, t):
        """The byte a token holds (its b0..b7 features), else 0."""
        return t - self.lo if self.lo <= t < self.lo + 256 else 0

    def is_byte(self, t):
        return self.lo <= t < self.lo + 256

    def name(self, t):
        i = t - self.lo
        return f"<|sha_{i:02x}|>" if i < 256 else ["<|sha|>", "<|sha_go|>", "<|sha_ans|>", "<|sha_done|>",
                                                    "<|sha_err|>"][i - 256]

    def tokens(self):
        return [self.name(self.lo + i) for i in range(S)]

    def reserved(self):
        return range(self.lo + 258, self.lo + S)

    def call(self, msg):
        return [self.CALL, *(self.lo + b for b in msg), self.GO]


def features(lay):
    """The net's token embedding for vocabulary V (sha_tool_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[:, col["NONBYTE"]] = 1
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        F[lay.CALL, col["CALL"]] = F[lay.GO, col["GO"]] = 1
        if "ANS" in col:                                # (nets exported before the guard have no ANS feature)
            F[lay.ANS, col["ANS"]] = 1
        for v in range(256):
            t = lay.lo + v
            F[t, col["NONBYTE"]] = 0
            for k in range(8):
                F[t, col[f"b{k}"]] = (v >> k) & 1
        return F
    return table


def _word(bs):
    return (bs[0] << 24) | (bs[1] << 16) | (bs[2] << 8) | bs[3]


def step(lay, toks, idx=None):
    """The token forced after the last position of toks, or None. idx: (latest marker, latest call, latest non-byte)
    at or before the last position, if the caller keeps them (Spec), else found by scanning."""
    p = len(toks) - 1

    def latest(pred, x):
        for j in range(x, 0, -1):
            if pred(toks[j]):
                return j
        return None

    if idx is None:
        e = latest(lambda t: t in lay.markers, p)
        lnb_p = latest(lambda t: not lay.is_byte(t), p) or 0
    else:
        e, _, lnb_p = idx
    if e is None or toks[e] != lay.GO:
        return None
    o = p - e
    c = latest(lambda t: t == lay.CALL, e)
    lnb = latest(lambda t: not lay.is_byte(t), e - 1) or 0     # BOS (0) is a non-byte
    n = e - (c or 0) - 1
    valid = c is not None and lnb == c and n <= NMAX
    if not valid:
        return lay.ERR if o == 0 else None
    nb = 1 + (n + 8) // 64
    E = BLK * nb
    # the guard: every token since the go is one the tool forced (the latest non-byte is the go, or a <|sha_ans|>
    # at e + 1 + E): a call another tool quotes is followed by that tool's non-byte tokens, and the tool stays silent
    if lnb_p != e and not (lnb_p == e + 1 + E and toks[lnb_p] == lay.ANS):
        return None
    at = lambda x: lay.byte(toks[min(max(x, 0), p)])
    word = lambda x: _word([at(x + y) for y in range(4)])
    if o == E:
        return lay.ANS
    if o == E + 33:
        return lay.DONE
    if E < o <= E + 32:
        d = o - E - 1
        i, y = d // 4, d % 4
        base = e + 1 + E - BLK + (12 * (3 - i) + 4 if i < 4 else 12 * (7 - i) + 8)
        w = (word(base) + word(base + 768)) & M32
        return lay.lo + ((w >> (8 * (3 - y))) & 255)
    if o > E:
        return None
    b, u = divmod(o, BLK)
    r, z = divmod(u, 12)
    rs = p + 1 - z                                      # the position of the row's first byte
    y = z % 4
    if r < 4:
        if z < 4:
            return lay.lo
        k = 4 - r
        if b == 0:
            w = IV[k - 1] if z < 8 else IV[3 + k]
        else:
            ss = rs + (4 if z < 8 else 8)
            w = (word(ss - BLK) + word(ss - 48)) & M32
        return lay.lo + ((w >> (8 * (3 - y))) & 255)
    t = r - 4
    if z < 4:
        if t < 16:
            i = 64 * b + 4 * t + z
            if i < n:
                return lay.lo + at(c + 1 + i)
            if i == n:
                return lay.lo + 0x80
            if b == nb - 1 and 4 * t + z == 62:
                return lay.lo + (((8 * n) >> 8) & 255)
            if b == nb - 1 and 4 * t + z == 63:
                return lay.lo + ((8 * n) & 255)
            return lay.lo
        w2, w7, w15, w16 = (word(rs - 12 * j) for j in (2, 7, 15, 16))
        s0 = rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3)
        s1 = rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10)
        w = (s1 + w7 + s0 + w16) & M32
        return lay.lo + ((w >> (8 * (3 - y))) & 255)
    a_, b_, c_, d_ = (word(rs - 12 * j + 4) for j in (1, 2, 3, 4))
    e_, f_, g_, h_ = (word(rs - 12 * j + 8) for j in (1, 2, 3, 4))
    W = word(rs)
    S1 = rotr(e_, 6) ^ rotr(e_, 11) ^ rotr(e_, 25)
    ch = (e_ & f_) ^ (~e_ & M32 & g_)
    t1 = (h_ + S1 + ch + K[t] + W) & M32
    S0 = rotr(a_, 2) ^ rotr(a_, 13) ^ rotr(a_, 22)
    mj = (a_ & b_) ^ (a_ & c_) ^ (b_ & c_)
    w = (t1 + S0 + mj) & M32 if z < 8 else (d_ + t1) & M32
    return lay.lo + ((w >> (8 * (3 - y))) & 255)


class Spec:
    """The spec fed one token at a time (tfs/tools.py's interface): feed(t) -> the forced token after t, or None."""

    def __init__(self, lay):
        self.lay, self.toks = lay, []
        self.e = self.c = None
        self.lnb = 0

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(int(t))
        if p > 0:                                       # position 0 (BOS) is never a marker (the net's latest heads)
            if t in lay.markers:
                self.e = p
            if t == lay.CALL:
                self.c = p
            if not lay.is_byte(t):
                self.lnb = p
        if self.e is None or self.toks[self.e] != lay.GO:
            return None
        return step(lay, self.toks, (self.e, self.c, self.lnb))


def forced(lay, toks):
    """The forced token after every position of toks (None: none)."""
    sp = Spec(lay)
    return [sp.feed(t) for t in toks]


def run(lay, toks):
    """toks followed by every forced token; returns (all tokens, the forced response)."""
    toks = list(toks)
    out = []
    while (t := step(lay, toks)) is not None:
        toks.append(t)
        out.append(t)
    return toks, out


def digest_of(lay, out):
    """The digest (hex) in a followed response, or None."""
    if lay.ANS not in out:
        return None
    i = out.index(lay.ANS)
    return bytes(lay.byte(t) for t in out[i + 1:i + 33]).hex()


def response_len(n):
    return BLK * (1 + (n + 8) // 64) + 34


def generate(net, lay, prompt):
    """The net alone, incrementally (its decoder): feed `prompt`, then every token the net forces until it is silent.
    Returns the forced tokens; the digest is digest_of(lay, them)."""
    dec = net.decoder()
    code, fire, _ = None, 0, None
    for t in prompt:
        code, fire, _ = dec.step(t)
    out = []
    while fire:
        t = net.decode_code(code)
        out.append(t)
        code, fire, _ = dec.step(t)
    return out


def digest_hex(net, lay, msg, prefix=(0,)):
    """SHA-256 of msg (bytes) computed by the net: the hex digest, the number of forced tokens."""
    out = generate(net, lay, [*prefix, *lay.call(msg)])
    return digest_of(lay, out), len(out)


def export(out_dir, lay, V, compiled=True):
    """Build and export the net (sha_tool_net.tern; compiled by default: the interpreter takes minutes)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = ROOT / "examples/wire/sha_tool_net.tern"
    with tempfile.TemporaryDirectory() as tmp:          # the executable goes there, not next to the source
        if compiled:
            cmd = [sys.executable, "-m", "tern.compiler", str(src), "-o", str(Path(tmp) / "sha_tool_net"), "--run",
                   "--", str(lay.lo), str(V), str(out_dir)]
        else:
            cmd = [sys.executable, "-m", "tern", str(src), str(lay.lo), str(V), str(out_dir)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return r.stdout


def net_of(d, lay, V):
    """The exported net (tfs/circuit.py), with bignum's preallocated decoder."""
    from . import bignum as BG
    from . import circuit as CI
    net = CI.Circuit(d, features(lay), V)
    net.decoder = lambda: BG.fast_decoder(net)
    return net


# ---- in a merged model (tfs/tools.py KINDS["sha"], docs/wire_sha256.md "Calling it from a model") ----------------

class ShaTool:
    """The tool in a toolset: right after the filesystem in priority (a quoted call is the copier's: the arbiter, and
    the net's own guard after the copy). Its answer span for the echo is the digest (tfs/tools.py SPANS["sha"])."""
    kind, priority, dirname = "sha", 0.5, "sha"
    S = S

    @staticmethod
    def size(**_):
        return S

    def __init__(self, lo, V, **_):
        self.lo, self.V = lo, V
        self.lay = Layout(lo)
        self.net = None

    def config(self):
        return {}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return list(self.lay.reserved())

    def export(self, d):
        return export(d, self.lay, self.V)

    def load(self, d):
        self.net = net_of(d, self.lay, self.V)
        return self.net

    def spec(self):
        return Spec(self.lay)


def layout_of(tok):
    """The layout from a merged run's tokenizer (None without the tool)."""
    lo = tok.token_to_id("<|sha_00|>")
    return None if lo is None else Layout(lo)


def render(lay, ids, decode):
    """A reply for display: a response's rows (the bytes after <|sha_go|>) folded as '[N rows]', every other run of
    byte tokens as "ascii" when every byte is printable (a call's message, the question's) and it is not a digest
    (the 32 bytes after <|sha_ans|>, or any run of 32: an echoed digest), else as hex ('ba7816bf...').
    decode(list of ids) -> str: the tokenizer's, for every other token."""
    out, i, n = [], 0, len(ids)
    while i < n:
        t = ids[i]
        if t == lay.GO:                                 # the rows: working state, not shown
            j = i + 1
            while j < n and lay.is_byte(ids[j]):
                j += 1
            out.append(f"<|sha_go|> [{j - i - 1} rows]")
            i = j
            continue
        if lay.is_byte(t):
            j = i
            while j < n and lay.is_byte(ids[j]):
                j += 1
            bs = bytes(lay.byte(x) for x in ids[i:j])
            prev = ids[i - 1] if i else None
            digest = prev == lay.ANS or (len(bs) == 32 and prev != lay.CALL)
            out.append(f'"{bs.decode()}"' if not digest and all(32 <= b < 127 for b in bs) else bs.hex())
            i = j
            continue
        j = i
        while j < n and not lay.is_byte(ids[j]) and ids[j] != lay.GO:
            j += 1
        j = max(j, i + 1)
        out.append(decode(ids[i:j]).strip())
        i = j
    return " ".join(x for x in out if x)
