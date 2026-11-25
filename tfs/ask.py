"""The self-call tool (docs/tfs_ask.md): the model asks itself a question in a fresh conversation, and the answer is
copied back into its context. Its meaning (the spec the compiled net examples/wire/ask_net.tern is checked against),
the token layout, the net's token embedding, the net run with the runtime's paging, and the tools' entries for
tfs/tools.py. The runtime that runs the model on the question (budget, depth, sampling, the pager) is tfs/ask_rt.py.

Tokens, ids LO .. LO + 4 D + 6 (D: the depth limit, default 2):

    LO + 0 .. D       <|ask1|> .. <|ask{D+1}|>        the model writes these: a call to depth t
    LO + D + 1        <|ask_end|>                      the model writes it
    reserved (only forced, or written by the runtime):
                      <|ask_ans1|> .. <|ask_ans{D}|>   <|ask_done1|> .. <|ask_done{D}|>
                      <|ask_err|> <|ask_deep|>         forced by the net
                      <|ask_fail|> <|ask_cut|>         in an answer: the runtime refused / ran out, the reply was cut
                      <|ask_ctx1|> .. <|ask_ctx{D}|>   the first token of a depth-k conversation (after BOS)
                      <|ask_eot|>                      the terminator of a paged answer (never in a context)

    in a conversation of depth k (0 without a ctx token):
    <|ask{t}|> PROMPT <|ask_end|>  ->  <|ask_ans{t}|> ANSWER <|ask_done{t}|>    t = k + 1 <= D
                                   ->  <|ask_deep|>                              t = k + 1 = D + 1 (beyond the limit)
                                   ->  <|ask_err|>                               a wrong tag, PROMPT not 1..QMAX tokens,
                                                                                 no open call

The spec is positional, as the fetch tool's: at an <|ask_end|> the response's first token; while the latest
<|ask_ans{k+1}|> / <|ask_done{k+1}|> is the ans, at d, position p copies answer[p - d], and <|ask_done{k+1}|> at
p - d = len(answer). Inside that copy no call is answered (a copied <|ask_end|> is quoted). The answer is the
runtime's (paged into the copy head's virtual entries VB .. VB + len, then <|ask_eot|>), so the spec takes it from a
callback: `pages(prompt ids, depth) -> answer ids`, asked when <|ask_ans{t}|> follows a valid call.

The net comes in two parts with different priorities (tfs/tools.py's arbiter): `ask` (the call: last, so that a call
quoted by the filesystem is not run) and `ask_copy` (the copy: first, so that no tool runs on a copied answer and the
copy is exact whatever the parent's tools would say). `Spec(part=...)` is either part's meaning, `part=None` both.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import circuit as CI

I64 = np.int64
D_DEFAULT = 2
QMAX = 128                     # prompt tokens at most
VB = 16384                     # the answer's first virtual position
PMAX = 16383 - 1               # answer tokens at most (VB + PMAX + 1 < 32768: the copy head's digits)
NET = ROOT / "examples/wire/ask_net.tern"


def n_tokens(D=D_DEFAULT, quote=False):
    return 4 * D + 7 + int(bool(quote))


class Layout:
    """quote (docs/tfs_ask.md "Quoting"): the block gains <|ask_q|> (after <|ask_eot|>), and the copy part forces it in
    place of every token of another tool's block (ids >= v0 outside this block) in an answer, so that nothing in a
    copied answer is a call, an ack or a write of any tool (a filesystem write copied from a sub-conversation would
    otherwise count in the caller's filesystem). Off for layouts merged before it (tools.json without "quote")."""

    def __init__(self, lo, D=D_DEFAULT, quote=False, v0=None):
        assert 1 <= D <= 8, "the depth limit is 1..8"
        self.lo, self.D = lo, D
        self.quote = bool(quote)
        self.v0 = lo if v0 is None else v0
        self.S = n_tokens(D, quote)
        self.OPEN = {t: lo + t - 1 for t in range(1, D + 2)}             # tag -> id
        self.END = lo + D + 1
        self.ANS = {t: lo + D + 1 + t for t in range(1, D + 1)}
        self.DONE = {t: lo + 2 * D + 1 + t for t in range(1, D + 1)}
        self.ERR, self.DEEP, self.FAIL, self.CUT = (lo + 3 * D + 2 + i for i in range(4))
        self.CTX = {t: lo + 3 * D + 5 + t for t in range(1, D + 1)}
        self.EOT = lo + 4 * D + 6
        self.Q = lo + 4 * D + 7 if self.quote else None
        assert self.EOT == lo + 4 * D + 6 and lo + self.S - 1 == (self.Q or self.EOT)
        self.tag = {}
        for m in (self.OPEN, self.ANS, self.DONE, self.CTX):
            for t, i in m.items():
                self.tag[i] = t
        self.markers = set(self.OPEN.values()) | {self.END, self.ERR, self.DEEP} | set(self.ANS.values()) | \
            set(self.DONE.values())
        self.names = ([f"ask{t}" for t in range(1, D + 2)] + ["ask_end"] + [f"ask_ans{t}" for t in range(1, D + 1)] +
                      [f"ask_done{t}" for t in range(1, D + 1)] + ["ask_err", "ask_deep", "ask_fail", "ask_cut"] +
                      [f"ask_ctx{t}" for t in range(1, D + 1)] + ["ask_eot"] + (["ask_q"] if self.quote else []))

    def name(self, t):
        return f"<|{self.names[t - self.lo]}|>"

    def tokens(self):
        return [f"<|{n}|>" for n in self.names]

    def reserved(self):
        return range(self.END + 1, self.lo + self.S)

    def block(self, t):
        return self.lo <= t < self.lo + self.S

    def quoted(self, t):
        """Whether an answer's token is copied as <|ask_q|> (with quote: another tool's token)."""
        return self.quote and int(t) >= self.v0 and not self.block(int(t))

    def call(self, prompt, t=1):
        return [self.OPEN[t], *prompt, self.END]

    def head(self, depth):
        """The first tokens of a depth-`depth` conversation, before its first turn: BOS, then the depth's ctx token."""
        return [0] + ([self.CTX[depth]] if depth > 0 else [])


def call_prompt(lay, toks):
    """(prompt ids, tag) of the call that the <|ask_end|> at the end of toks closes (None if no call is open)."""
    e = len(toks) - 1
    for j in range(e - 1, -1, -1):
        if toks[j] in lay.markers:
            if toks[j] in lay.OPEN.values():
                return list(toks[j + 1:e]), lay.tag[toks[j]]
            return None
    return None


class Spec:
    """feed(t): the token at the next position; returns the token the tool forces after it, or None. pages(prompt,
    depth) -> the answer's ids (the runtime's), asked when <|ask_ans{t}|> follows a valid call. part: "call", "copy"
    (that part's forced tokens only) or None (both)."""

    def __init__(self, lay, pages=None, part=None):
        self.lay, self.part = lay, part
        self.pages = pages or (lambda prompt, depth: [lay.FAIL])
        self.toks = []
        self.k = 0                       # the conversation's depth: the tag of the latest ctx token
        self.mark = None                 # (position, token) of the latest marker
        self.ad = {}                     # tag -> (position, is ans) of the latest ans / done of that tag
        self.pending = None              # (prompt, tag) of a valid call whose ans comes next
        self.page = []
        self.asked = []                  # (prompt, depth) of every call answered, in order

    def copying(self):
        a = self.ad.get(self.k + 1)
        return a is not None and a[1]

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(t)
        if t in lay.CTX.values():
            self.k = lay.tag[t]
        want = self.k + 1
        if t in lay.ANS.values() or t in lay.DONE.values():
            self.ad[lay.tag[t]] = (p, t in lay.ANS.values())
            if t == lay.ANS.get(want) and self.pending is not None and p > 0 and self.toks[p - 1] == lay.END:
                self.page = list(self.pages(*self.pending))
                self.asked.append(self.pending)
        out = None
        if t in lay.markers:
            prev = self.mark
            self.mark = (p, t)
            self.pending = None
            if t == lay.END and not self.copying():
                out = lay.ERR
                if prev is not None and prev[1] in lay.OPEN.values() and lay.tag[prev[1]] == want and \
                        1 <= p - prev[0] - 1 <= QMAX:
                    if want <= lay.D:
                        out = lay.ANS[want]
                        self.pending = (list(self.toks[prev[0] + 1:p]), want)
                    else:
                        out = lay.DEEP
                return out if self.part in (None, "call") else None
        if self.copying() and self.part in (None, "copy"):
            o = p - self.ad[want][0]
            if o < len(self.page):
                return lay.Q if lay.quoted(self.page[o]) else self.page[o]
            if o == len(self.page):
                return lay.DONE[want]
        return None


def forced(lay, pages, toks, part=None):
    sp = Spec(lay, pages, part)
    return [sp.feed(t) for t in toks]


def virtual_page(lay, answer):
    """The copy head's entries for an answer: (position, token), then <|ask_eot|> as the terminator."""
    answer = [int(t) for t in answer]
    assert len(answer) <= PMAX, f"an answer holds at most {PMAX} tokens"
    assert lay.EOT not in answer, "<|ask_eot|> in an answer"
    return [(VB + i, t) for i, t in enumerate(answer)] + [(VB + len(answer), lay.EOT)]


def features(lay):
    """The net's token embedding for vocabulary V (ask_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), I64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        for tg, t in lay.OPEN.items():
            F[t, col["OPEN"]], F[t, col["OTAG"]] = 1, tg
        F[lay.END, col["AEND"]] = 1
        for tg, t in lay.CTX.items():
            F[t, col["CTX"]], F[t, col["CTAG"]] = 1, tg
        for tg, t in lay.ANS.items():
            F[t, col["ISANS"]] = 1
            F[t, col[f"AD{tg}"]] = 1
        for tg, t in lay.DONE.items():
            F[t, col[f"AD{tg}"]] = 1
        F[lay.EOT, col["TERM"]] = 1
        if "QUOTE" in col:
            for t in range(V):
                F[t, col["QUOTE"]] = int(lay.quoted(t))
        return F
    return table


def export(out_dir, lay, V, part):
    """Build and export one part of the net (runs ask_net.tern in the interpreter, a few seconds)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(NET), str(lay.lo), str(V), str(lay.D), part, str(out_dir),
                        str(int(lay.quote))],
                       capture_output=True, text=True, cwd=ROOT, timeout=600, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


class AskNet(CI.Circuit):
    """An exported part (tfs/circuit.py's runner). The copy part holds the runtime's answer: one at a time in the copy
    head's virtual entries, replaced by the next call's (`page(dec, entries)`); `forward(toks, pages=[(d, entries)])`
    gives each position the answer of its latest <|ask_ans|> (what the decoder had paged in by then)."""

    def __init__(self, d, lay, V):
        super().__init__(d, features(lay), V)
        self.lay = lay

    def page(self, dec, entries):
        dec.virtual = []
        dec.add_virtual(entries)

    def forward(self, toks, pages=None):
        if not pages:
            return super().forward(toks)
        T = len(toks)
        out = None
        starts = [d for d, _ in pages] + [T]
        segs = [(0, starts[0], None)] + [(starts[i], starts[i + 1], pages[i][1]) for i in range(len(pages))]
        for lo, hi, ent in segs:
            if lo >= hi:
                continue
            f = super().forward(toks, virtual=ent)
            if out is None:
                out = {k: (v.copy() if k != "exact" else {h: x.copy() for h, x in v.items()}) for k, v in f.items()}
                continue
            out["code"][lo:hi] = f["code"][lo:hi]
            for k in ("fire", "notfire"):
                out[k][lo:hi] = f[k][lo:hi]
            out["vals"][:, lo:hi] = f["vals"][:, lo:hi]
            for h in out["exact"]:
                out["exact"][h][lo:hi] = f["exact"][h][lo:hi]
        return out


class AskTool:
    """tfs/tools.py's entry for the call part: it owns the token block. Last in priority (after every other tool): a
    call inside a stored file, read back, is quoted by the filesystem and not run. Its companion `ask_copy` (the copy
    part, no tokens of its own) is added with it by Toolset.plan."""
    kind, priority, dirname = "ask", 7, "ask"
    part = "call"
    companions = ("ask_copy", "ask_mask")

    @staticmethod
    def size(depth=D_DEFAULT, quote=False, **_):
        return n_tokens(depth, quote)

    def __init__(self, lo, V, depth=D_DEFAULT, quote=False, v0=None, **_):
        self.lo, self.V = lo, V
        self.lay = Layout(lo, depth, quote, v0)
        self.S = self.lay.S
        self.net = None
        self.pages = lambda prompt, depth: [self.lay.FAIL]      # the spec's answers: the runtime sets them

    def config(self):
        return {"depth": self.lay.D, **({"quote": True} if self.lay.quote else {})}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return export(d, self.lay, self.V, self.part)

    def load(self, d):
        self.net = AskNet(d, self.lay, self.V)
        return self.net

    def spec(self):
        return Spec(self.lay, lambda prompt, depth: self.pages(prompt, depth), self.part)


class AskCopyTool(AskTool):
    """The copy part: the ask block's layout (lo is the block's), no tokens of its own; first in priority (before the
    filesystem), so nothing runs on a copied answer."""
    kind, priority, dirname = "ask_copy", -1, "ask_copy"
    part = "copy"
    companions = ()

    @staticmethod
    def size(**_):
        return 0

    def __init__(self, lo, V, depth=D_DEFAULT, quote=False, v0=None, **_):
        super().__init__(lo, V, depth, quote, v0)
        self.S = 0

    def tokens(self):
        return []

    def reserved(self):
        return []


class AskMaskTool(AskCopyTool):
    """The mask part (tfs/tools.py's masking mode, docs/tfs_json.md): in a depth-k conversation every opener but
    <|ask{k+1}|> is denied (B nb lower), so the model writes only its own depth's call; no tokens of its own, never
    fires. Its classes: 0 (every other token, never denied) and t for <|ask{t}|>."""
    kind, priority, dirname, mode = "ask_mask", 8, "ask_mask", "mask"
    part = "mask"

    def load(self, d):
        from .tools import MaskCircuit
        self.net = MaskCircuit(d, features(self.lay), self.V)
        return self.net

    def classes(self):
        Mk = np.zeros((self.V, self.lay.D + 2), I64)
        Mk[:, 0] = 1
        for t, i in self.lay.OPEN.items():
            Mk[i, 0], Mk[i, t] = 0, 1
        return Mk

    def mask_spec(self):
        return MaskSpec(self.lay)


class MaskSpec:
    """The mask part's meaning: feed(t) -> the classes allowed at the next position ({0, k + 1})."""

    def __init__(self, lay):
        self.lay, self.k = lay, 0

    def feed(self, t):
        if t in self.lay.CTX.values():
            self.k = self.lay.tag[t]
        return {0, self.k + 1}


def session(lay, pages, rng, n_calls=6, vocab=range(1, 20), depth=0, follow=True):
    """A random transcript of a depth-`depth` conversation: ordinary tokens and calls, most of them valid, some with a
    wrong tag, an empty or too long prompt, a stray <|ask_end|> or opener, the deep call; every forced token followed.
    pages(prompt, tag) gives answers, some of which hold calls of their own (copied, not run). Returns (tokens,
    [(position of <|ask_ans|>, prompt, tag)])."""
    vocab = list(vocab)
    sp = Spec(lay, pages)
    toks, nxt, calls = [], None, []

    def emit(t):
        nonlocal nxt
        n = len(sp.asked)
        toks.append(t)
        nxt = sp.feed(t)
        if len(sp.asked) > n:            # a call answered here (not a copied <|ask_ans|> inside an answer)
            calls.append((len(toks) - 1, *sp.asked[-1]))

    def put(ts):
        for t in ts:
            while follow and nxt is not None:
                emit(nxt)
            emit(t)

    put(lay.head(depth))
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(vocab, int(rng.integers(0, 3)))])
        prompt = [int(x) for x in rng.choice(vocab, int(rng.integers(1, 6)))]
        call = lay.call(prompt, depth + 1)
        r = rng.random()
        if r < 0.1:
            call = lay.call(prompt, 1 + int(rng.integers(lay.D + 1)))          # a random tag (often wrong)
        elif r < 0.15:
            call = [lay.OPEN[depth + 1], lay.END]
        elif r < 0.2:
            call = lay.call([int(x) for x in rng.choice(vocab, QMAX + 1)], depth + 1)
        elif r < 0.25:
            call = [lay.END]
        elif r < 0.3:
            call = [lay.OPEN[depth + 1]] + call
        put(call)
    put([int(x) for x in rng.choice(vocab, 2)])
    while follow and nxt is not None:
        emit(nxt)
    return toks, calls
