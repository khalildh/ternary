"""The agent messaging protocol (docs/tfs_msg.md, docs/ttl_spec.md): a token-native wire format that merged models
speak, so that agents (each a merged model with its own runtime, files and allowlist) message each other directly. Its
meaning (the spec the compiled net examples/wire/msg_net.tern is checked against), the token layout, the net's token
embedding, the net run with the runtime's paging, and the tools' entries for tfs/tools.py. The runtime (delivery,
signatures, budgets, the log, the peer's side) is tfs/msg_rt.py.

Tokens, ids LO .. LO + S - 1 with S = P + D + 19 + R (P agent ids, 8 by default; D the depth limit, 2 by default; R = 8
reason tokens in layout 2, none in layout 1, the layout merged before reasons):

    LO + 0, 1               <|msg|> <|msg_end|>                         the model writes these
    LO + 2 .. P + 1         <|agent_0|> .. <|agent_{P-1}|>              TO (and FROM in a received conversation's head)
    LO + P + 2 .. P + 5     <|msg_ask|> <|msg_put|> <|msg_get|> <|msg_list|>      KIND
    LO + P + 6              <|msg_text|>                                put's separator
    reserved (only forced, or written by the runtime):
    LO + P + 7 ..           <|msg_ans|> <|msg_done|> <|msg_err|> <|msg_deny|> <|msg_deep|> <|msg_q|>     the net
                            <|msg_ack|> <|msg_fail|> <|msg_cut|> <|msg_none|> <|msg_sep|>   the runtime, in a page
                            <|msg_ctx1|> .. <|msg_ctx{D}|>              a received conversation's first token after BOS
                            <|msg_eot|>                                 the terminator of a paged reply (never in a
                                                                        context)
    layout 2, appended (the older ids unchanged):
    LO + P + D + 19 ..      <|msg_r_peer|> <|msg_r_refused|> <|msg_r_budget|> <|msg_r_timeout|> <|msg_r_sig|>
                            <|msg_r_missing|> <|msg_r_deep|> <|msg_r_error|>    the runtime: a failed page's reason,
                                                                        <|msg_fail|> REASON (header tokens: not quoted)

    in a conversation of depth k (0 without a ctx token):
    <|msg|> TO KIND BODY <|msg_end|>  ->  <|msg_ans|> quote(PAGE) <|msg_done|>   well framed, TO allowed, k < D
                                      ->  <|msg_deep|>                          ... k = D
                                      ->  <|msg_deny|>                          well framed, TO not allowed
                                      ->  <|msg_err|>                           malformed, no open message

    BODY: ask 1..QMAX tokens; get 1..PMAX; list empty; put PATH <|msg_text|> TEXT (PATH 1..PUT_PMAX, TEXT 0..QMAX); no
    <|msg_text|> but put's. PUT_PMAX = PMAX - 1 in layout 2 (the receiver's store prefixes the sender's name, one token:
    "SENDER 's PATH" must fit the filesystem's 8), PMAX in layout 1.

quote(t) = <|msg_q|> for every id >= V0 (every tool's block, this one's included) and the base vocabulary's chat
template ids, except the header tokens (ack, fail, cut, none, sep, the reasons): an incoming page holds no call, ack or
write of any tool. The spec is positional, as the fetch and self-call tools': at <|msg_end|> the response's first token;
while the latest <|msg_ans|> / <|msg_done|> is the ans, at a, position p is forced to quote(page[p - a]), and
<|msg_done|> at p - a = len(page). The page comes from a callback `pages(to, kind, body) -> ids` (the runtime's), asked
when <|msg_ans|> follows a valid, allowed message.

The net has three parts, as the self-call tool's: `msg` (the call: last in priority), `msg_copy` (the quoted copy:
first), `msg_mask` (a masking part: agents off the allowlist are denied everywhere, allowed ones everywhere but in the
TO slot).
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import ask as AK

I64 = np.int64
P_DEFAULT = 8
D_DEFAULT = 2
QMAX = 128                     # an ask's body / a put's text: tokens at most
PMAX = 8                       # a path: tokens at most
VB = AK.VB                     # the page's first virtual position
PAGEMAX = 16383 - 1            # page tokens at most
NET = ROOT / "examples/wire/msg_net.tern"
KINDS = ("ask", "put", "get", "list")
LAYOUT = 2                     # the current block layout (1: before the reason tokens)
NS_MAX = 1                     # layout 2: tokens of a put's namespace (the sender's name) the store prefixes
# A failed page's reason (layout 2): <|msg_fail|> <|msg_r_X|>. The spec's error codes (docs/ttl_spec.md §2.4) map onto
# these eight; the model reads the reason and says it ("kim 's agent refused .", "i am out of budget .").
REASONS = ("peer", "refused", "budget", "timeout", "sig", "missing", "deep", "error")
REASON_OF = {
    "peer_unknown": "peer", "not_addressed": "peer", "version_unsupported": "peer",
    "sender_not_accepted": "refused", "kind_not_accepted": "refused", "bad_body": "refused", "limits": "refused",
    "budget_exhausted": "budget", "serving_budget_exhausted": "budget", "rate_limited": "budget",
    "timeout": "timeout", "stale": "timeout",
    "bad_signature": "sig", "bad_reply": "sig", "replayed": "sig",
    "not_found_store": "missing",
    "depth_exceeded": "deep",
    "internal": "error",
}


def canonical(v):
    """RFC 8785 (JCS) serialization, as bytes, for the JSON this protocol uses: objects, arrays, strings, booleans,
    null and integers with |n| < 2^53 (no floats: JCS's number rules beyond integers are never needed). Keys sorted by
    their UTF-16 code units; strings as ECMAScript's JSON.stringify writes them (only '"', backslash and the control
    characters escaped, as \\uXXXX lowercase but the short forms), which is Python's json.dumps(ensure_ascii=False)
    for a str."""
    def enc(x):
        if x is None:
            return "null"
        if x is True:
            return "true"
        if x is False:
            return "false"
        if isinstance(x, int):
            if abs(x) >= 2 ** 53:
                raise ValueError(f"an integer beyond 2^53 in canonical JSON: {x}")
            return str(int(x))
        if isinstance(x, str):
            return json.dumps(x, ensure_ascii=False)
        if isinstance(x, (list, tuple)):
            return "[" + ",".join(enc(y) for y in x) + "]"
        if isinstance(x, dict):
            for k in x:
                if not isinstance(k, str):
                    raise TypeError(f"a non-string key in canonical JSON: {k!r}")
            ks = sorted(x, key=lambda k: k.encode("utf-16-be"))
            return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + enc(x[k]) for k in ks) + "}"
        if isinstance(x, np.integer):
            return enc(int(x))
        raise TypeError(f"not canonical JSON (floats are not used): {type(x).__name__}")
    return enc(v).encode("utf-8")


def n_tokens(P=P_DEFAULT, D=D_DEFAULT, layout=LAYOUT):
    return P + D + 19 + (len(REASONS) if layout >= 2 else 0)


class Layout:
    def __init__(self, lo, P=P_DEFAULT, D=D_DEFAULT, v0=None, specials=(0, 1, 2, 3, 4), layout=LAYOUT):
        assert 1 <= P <= 32 and 1 <= D <= 8 and layout in (1, 2)
        self.lo, self.P, self.D, self.layout = lo, P, D, int(layout)
        self.v0 = lo if v0 is None else v0
        self.specials = [int(x) for x in specials]
        self.S = n_tokens(P, D, layout)
        self.put_pmax = PMAX - NS_MAX if layout >= 2 else PMAX
        self.OPEN, self.END = lo, lo + 1
        self.AGENT = {j: lo + 2 + j for j in range(P)}
        self.KIND = {k: lo + P + 2 + i for i, k in enumerate(KINDS)}
        self.TEXT = lo + P + 6
        (self.ANS, self.DONE, self.ERR, self.DENY, self.DEEP, self.Q, self.ACK, self.FAIL, self.CUT, self.NONE,
         self.SEP) = range(lo + P + 7, lo + P + 18)
        self.CTX = {t: lo + P + 17 + t for t in range(1, D + 1)}
        self.EOT = lo + P + D + 18
        self.REASON = {r: lo + P + D + 19 + i for i, r in enumerate(REASONS)} if layout >= 2 else {}
        assert (max(self.REASON.values()) if self.REASON else self.EOT) == lo + self.S - 1
        self.agent_of = {i: j for j, i in self.AGENT.items()}
        self.kind_of = {i: k for k, i in self.KIND.items()}
        self.tag = {i: t for t, i in self.CTX.items()}
        self.reason_of = {i: r for r, i in self.REASON.items()}
        self.markers = {self.OPEN, self.END, self.ANS, self.DONE, self.ERR, self.DENY, self.DEEP}
        self.header = {self.ACK, self.FAIL, self.CUT, self.NONE, self.SEP, *self.REASON.values()}
        self.held = None                # the echo's <|result_held|> (port mode, docs/ttl_port.md): set_held
        self.names = (["msg", "msg_end"] + [f"agent_{j}" for j in range(P)] + [f"msg_{k}" for k in KINDS] +
                      ["msg_text", "msg_ans", "msg_done", "msg_err", "msg_deny", "msg_deep", "msg_q", "msg_ack",
                       "msg_fail", "msg_cut", "msg_none", "msg_sep"] + [f"msg_ctx{t}" for t in range(1, D + 1)] +
                      ["msg_eot"] + [f"msg_r_{r}" for r in self.REASON])
        assert len(self.names) == self.S

    def set_held(self, h):
        """The echo's <|result_held|> id (docs/ttl_port.md): a header token of the receiving runtime's (the port-mode
        arrival page), so the copy leaves it unquoted, and content() quotes it in a peer's reply like every header."""
        if self.held is not None:
            self.header.discard(self.held)
        self.held = None if h is None else int(h)
        if self.held is not None:
            self.header.add(self.held)

    def name(self, t):
        return f"<|{self.names[t - self.lo]}|>" if self.block(t) else str(t)

    def tokens(self):
        return [f"<|{n}|>" for n in self.names]

    def reserved(self):
        return range(self.ANS, self.lo + self.S)

    def block(self, t):
        return self.lo <= t < self.lo + self.S

    def quoted(self, t):
        """Whether a page token reaches the context as <|msg_q|> (the net's QUOTE flag)."""
        t = int(t)
        return (t >= self.v0 and t not in self.header and t != self.EOT) or t in self.specials

    def quote(self, page):
        return [self.Q if self.quoted(t) else int(t) for t in page]

    def content(self, ids, kind="ask"):
        """A reply's ids as a page's CONTENT (the runtime's side of the quoting): every header token a peer's reply may
        hold (its own pages' acks, fails, reasons, cuts; a none or sep) becomes <|msg_q|>, so that the only header
        tokens in a page are the ones the receiving runtime put there itself. A get's <|msg_none|> and a list's
        <|msg_sep|> come from the reply's structured fields (`found`, `items`: docs/ttl_spec.md §2.12), never from
        its ids. The net quotes every other tool token itself. (`kind` is unused; kept for callers.)"""
        return [self.Q if int(t) in self.header else int(t) for t in ids]

    def fail(self, code=None):
        """A failed page: <|msg_fail|>, then (layout 2) the reason token of the error code (docs/ttl_spec.md §2.4)."""
        if not self.REASON:
            return [self.FAIL]
        return [self.FAIL, self.REASON[REASON_OF.get(code, "error")]]

    def descriptor(self):
        """The block descriptor (docs/ttl_spec.md §2.1): what a verifier needs to rebuild this block's quoting."""
        d = {"ttl": "0.1", "layout": self.layout, "lo": self.lo, "P": self.P, "D": self.D, "v0": self.v0,
             "specials": list(self.specials), "qmax": QMAX, "pmax": PMAX, "put_pmax": self.put_pmax,
             "pagemax": PAGEMAX, "names": list(self.names)}
        return {**d, "held": self.held} if self.held is not None else d

    def block_id(self):
        return hashlib.sha256(canonical(self.descriptor())).hexdigest()

    def call(self, to, kind, body=(), text=None):
        """The message tokens: <|msg|> <|agent_to|> <|msg_kind|> BODY [<|msg_text|> TEXT] <|msg_end|>."""
        out = [self.OPEN, self.AGENT[to], self.KIND[kind], *body]
        if text is not None:
            out += [self.TEXT, *text]
        return out + [self.END]

    def head(self, depth, sender=None):
        """The first tokens of a received conversation at depth `depth` (BOS, its ctx token, the sender's agent token);
        [BOS] for the user's own conversation."""
        if depth == 0:
            return [0]
        return [0, self.CTX[depth]] + ([self.AGENT[sender]] if sender is not None else [])


def framed(lay, toks, c, p):
    """(to index, kind, body) of the message whose opener is at c and whose <|msg_end|> is at p if it is well framed
    (the net's rule), else None. body: the ids between KIND and END (put: PATH <|msg_text|> TEXT)."""
    if c + 2 >= p:
        return None
    to, kd = toks[c + 1], toks[c + 2]
    if to not in lay.agent_of or kd not in lay.kind_of:
        return None
    L = p - c - 3
    ss = [j for j in range(c + 1, p) if toks[j] == lay.TEXT]
    has_text = bool(ss)
    k = lay.kind_of[kd]
    if k == "ask":
        ok = not has_text and 1 <= L <= QMAX
    elif k == "get":
        ok = not has_text and 1 <= L <= PMAX
    elif k == "list":
        ok = not has_text and L == 0
    else:
        ok = has_text and 1 <= ss[-1] - c - 3 <= lay.put_pmax and 0 <= p - ss[-1] - 1 <= QMAX
    return (lay.agent_of[to], k, list(toks[c + 3:p])) if ok else None


def split_put(lay, body):
    """(path, text) of a put's body (at its latest <|msg_text|>)."""
    s = max(i for i, t in enumerate(body) if t == lay.TEXT)
    return list(body[:s]), list(body[s + 1:])


def call_fields(lay, toks):
    """(to, kind, body) of the message that the <|msg_end|> at the end of toks closes (None if none is open or it is
    malformed)."""
    e = len(toks) - 1
    for j in range(e - 1, -1, -1):
        if toks[j] in lay.markers:
            return framed(lay, toks, j, e) if toks[j] == lay.OPEN else None
    return None


class Spec:
    """feed(t): the token at the next position; returns the token the tool forces after it, or None. allow: the
    allowed agent indices (compiled into the net); pages(to, kind, body) -> the page's ids (the runtime's), asked when
    <|msg_ans|> follows an allowed message; part: "call", "copy" or None (both)."""

    def __init__(self, lay, allow=(), pages=None, part=None):
        self.lay, self.part = lay, part
        self.allow = {int(j) for j in allow}
        self.pages = pages or (lambda to, kind, body: lay.fail("internal"))
        self.toks = []
        self.k = 0
        self.mark = None
        self.ad = None                   # (position, is ans) of the latest ans / done
        self.pending = None
        self.page = []
        self.asked = []

    def copying(self):
        return self.ad is not None and self.ad[1]

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(t)
        if t in lay.tag:
            self.k = lay.tag[t]
        if t in (lay.ANS, lay.DONE):
            self.ad = (p, t == lay.ANS)
            if t == lay.ANS and self.pending is not None and p > 0 and self.toks[p - 1] == lay.END:
                self.page = list(self.pages(*self.pending))
                self.asked.append(self.pending)
        if t in lay.markers:
            prev = self.mark
            self.mark = (p, t)
            self.pending = None
            if t == lay.END and not self.copying():
                out = lay.ERR
                f = framed(lay, self.toks, prev[0], p) if prev is not None and prev[1] == lay.OPEN else None
                if f is not None:
                    if f[0] not in self.allow:
                        out = lay.DENY
                    elif self.k == lay.D:
                        out = lay.DEEP
                    else:
                        out = lay.ANS
                        self.pending = f
                return out if self.part in (None, "call") else None
        if self.copying() and self.part in (None, "copy"):
            o = p - self.ad[0]
            if o < len(self.page):
                return lay.Q if lay.quoted(self.page[o]) else int(self.page[o])
            if o == len(self.page):
                return lay.DONE
        return None


def forced(lay, allow, pages, toks, part=None):
    sp = Spec(lay, allow, pages, part)
    return [sp.feed(t) for t in toks]


def virtual_page(lay, page):
    """The copy head's entries for a page: (position, token), then <|msg_eot|> as the terminator."""
    page = [int(t) for t in page]
    assert len(page) <= PAGEMAX, f"a page holds at most {PAGEMAX} tokens"
    assert lay.EOT not in page, "<|msg_eot|> in a page"
    return [(VB + i, t) for i, t in enumerate(page)] + [(VB + len(page), lay.EOT)]


def features(lay):
    """The net's token embedding for vocabulary V (msg_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), I64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        F[lay.OPEN, col["OPEN"]] = 1
        F[lay.END, col["END"]] = 1
        for j, t in lay.AGENT.items():
            F[t, col["AGENT"]], F[t, col["AIDX"]] = 1, j + 1
        for i, k in enumerate(KINDS):
            F[lay.KIND[k], col["KIND"]], F[lay.KIND[k], col["KIDX"]] = 1, i + 1
        F[lay.TEXT, col["TEXT"]] = 1
        for tg, t in lay.CTX.items():
            F[t, col["CTX"]], F[t, col["CTAG"]] = 1, tg
        F[lay.ANS, col["ISAD"]] = F[lay.DONE, col["ISAD"]] = 1
        F[lay.ANS, col["ISANS"]] = 1
        for t in range(V):
            if lay.quoted(t):
                F[t, col["QUOTE"]] = 1
        F[lay.EOT, col["TERM"]] = 1
        return F
    return table


def allow_arg(allow):
    return ",".join(str(int(j)) for j in sorted(set(allow))) or "-"


def export(out_dir, lay, V, allow, part):
    """Build and export one part of the net (runs msg_net.tern in the interpreter, a few seconds)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(NET), str(lay.lo), str(V), str(lay.P), str(lay.D),
                        allow_arg(allow), part, str(out_dir), str(lay.layout)],
                       capture_output=True, text=True, cwd=ROOT, timeout=600, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    (out_dir / "allow.txt").write_text(allow_arg(allow) + "\n")
    return r.stdout


class MsgNet(AK.AskNet):
    """An exported part: tfs/circuit.py's runner, one page at a time in the copy head (the self-call tool's runner:
    `page(dec, entries)`, `forward(toks, pages=[(position of <|msg_ans|>, entries)])`)."""

    def __init__(self, d, lay, V):
        AK.CI.Circuit.__init__(self, d, features(lay), V)
        self.lay = lay
        p = Path(d) / "allow.txt"
        self.allow = [] if not p.exists() or p.read_text().strip() == "-" else \
            [int(x) for x in p.read_text().split(",")]


class MsgTool:
    """tfs/tools.py's entry for the call part: it owns the token block. Last in priority (a message inside a stored
    file, read back, is quoted by the filesystem and not sent). Its companions `msg_copy` and `msg_mask` have no tokens
    of their own (Toolset.plan adds them). Config: agents P, depth D, `me` (this agent's index, or None), `allow` (the
    agent indices it may message: compiled into the net; none by default, so every message is denied), specials (the
    base vocabulary's chat-template ids, quoted in a page)."""
    kind, priority, dirname = "msg", 9, "msg"
    part = "call"
    companions = ("msg_copy", "msg_mask")

    @staticmethod
    def size(agents=P_DEFAULT, depth=D_DEFAULT, layout=1, **_):
        return n_tokens(agents, depth, layout)

    def __init__(self, lo, V, agents=P_DEFAULT, depth=D_DEFAULT, me=None, allow=(), specials=(0, 1, 2, 3, 4), v0=None,
                 layout=1, **_):
        self.lo, self.V = lo, V
        self.lay = Layout(lo, agents, depth, v0, specials, layout)
        self.S = self.lay.S
        self.me = me
        self.allow = sorted({int(j) for j in (allow or ())})
        self.net = None
        self.pages = lambda to, kind, body: self.lay.fail("internal")      # the spec's pages: the runtime's

    def bind(self, ts):
        """The toolset (Toolset calls it): with a port-capable echo (<|result_held|>), that token is a header token of
        this block's pages (docs/ttl_port.md), so the copy's QUOTE flags are rebuilt."""
        ec = ts.get("echo")
        h = getattr(ec.lay, "HELD", None) if ec is not None else None
        if h != self.lay.held:
            self.lay.set_held(h)
            if self.net is not None:
                self.net.ftable = np.asarray(features(self.lay)(self.net.fnames, self.V), I64)

    def config(self):
        return {"agents": self.lay.P, "depth": self.lay.D, "me": self.me, "allow": self.allow,
                "specials": self.lay.specials, **({"layout": self.lay.layout} if self.lay.layout >= 2 else {})}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return export(d, self.lay, self.V, self.allow, self.part)

    def load(self, d):
        self.net = MsgNet(d, self.lay, self.V)
        if self.part != "copy" and self.net.allow != self.allow:
            raise ValueError(f"{d}: the net allows {self.net.allow}, tools.json {self.allow}")
        return self.net

    def spec(self):
        return Spec(self.lay, self.allow, lambda to, kind, body: self.pages(to, kind, body), self.part)


class MsgCopyTool(MsgTool):
    """The copy part: the block's layout, no tokens of its own; first in priority, so nothing runs on a page."""
    kind, priority, dirname = "msg_copy", -2, "msg_copy"
    part = "copy"
    companions = ()

    @staticmethod
    def size(**_):
        return 0

    def __init__(self, lo, V, **kw):
        super().__init__(lo, V, **kw)
        self.S = 0

    def tokens(self):
        return []

    def reserved(self):
        return []


class MsgMaskTool(MsgCopyTool):
    """The mask part (tfs/tools.py's masking mode): classes 0 (every other token, never denied), 1 (the allowed
    agents: denied except in the TO slot), 2 (every other agent token: always denied)."""
    kind, priority, dirname, mode = "msg_mask", 10, "msg_mask", "mask"
    part = "mask"

    def load(self, d):
        from .tools import MaskCircuit
        self.net = MaskCircuit(d, features(self.lay), self.V)
        p = Path(d) / "allow.txt"
        got = [] if not p.exists() or p.read_text().strip() == "-" else [int(x) for x in p.read_text().split(",")]
        if got != self.allow:
            raise ValueError(f"{d}: the mask allows {got}, tools.json {self.allow}")
        return self.net

    def classes(self):
        Mk = np.zeros((self.V, 3), I64)
        Mk[:, 0] = 1
        for j, i in self.lay.AGENT.items():
            Mk[i, 0] = 0
            Mk[i, 1 if j in self.allow else 2] = 1
        return Mk

    def mask_spec(self):
        return MaskSpec(self.lay)


class MaskSpec:
    """The mask part's meaning: feed(t) -> the classes allowed at the next position."""

    def __init__(self, lay):
        self.lay = lay

    def feed(self, t):
        return {0, 1} if t == self.lay.OPEN else {0}


def session(lay, allow, pages, rng, n_calls=6, vocab=range(5, 20), depth=0, follow=True, sender=None):
    """A random transcript of a depth-`depth` conversation: ordinary tokens and messages of every kind, most well
    framed and to allowed agents, some malformed (a wrong field, an empty or too long body, a misplaced or missing
    <|msg_text|>, a stray <|msg_end|> or opener, a marker inside), some to agents off the allowlist; every forced token
    followed. pages(to, kind, body) gives pages, some holding other tools' tokens and messages (quoted in the copy).
    Returns (tokens, [(position of <|msg_ans|>, to, kind, body)])."""
    vocab = list(vocab)
    sp = Spec(lay, allow, pages)
    toks, nxt, calls = [], None, []
    allow = sorted(allow)

    def emit(t):
        nonlocal nxt
        n = len(sp.asked)
        toks.append(t)
        nxt = sp.feed(t)
        if len(sp.asked) > n:
            calls.append((len(toks) - 1, *sp.asked[-1]))

    def put(ts):
        for t in ts:
            while follow and nxt is not None:
                emit(nxt)
            emit(t)

    def words(a, b):
        return [int(x) for x in rng.choice(vocab, int(rng.integers(a, b)))]

    put(lay.head(depth, sender))
    for _ in range(n_calls):
        put(words(0, 3))
        to = int(rng.choice(allow)) if allow and rng.random() < 0.8 else int(rng.integers(lay.P))
        kind = KINDS[int(rng.integers(4))]
        body, text = {"ask": (words(1, 6), None), "get": (words(1, 4), None), "list": ([], None),
                      "put": (words(1, 4), words(0, 4))}[kind]
        call = lay.call(to, kind, body, text)
        r = rng.random()
        if r < 0.05:
            call = [lay.OPEN, lay.AGENT[to], lay.END]                      # no kind
        elif r < 0.1:
            call = [lay.OPEN, *words(1, 3), lay.END]                        # no fields
        elif r < 0.14:
            call = lay.call(to, "ask", [int(x) for x in rng.choice(vocab, QMAX + 1)])
        elif r < 0.18:
            call = lay.call(to, "get", words(PMAX + 1, PMAX + 3))
        elif r < 0.22:
            call = lay.call(to, "list", words(1, 3))
        elif r < 0.26:
            call = lay.call(to, "ask", words(1, 3), words(0, 2))            # a text separator in an ask
        elif r < 0.3:
            call = [lay.OPEN, lay.AGENT[to], lay.KIND["put"], *words(1, 3), lay.END]   # put without text
        elif r < 0.33:
            call = [lay.END]
        elif r < 0.36:
            call = [lay.OPEN] + call
        elif r < 0.39:
            call = [lay.OPEN, lay.AGENT[to], lay.KIND["ask"], lay.ERR, *words(1, 2), lay.END]
        put(call)
    put(words(2, 3))
    while follow and nxt is not None:
        emit(nxt)
    return toks, calls


def hostile_page(lay, rng, others=(), vocab=range(5, 20)):
    """A page whose content holds every kind of token that must not act in the receiver: other tools' calls and acks
    (`others`: ids >= V0 of other blocks), messages, ans / done / ctx tokens, chat-template tokens; with the header."""
    pool = list(others) + [lay.OPEN, lay.END, lay.ANS, lay.DONE, lay.ERR, lay.DEEP, lay.Q, *lay.AGENT.values(),
                           *lay.KIND.values(), lay.TEXT, *lay.CTX.values(), *lay.specials]
    body = []
    for _ in range(int(rng.integers(2, 10))):
        body.append(int(rng.choice(pool)) if rng.random() < 0.5 else int(rng.choice(list(vocab))))
    return [lay.ACK, *body] + ([lay.CUT] if rng.random() < 0.2 else [])
