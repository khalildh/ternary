"""The echo tool (docs/tfs_echo.md): the model writes one token, <|result|>, and a compiled net forces an exact copy of
the latest tool result's answer span, then <|result_end|>, so the model never retypes a tool's output. Its meaning
(the spec the net examples/wire/echo_net.tern is checked against), the token layout, the span declarations gathered
from a toolset, the net's token embedding, the tools' entry for tfs/tools.py, and helpers for the SFT drivers.

Tokens, ids LO .. LO + 2 (after every other block):

    LO + 0    <|result|>          the model writes it
    LO + 1    <|result_end|>      reserved: only forced
    LO + 2    <|result_none|>     reserved: only forced
    LO + 3    <|result_held|>     (port-capable merges, docs/ttl_port.md) reserved: a reply held at an in-forward
                                  port, not in the context; the arrival marker messaging's copy forces in port mode

    <|result|>  ->  SPAN <|result_end|>      the latest tool result's answer span, copied as it is in the context
                ->  <|result_none|>          no result yet, the latest result has no declared span (an error, an
                                             ack, a list, a tool that declares none), or its span holds a <|result|>

The latest result is the latest *result marker*: every forcing tool's reserved tokens except the span opens, plus the
span closes. If it is a close of a declared span (tfs/tools.py `Span`), the span is the tokens strictly between it and
the latest open of the same span group before it, unless a break of that group came after the open (then the close
ended something else: the filesystem's list ends with <|fs_done|> too); a leading token in the group's `lead` set is
skipped (a messaging page's <|msg_ack|>). A tool without a declared span: its reserved tokens are result markers, so
after its output the echo forces <|result_none|> (never an older tool's span).

Quoting is never undone: the copy is the context's tokens (a stored file's calls stay as the filesystem copied them,
<|ask_q|> / <|msg_q|> placeholders stay placeholders), and the echo is first in priority (no tool fires on echoed
text). A <|result|> inside a quoting group's open span (a file read back, an answer or page being copied) is not live:
the echo is silent there. A span that holds a <|result|> is refused, so an echo never contains a live <|result|>.

Port groups (docs/ttl_port.md): a declared span of a group with `port` whose first token is <|result_held|> is held at
an in-forward port (tfs/io_ops.py `echo_port`): the echo copies the held tokens from the port (`held(open position)`
in the spec), then <|result_end|>. The held tokens are quoted before the port serves them (the runtime's
`msg_rt.hold`), so they never hold a <|result|>, a call or a reserved token other than messaging's header tokens.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import circuit as CI

I64 = np.int64
S = 3
NAMES = ["result", "result_end", "result_none", "result_held"]
VBP = 16384                      # the port's region (echo_net.tern VBP): VBP + i, the held reply's i-th token
NET = ROOT / "examples/wire/echo_net.tern"


class Layout:
    """port: the block has <|result_held|> (S = 4; docs/ttl_port.md)."""

    def __init__(self, lo, port=False):
        self.lo = lo
        self.RES, self.END, self.NONE = lo, lo + 1, lo + 2
        self.HELD = lo + 3 if port else None
        self.S = 4 if port else 3

    def tokens(self):
        return [f"<|{n}|>" for n in NAMES[:self.S]]

    def reserved(self):
        return [self.END, self.NONE] + ([self.HELD] if self.HELD is not None else [])

    def name(self, t):
        return f"<|{NAMES[t - self.lo]}|>"


def layout_of(tok):
    """The echo's layout from a tokenizer (None if it has no <|result|>: a step merged without the echo)."""
    lo = tok.token_to_id("<|result|>")
    return None if lo is None else Layout(lo, tok.token_to_id("<|result_held|>") is not None)


# ---- the declarations ---------------------------------------------------------------------------------------------

def declare(ts, lay):
    """The echo's view of a toolset: {"groups": [{"tool", "opens", "closes", "breaks", "lead", "quotes"}],
    "emark": [ids]} with group 0 the echo's own (and, with <|result_held|>, "held": its id and per group "port": whether
    a span of it can be held at a port). tfs/tools.py `spans_of` gives every tool's spans."""
    from . import tools as TL
    groups = [{"tool": "echo", "opens": [lay.RES], "closes": [lay.END], "breaks": [lay.NONE], "lead": [],
               "quotes": False, "port": False}]
    opens, closes, emark = set(), set(), set(lay.reserved())
    closes.add(lay.END)
    kinds = {t.kind for t in ts.tools}
    for t in ts.tools:
        if t.kind == "echo" or getattr(t, "mode", "force") == "mask" or not t.S:
            continue
        spans = TL.spans_of(t, kinds)
        for sp in spans or ():
            groups.append({"tool": t.kind, "opens": sorted(sp.opens), "closes": sorted(sp.closes),
                           "breaks": sorted(sp.breaks), "lead": sorted(sp.lead), "quotes": bool(sp.quotes),
                           "port": bool(getattr(sp, "port", False)) and lay.HELD is not None})
            opens |= set(sp.opens)
            closes |= set(sp.closes)
        emark |= {int(x) for x in t.reserved()}
    emark = (emark - opens) | closes
    out = {"lo": lay.lo, "groups": groups, "emark": sorted(int(x) for x in emark)}
    if lay.HELD is not None:
        out["held"] = lay.HELD
    return out


def ports_of(decl):
    """Per group whether it can be held at a port ([bool]; all False without <|result_held|>)."""
    return [bool(g.get("port")) and decl.get("held") is not None for g in decl["groups"]]


def _sets(decl):
    G = decl["groups"]
    return ([set(g["opens"]) for g in G], [set(g["closes"]) for g in G], [set(g["breaks"]) for g in G],
            [set(g["lead"]) for g in G], [g["quotes"] for g in G], set(decl["emark"]))


# ---- the meaning ---------------------------------------------------------------------------------------------------

def span_before(decl, toks, r, held=None):
    """The answer span the echo copies for a <|result|> at r: a list of ids, or None (<|result_none|>). A span held at
    a port (its group a port group, its first token <|result_held|>): held(o), o the open's position (the port's
    tokens; [] if the port holds nothing for it: the port then serves its terminator at once)."""
    O, C, X, LD, _, EM = _sets(decl)
    res = decl["lo"]
    c = next((j for j in range(r - 1, 0, -1) if toks[j] in EM), None)
    if c is None:
        return None
    g = next((k for k in range(len(C)) if toks[c] in C[k]), None)
    if g is None:
        return None
    o = next((j for j in range(c - 1, 0, -1) if toks[j] in O[g] or toks[j] in X[g]), None)
    if o is None or toks[o] not in O[g]:
        return None
    span = list(toks[o + 1:c])
    if res in span:
        return None
    if ports_of(decl)[g] and span and span[0] == decl["held"]:
        got = held(o) if held is not None else None
        return [int(t) for t in got] if got is not None else []
    if span and span[0] in LD[g]:
        span = span[1:]
    return span


def live_at(decl, toks, r):
    """Whether a <|result|> at r is live: no quoting group is open there (its latest open, close or break is an
    open)."""
    O, C, X, _, Q, _ = _sets(decl)
    for k in range(len(O)):
        if not Q[k]:
            continue
        j = next((j for j in range(r, 0, -1) if toks[j] in O[k] or toks[j] in C[k] or toks[j] in X[k]), None)
        if j is not None and toks[j] in O[k]:
            return False
    return True


class Spec:
    """feed(t): the token at the next position; returns the token the echo forces after it, or None. held(o) -> the
    tokens a port holds for the span opened at o (port groups, docs/ttl_port.md)."""

    def __init__(self, decl, held=None):
        self.decl = decl
        self.held = held
        self.lay = Layout(decl["lo"], decl.get("held") is not None)
        self.toks = []
        self.cur = None                  # (r, live, span or None) of the latest <|result|>

    def feed(self, t):
        p = len(self.toks)
        self.toks.append(int(t))
        if t == self.lay.RES:
            live = live_at(self.decl, self.toks, p)
            self.cur = (p, live, span_before(self.decl, self.toks, p, self.held) if live else None)
        if self.cur is None or not self.cur[1]:
            return None
        r, _, span = self.cur
        i = p - r
        if span is None:
            return self.lay.NONE if i == 0 else None
        if i < len(span):
            return span[i]
        if i == len(span):
            return self.lay.END
        return None


def forced(decl, toks, held=None):
    sp = Spec(decl, held)
    return [sp.feed(t) for t in toks]


# ---- the net -------------------------------------------------------------------------------------------------------

def features(decl):
    """The net's token embedding (echo_net.tern's feature names)."""
    O, C, X, LD, _, EM = _sets(decl)
    res = decl["lo"]

    def table(fnames, V):
        F = np.zeros((V, len(fnames)), I64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[res, col["RES"]] = 1
        for t in EM:
            F[t, col["EMARK"]] = 1
        for k in range(len(O)):
            for name, s in (("O", O[k]), ("C", C[k]), ("X", X[k]), ("LD", LD[k])):
                for t in s:
                    F[t, col[f"{name}{k}"]] = 1
        for k, pk in enumerate(ports_of(decl)):        # a port-capable net (its columns exist only then)
            if pk and f"PT{k}" in col:
                F[decl["held"], col[f"PT{k}"]] = 1
        if "TERM" in col and decl.get("held") is not None:
            F[decl["held"], col["TERM"]] = 1              # the port's terminator (served past a held reply)
        return F
    return table


def export(out_dir, decl, V):
    """Build and export the net (echo_net.tern in the interpreter, seconds) and echo.json (the declarations)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    G = len(decl["groups"])
    q = "".join("1" if g["quotes"] else "0" for g in decl["groups"])
    pt = "".join("1" if x else "0" for x in ports_of(decl))
    r = subprocess.run([sys.executable, "-m", "tern", str(NET), str(decl["lo"]), str(V), str(G), q, str(out_dir)] +
                       ([pt] if "1" in pt else []),
                       capture_output=True, text=True, cwd=ROOT, timeout=600, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    (out_dir / "echo.json").write_text(json.dumps(decl, indent=1) + "\n")
    return r.stdout


class EchoTool:
    """tfs/tools.py's entry: first in priority (before the self-call's and messaging's copies, and the filesystem), so
    no tool fires on echoed text. Its net depends on the other tools' spans: the merge exports it again whenever the
    toolset changes (Toolset.export exports every tool)."""
    kind, priority, dirname = "echo", -3, "echo"
    S = S

    @staticmethod
    def size(port=False, **_):
        return 4 if port else S

    def __init__(self, lo, V, port=False, **_):
        self.lo, self.V = lo, V
        self.lay = Layout(lo, port)
        self.S = self.lay.S
        self.held = None                 # held(o) -> the port's tokens for a span opened at o (the spec's; docs/ttl_port.md)
        self.net = None
        self.decl = None
        self.ts = None

    def bind(self, ts):
        """The toolset it echoes (Toolset calls it): the declarations come from the other tools."""
        self.ts = ts
        if self.decl is None:
            self.decl = declare(ts, self.lay)

    def config(self):
        return {"port": True} if self.lay.HELD is not None else {}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        assert self.ts is not None, "the echo is exported with its toolset"
        self.decl = declare(self.ts, self.lay)
        return export(d, self.decl, self.V)

    def load(self, d):
        self.decl = json.loads((Path(d) / "echo.json").read_text())
        assert self.decl["lo"] == self.lo
        self.net = CI.Circuit(d, features(self.decl), self.V)
        return self.net

    def spec(self):
        return Spec(self.decl, lambda o: self.held(o) if self.held is not None else None)


# ---- for the SFT drivers and the scorers ---------------------------------------------------------------------------

def restate(elay, span):
    """The echo's part of a reply: (ids, mask): <|result|> written by the model (trained), the span and <|result_end|>
    forced (mask 0)."""
    return [elay.RES, *span, elay.END], [1] + [0] * (len(span) + 1)


def strip(elay, ids):
    """A reply's tokens with the echo's markers removed (the text a reader sees)."""
    return [t for t in ids if t not in (elay.RES, elay.END)]


def classify(elay, got, want_span, forced_span=None, call_ok=None):
    """Why an echoed restatement is not the wanted answer (or "ok"):
      tool_input    (with call_ok=False) the model's call or program was not the question's, so the tool answered
                    another question (whatever the restatement then did)
      no_result     the reply has no <|result|> (the model retyped, or said something else)
      none          the echo forced <|result_none|> (the model wrote <|result|> where no span was)
      wrong_span    the echo copied a span that is not the tool's latest answer in this reply (a misplaced <|result|>)
      tool_input    the echo copied the tool's answer exactly, but the tool computed another result (the model's call
                    or program differed)
      ok            the echoed tokens are the wanted answer
    (An echoed token that is not the span's cannot happen: the scorers check every forced token against the spec.)
    got: the reply ids; want_span: the true answer's span; forced_span: the tool's forced answer span in got (None if
    the tool gave none)."""
    if call_ok is False:
        return "tool_input"
    if elay.RES not in got:
        return "no_result"
    r = len(got) - 1 - got[::-1].index(elay.RES)
    if r + 1 < len(got) and got[r + 1] == elay.NONE:
        return "none"
    end = next((j for j in range(r + 1, len(got)) if got[j] == elay.END), len(got))
    echoed = got[r + 1:end]
    if echoed == list(want_span):
        return "ok"
    if forced_span is None:
        return "wrong_span"
    if echoed == list(forced_span):
        return "tool_input"
    return "wrong_span"
