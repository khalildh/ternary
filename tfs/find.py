"""The find tool (docs/tfs_find.md): a keyword search over the latest compact page of fetch v3 (docs/tfs_fetch_compact.md),
compiled into exact ternary-weight layers (examples/wire/find_net.tern). The model writes one to four keyword tokens,

    <|find|> K1 .. Km <|find_end|>                                       the model (1 <= m <= 4)
    -> <|fl_1|> <|ln_k|> LABEL <|fp_2|> PASSAGE .. <|find_done|>        forced: up to N = 4 hits, by position
    -> <|find_none|>                                                     no hit (or no current compact page)
    -> <|find_err|>                                                      a malformed call (m not 1..4, a find token
                                                                         inside, no <|find|> before)

and the net forces the hits: a hit inside a link's label is a link entry (<|fl_j|>, the link token <|ln_k|> as the
page's text has it, then the label: the text tokens after the inline link marker up to the next line break, heading,
link marker or the block's end, at most A tokens); any other hit is a passage entry (<|fp_j|>, then the text from the
start of the hit's line or of a word at most WB tokens before the hit's end, to the line's end, at most W tokens).
Hits are deduplicated per segment (the text between two boundaries: line breaks, headings, link markers): a hit is the
first occurrence of the keyword in its segment, so a label or a line holding the keyword twice is one entry.
Then <|find_done|>. The model follows a found link with fetch v3's own <|follow|> <|ln_k|>; with the mask part on,
after a find with link entries only the found links may be followed (a narrowing of fetch v3's mask: the navigation
guarantee is unchanged).

Matching: the keyword is a token sequence; a hit is a position q of the latest compact page's text (between its
<|pc_text|> and <|pc_end|>) whose last m tokens equal the keyword, compared on *folded* ids (an upper-case TEXT byte as
its lower-case TEXT byte; every other token as itself). Hits are ordered by position; the first N are given. The text
is the compact block's text exactly (TEXT bytes, dictionary words (base-vocabulary ids, standing on the word's last
character), link markers, headings), so a dictionary word is one keyword token, and the word written by the model in
its question is the same id as the page's.

Tokens, ids LO .. LO + 2N + 4 (after every block it reads: fetch v3's, with compaction):

    LO + 0, 1          <|find|> <|find_end|>                   the model writes these
    LO + 2 .. N + 1    <|fl_1|> .. <|fl_N|>                    reserved: link entry j
    LO + N + 2 ..      <|fp_1|> .. <|fp_N|>                    reserved: passage entry j
    LO + 2N + 2 .. 4   <|find_done|> <|find_none|> <|find_err|> reserved

The spec is positional: `Spec.feed(t)` -> the token forced after t, or None; `MaskSpec.feed(t)` -> (deny classes,
active) for the next position. The net equals both at every position (tfs/find_fuzz.py, tests/test_tfs_find.py).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import circuit as CI
from . import fetch3 as F3

I64 = np.int64
N = 4                 # hits per find
MK = 4                # keyword tokens at most
A = 12                # a link entry's label tokens at most
W = 40                # a passage's tokens at most
WB = 16               # a passage starts at most WB tokens before its hit's last token
K = F3.K              # link numbers (32)
NAMES = ["find", "find_end"] + [f"fl_{j}" for j in range(1, N + 1)] + [f"fp_{j}" for j in range(1, N + 1)] + \
    ["find_done", "find_none", "find_err"]
S = len(NAMES)        # 13
NET = ROOT / "examples/wire/find_net.tern"
NETVERSION = "1"


class Layout:
    """The find block at lo, and the fetch v3 layout it reads (f3: tfs/fetch3.py Layout, compact)."""

    def __init__(self, lo, f3):
        assert f3.compact, "find reads compact pages: fetch v3 merged with --fetch-compact"
        self.lo, self.f3 = lo, f3
        self.FIND, self.FEND = lo, lo + 1
        self.FL = [lo + 2 + j for j in range(N)]           # FL[j - 1] = <|fl_j|>
        self.FP = [lo + 2 + N + j for j in range(N)]
        self.DONE, self.NONE, self.ERR = lo + 2 + 2 * N, lo + 3 + 2 * N, lo + 4 + 2 * N
        self.ids = set(range(lo, lo + S))
        self.markers = set(self.ids)                       # the latest find marker: every find token
        self.entry = {t: (j + 1, True) for j, t in enumerate(self.FL)}
        self.entry.update({t: (j + 1, False) for j, t in enumerate(self.FP)})
        lc = {}
        for c in range(ord("A"), ord("Z") + 1):
            if c in f3.tid and c + 32 in f3.tid:
                lc[f3.tid[c]] = f3.tid[c + 32]
        self.lower = lc                                    # upper-case TEXT byte -> its lower-case TEXT byte
        self.NL = f3.tid[10]
        self.stops = {self.NL, f3.HEAD, f3.PCT, f3.PCE}    # a line's end (passages)
        self.bounds = self.stops | set(f3.LN)              # a label's end (link entries), a segment's start
        self.delims = self.bounds | {f3.tid[32]}           # a passage starts after one (a word's start)

    def name(self, t):
        return f"<|{NAMES[t - self.lo]}|>"

    def tokens(self):
        return [f"<|{n}|>" for n in NAMES]

    def reserved(self):
        return list(range(self.lo + 2, self.lo + S))

    def fold(self, t):
        return self.lower.get(t, t)

    def call(self, kw):
        return [self.FIND, *kw, self.FEND]

    def show(self, toks):
        out = []
        for t in toks:
            if t in self.ids:
                out.append(self.name(t))
            else:
                out.append(self.f3.show([t]))
        return " ".join(out)


def layout_of(ts):
    """The find layout of a toolset (None without the find tool)."""
    t = ts.get("find")
    return t.lay if t is not None else None


# ---- quoting groups (where a find token is a copy, not the model's) --------------------------------------------------

def quoting(ts):
    """[{"opens", "closes", "breaks"}]: the toolset's quoting spans (tfs/tools.py Span with quotes: a file read back, a
    copied answer, a page; fetch v3's and find's own are page text, which never holds a find token) and the echo's own
    copy (<|result|> .. <|result_end|> / <|result_none|>)."""
    from . import tools as TL
    kinds = {t.kind for t in ts.tools}
    out = []
    for t in ts.tools:
        if t.kind in ("find", "fetch3") or getattr(t, "mode", "force") == "mask" or not t.S:
            continue
        if t.kind == "echo":
            out.append({"opens": [t.lay.RES], "closes": [t.lay.END], "breaks": [t.lay.NONE]})
            continue
        for sp in TL.spans_of(t, kinds) or ():
            if sp.quotes:
                out.append({"opens": sorted(sp.opens), "closes": sorted(sp.closes), "breaks": sorted(sp.breaks)})
    return out


def declare(ts, lo):
    """find.json: the find block, fetch v3's layout (its config) and the quoting groups."""
    f3 = ts.get("fetch3")
    if f3 is None or not f3.lay.compact:
        raise ValueError("find reads compact pages: merge with fetch v3 and --fetch-compact")
    c = f3.lay
    return {"lo": lo, "f3": {"lo3": c.lo3, "lo2": c.lo, "flo": c.f.lo, "words": sorted([w, t] for w, t in c.words.items())},
            "groups": quoting(ts)}


def layout_from(decl):
    f = decl["f3"]
    return Layout(decl["lo"], F3.Layout(f["lo3"], f["lo2"], f["flo"], [tuple(x) for x in f["words"]], compact=True))


# ---- the meaning -------------------------------------------------------------------------------------------------

class Spec:
    """feed(t): the token at the next position; returns the token the find tool forces after it, or None. The
    per-position quantities are the net's (find_net.tern), computed incrementally."""

    def __init__(self, lay, groups=()):
        self.lay, self.groups = lay, [(set(g["opens"]), set(g["closes"]), set(g["breaks"])) for g in groups]
        f3 = lay.f3
        self.pcs = set(f3.pcs())
        self.toks = []
        self.ft = []                     # folded ids
        self.it = []                     # in the text of a compact block
        self.pct, self.pce, self.hh = [], [], []      # latest <|pc_text|>, <|pc_end|>, <|h_hend|> (0: none)
        self.bnd = []                    # latest boundary (pos)
        self.ls = []                     # latest stop (pos)
        self.dlm = []                    # latest delimiter: a boundary or a space (pos)
        self.prev = {m: [] for m in range(1, MK + 1)}
        self.first = {m: [] for m in range(1, MK + 1)}
        self.phit = {m: [] for m in range(1, MK + 1)}
        self.lhit = {}                   # (m, folded m-gram) -> the latest first occurrence in a segment
        self.occ = {m: [] for m in range(1, MK + 1)}
        self.index = {m: {} for m in range(1, MK + 1)}     # (folded m-gram, occ) -> latest position
        self.lgram = {}                  # (m, folded m-gram) -> the latest valid position
        self.last_pc = None
        self.lastmark = 0                # the latest find marker (0: none)
        self.lastfend = 0
        self.lastfind = 0
        self.gl = [[0, 0, 0] for _ in self.groups]          # per quoting group: latest open, close, break
        self.live = []
        self.info = {}                   # position of a FEND / entry marker -> its data

    # per-position helpers ---------------------------------------------------------------------------------------
    def at(self, a, q):
        return a[max(q, 0)]

    def gram(self, q, m):
        return tuple(self.ft[max(q - s, 0)] for s in range(m))

    def valid(self, q, m):
        return all(self.it[max(q - s, 0)] for s in range(m))

    def feed(self, t):
        lay, f3 = self.lay, self.lay.f3
        p = len(self.toks)
        t = int(t)
        self.toks.append(t)
        self.ft.append(lay.fold(t))
        if t in self.pcs:
            self.last_pc = t
        self.it.append(self.last_pc == f3.PCT and t != f3.PCT)
        self.pct.append(p if t == f3.PCT else (self.pct[-1] if p else 0))
        self.pce.append(p if t == f3.PCE else (self.pce[-1] if p else 0))
        self.hh.append(p if t == f3.HEND else (self.hh[-1] if p else 0))
        self.bnd.append(p if t in lay.bounds else (self.bnd[-1] if p else 0))
        self.ls.append(p if t in lay.stops else (self.ls[-1] if p else 0))
        self.dlm.append(p if t in lay.delims else (self.dlm[-1] if p else 0))
        for m in range(1, MK + 1):
            # prev: the latest valid q' < p with the same folded m-gram (-1: none); first: p's m-gram is valid and
            # the first in its segment (no earlier occurrence since the latest boundary); prevhit: the latest such
            # first occurrence before p; occ: how many of prevhit, prevhit(prevhit), .. (N steps) are on p's page
            g = self.gram(p, m)
            self.prev[m].append(self.lgram.get((m, g), -1))
            self.first[m].append(self.valid(p, m) and self.prev[m][p] < self.bnd[p])
            ph = self.lhit.get((m, g), -1)
            self.phit[m].append(ph)
            chain, x = [], ph
            for _ in range(N):
                chain.append(x)
                x = self.phit[m][x] if x >= 0 else -1
            self.occ[m].append(sum(1 for y in chain if y > self.pct[p]))
            if self.valid(p, m):
                self.lgram[(m, g)] = p
            if self.first[m][p]:
                self.lhit[(m, g)] = p
                if self.occ[m][p] < N:
                    self.index[m][(g, self.occ[m][p])] = p
        for k, (O, C, X) in enumerate(self.groups):
            if t in O:
                self.gl[k][0] = p
            if t in C:
                self.gl[k][1] = p
            if t in X:
                self.gl[k][2] = p
        inside = any(gl[0] > gl[1] and gl[0] > gl[2] for gl in self.gl)
        self.live.append(not inside)
        if t == lay.FIND:
            self.lastfind = p
        if t in lay.markers:
            self.lastmark = p
        if t == lay.FEND:
            self.lastfend = p
            self.info[p] = self._fend(p)
        if t in lay.entry:
            self.info[p] = self._entry(p)
        return self._out(p)

    def _lookup(self, p, kw, j):
        """The latest position q <= p where the folded m-gram kw (kw[s]: the token s from the end) occurs first in its
        segment and whose occurrence index (of such hits) on its page is j; 0 if none (the net's BOS)."""
        if j is None or j >= N:
            return 0
        return self.index[len(kw)].get((tuple(kw), j), 0)

    def _hit(self, q):
        """The entry data of a hit ending at q: (pos, boundary, link hit, link number, a passage's start)."""
        b = self.bnd[q]
        isln = self.toks[b] in self.lay.f3.ln_of if q > 0 else False
        link = isln and q - b <= A
        lnv = self.lay.f3.ln_of.get(self.toks[b], 0) if q > 0 else 0
        start = max(self.ls[q] + 1, self.dlm[max(q - WB, 0)] + 1, q - (W - 8))
        return q, b, link, lnv, start

    def _fend(self, e):
        lay = self.lay
        c = self.lastfind
        isfind = self.toks[c] == lay.FIND if c > 0 else False
        m = e - c - 1
        ok = isfind and 1 <= m <= MK and not any(self.toks[e - 1 - s] in lay.ids for s in range(m))
        kw = [self.ft[e - 1 - s] for s in range(m)] if ok else None
        page = self.pce[e] > self.pct[e] and self.pce[e] > self.hh[e]
        return {"ok": ok, "kw": kw, "live": self.live[e], "page": page,
                "vce": ok and self.live[e] and page}

    def _exists(self, p, kw, j):
        q = self._lookup(p, kw, j)
        return (q if q > self.pct[p] else None)

    def _entry(self, f):
        lay = self.lay
        J, isfl = lay.entry[self.toks[f]]
        fe = self.info.get(self.lastfend) if self.lastfend > 0 else None
        if fe is None or not fe["vce"]:
            return {"ok": False}
        kw = fe["kw"]
        qa = self._exists(f, kw, J - 1)
        if qa is None:
            return {"ok": False}
        q, b, link, lnv, start = self._hit(qa)
        if isfl:
            src, hend, cap = b, b, A + 1
        else:
            src, hend, cap = start, q, W
        qb = self._exists(f, kw, J)
        nxt = None if qb is None else (lay.FL[J] if self._hit(qb)[2] else lay.FP[J])
        return {"ok": True, "J": J, "isfl": isfl, "src": src, "hend": hend, "cap": cap, "next": nxt,
                "live": self.live[f]}

    def _out(self, p):
        lay = self.lay
        t = self.toks[p]
        if t == lay.FEND:
            fe = self.info[p]
            if not fe["live"]:
                return None
            if not fe["ok"]:
                return lay.ERR
            q = self._exists(p, fe["kw"], 0) if fe["page"] else None
            if q is None:
                return lay.NONE
            return lay.FL[0] if self._hit(q)[2] else lay.FP[0]
        f = self.lastmark
        if f == 0 or self.toks[f] not in lay.entry:
            return None
        en = self.info[f]
        if not en["ok"] or not en["live"]:
            return None
        i = p - f
        if i > en["cap"]:
            return None
        x = en["src"] + i
        tok = self.toks[x]
        stop = tok in (lay.bounds if en["isfl"] else lay.stops)
        end = i >= en["cap"] or (x > en["hend"] and stop)
        if not end:
            return tok
        return en["next"] if en["next"] is not None else lay.DONE


def forced(lay, toks, groups=()):
    sp = Spec(lay, groups)
    return [sp.feed(t) for t in toks]


# ---- the mask part --------------------------------------------------------------------------------------------------

NCLS = K + 1              # 0 every other token, k: <|ln_k|>


def classes(lay, V):
    Mk = np.zeros((V, NCLS), I64)
    cls = np.zeros(V, I64)
    for k, t in enumerate(lay.f3.LN):
        cls[t] = 1 + k
    Mk[np.arange(V), cls] = 1
    return Mk


class MaskSpec:
    """feed(t) -> (deny set of classes, active) for the next position: right after <|follow|>, if the latest find
    (its <|find_end|>) is after the latest page head (<|h_hend|>: the find was on the current page) and it gave link
    entries after it (an <|fl_j|> followed by a link token), every link but those is denied. Everything else is
    allowed (fetch v3's own mask still applies: only the current page's links, beside this)."""

    def __init__(self, lay):
        self.lay = lay
        self.toks = []
        self.fend = 0
        self.hh = 0
        self.fl = {}                     # j -> latest <|fl_j|> position

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(int(t))
        if t == lay.FEND:
            self.fend = p
        if t == lay.f3.HEND:
            self.hh = p
        if t in lay.entry and lay.entry[t][1]:
            self.fl[lay.entry[t][0]] = p
        if t != lay.f3.FOLLOW or not (self.fend > self.hh):
            return set(), 0
        found = set()
        for j, f in self.fl.items():
            if f > self.fend and f + 1 < p and self.toks[f + 1] in lay.f3.ln_of:
                found.add(lay.f3.ln_of[self.toks[f + 1]])
        if not found:
            return set(), 0
        return set(range(1, K + 1)) - found, 1


# ---- the net's embedding ------------------------------------------------------------------------------------------

def features(lay, groups):
    """The net's token embedding (find_net.tern's feature names)."""
    f3 = lay.f3
    G = groups

    def table(fnames, V):
        F = np.zeros((V, len(fnames)), I64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        fold = np.array([lay.fold(t) for t in range(V)], I64)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
            elif n.startswith("FC") and n[2:].isdigit():
                F[:, i] = 2 * ((fold >> int(n[2:])) & 1) - 1

        def put(name, ts, v=1):
            if name in col:
                for t in ts:
                    F[t, col[name]] = v
        put("ISPC", f3.pcs())
        put("PCT", [f3.PCT])
        put("PCE", [f3.PCE])
        put("HEND", [f3.HEND])
        put("BND", lay.bounds)
        put("DLM", lay.delims)
        put("STOP", lay.stops)
        put("ISLN", f3.LN)
        for k, t in enumerate(f3.LN):
            put("LNV", [t], k + 1)
        put("FOLLOW", [f3.FOLLOW])
        put("FIND", [lay.FIND])
        put("FEND", [lay.FEND])
        put("FMARK", lay.markers)
        put("ANYF", lay.ids)
        for t, (j, isfl) in lay.entry.items():
            put("ISENT", [t])
            put("FHJ", [t], j)
            if isfl:
                put("ISFL", [t])
                put(f"FL{j}", [t])
        put("OCCB0", [lay.FEND])
        for t, (j, _) in lay.entry.items():
            put(f"OCCA{j - 1}", [t])
            if j < N:
                put(f"OCCB{j}", [t])
        for k, g in enumerate(G):
            put(f"O{k}", g["opens"])
            put(f"C{k}", g["closes"])
            put(f"X{k}", g["breaks"])
        return F
    return table


def export(out_dir, lay, V, groups, part="force"):
    """Build the net (find_net.tern in the interpreter) and find.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(NET), str(lay.lo), str(V), str(len(groups)), part,
                        str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:] + r.stdout[-2000:])
    (out_dir / "version.txt").write_text(NETVERSION + "\n")
    return r.stdout


class FindTool:
    """tfs/tools.py's entry (the force part). Its layout and quoting groups come from the toolset (bind; saved in
    find.json beside the net): fetch v3's compact layout, the quoting spans of the other tools. Priority 4.4: after
    every copying tool (a copied find is quoted), before fetch v3."""
    kind, priority, dirname = "find", 4.4, "find"
    part, mode = "force", "force"
    companions = ("find_mask",)
    S = S

    @staticmethod
    def size(**_):
        return S

    def __init__(self, lo, V, **_):
        self.lo, self.V = lo, V
        self.S = S
        self.decl = None
        self.lay = None
        self.ts = None
        self.net = None

    def bind(self, ts):
        self.ts = ts
        if self.decl is None:
            self.decl = declare(ts, self.lo)
            self.lay = layout_from(self.decl)

    def config(self):
        return {}

    def tokens(self):
        return [f"<|{n}|>" for n in NAMES]

    def reserved(self):
        return list(range(self.lo + 2, self.lo + S))

    def echo_spans(self):
        """The echo's span (docs/tfs_echo.md): the latest entry (between an <|fl_j|> / <|fp_j|> and <|find_done|>: a
        link entry's link token and label, or a passage), quoted (page text). (Ids from lo alone: the echo may bind
        before find does.)"""
        from .tools import Span
        lo = self.lo
        fl, fp = [lo + 2 + j for j in range(N)], [lo + 2 + N + j for j in range(N)]
        return [Span([*fl, *fp], [lo + 2 + 2 * N], [lo, lo + 1, lo + 3 + 2 * N, lo + 4 + 2 * N], quotes=True)]

    def export(self, d):
        assert self.ts is not None, "find is exported with its toolset"
        self.decl = declare(self.ts, self.lo)
        self.lay = layout_from(self.decl)
        info = export(d, self.lay, self.V, self.decl["groups"], self.part)
        (Path(d) / "find.json").write_text(json.dumps(self.decl) + "\n")
        return info

    def load(self, d):
        self.decl = json.loads((Path(d) / "find.json").read_text())
        assert self.decl["lo"] == self.lo
        self.lay = layout_from(self.decl)
        self.net = self._circuit(d)
        return self.net

    def _circuit(self, d):
        return CI.Circuit(d, features(self.lay, self.decl["groups"]), self.V)

    def spec(self):
        return Spec(self.lay, self.decl["groups"])


class FindMaskTool(FindTool):
    """The mask part: no tokens of its own, never fires; after <|follow|>, following a find with link entries on the
    current page, every link but the found ones is denied (B nb lower)."""
    kind, priority, dirname = "find_mask", 8.4, "find_mask"
    part, mode = "mask", "mask"
    companions = ()

    @staticmethod
    def size(**_):
        return 0

    def __init__(self, lo, V, **cfg):
        super().__init__(lo, V, **cfg)
        self.S = 0

    def echo_spans(self):
        return None

    def tokens(self):
        return []

    def reserved(self):
        return []

    def _circuit(self, d):
        from .tools import MaskCircuit
        return MaskCircuit(d, features(self.lay, self.decl["groups"]), self.V)

    def spec(self):
        from .tools import _NoForce
        return _NoForce()

    def mask_spec(self):
        return MaskSpec(self.lay)

    def classes(self):
        return classes(self.lay, self.V)
