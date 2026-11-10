"""The bind tool (docs/tools_unified.md "Operand binding"): the model points at its operands instead of retyping
them, and a compiled net forces the exact tokens into the call. The echo removed retyped *results*
(docs/tfs_echo.md); this removes retyped *arguments*: the #356 failures (18 x 31 instead of 18 x 27; a sort of the
example's `0,1` instead of the task's list) are the model copying a number it should have pointed at.

The model writes a tool call as usual, prefixed by <|bind|>, with reference tokens in the operand slots:

    <|bind|> <|calc|> <|arg_1|> <|calc_add|> <|arg_2|> <|calc_eq|>
        -> forced:  <|bind_go|> <|calc|> 2 7 <|calc_add|> 1 3 <|calc_eq|>      then the calculator answers as usual
    <|bind|> <|sort|> <|arg_all|> <|sort_go|>
        -> forced:  <|bind_go|> <|sort|> 9 <|sort_sep|> 2 <|sort_sep|> 5 <|sort_go|>
    <|bind|> <|calc|> <|arg_r1|> <|calc_mul|> <|arg_last|> <|calc_eq|>          the latest result's first number
        -> forced:  <|bind_go|> <|calc|> 7 <|calc_mul|> 2 4 <|calc_eq|>          times the question's last number

The skeleton is the call in the destination tool's own tokens (its opener first, its closer last); every digit token
in it, literal or expanded, comes out in the destination tool's own digit alphabet. References:

    <|arg_k|>     k = 1..K     the k-th number of the latest user turn (a number: a maximal run of digit tokens)
    <|arg_last|>               the last number of the latest user turn
    <|arg_all|>                every number of the latest user turn, joined by the destination's separator
    <|arg_init|>               every number but the last ("sort the list, then multiply by 7": the list)
    <|arg_tail|>               every number but the first ("count 3 in the list": the list)
    <|arg_rk|>    k = 1..K     the k-th number of the latest closed result span (a tool's answer, an echo)
    <|arg_rall|>               every number of the latest closed result span, joined by the separator

References are resolved as of the <|bind|>: the latest user turn and the latest closed result before it.

At the skeleton's closer the net forces <|bind_go|> (valid: every reference exists, the destination has a separator
where one is needed, at most M slots, the opener is a destination tool's token) or <|bind_err|> (not), then the
expansion, token by token; where the expansion ends the net is silent and the destination tool fires on the closer
it forced. A skeleton dies at a token that is not a skeleton token (a word, another tool's token): nothing is
forced then, and the call runs as written. A <|bind|> or a closer copied by another tool (a file read back, an echo,
a page) is quoted: the net is silent on it. The tool has no echo span (its forced tokens are a call, not a result).

Tokens, ids LO .. LO + S - 1:
    LO            <|bind|>
    LO+1..LO+K    <|arg_1|> .. <|arg_K|>
    LO+K+1        <|arg_last|>
    LO+K+2        <|arg_all|>
    LO+K+3        <|arg_init|>
    LO+K+4        <|arg_tail|>
    LO+K+5..      <|arg_r1|> .. <|arg_rK|>
    LO+2K+5       <|arg_rall|>
    LO+2K+6       <|bind_go|>     reserved (only forced)
    LO+2K+7       <|bind_err|>    reserved

This module: the layout, the declarations gathered from a toolset (the destination tools' alphabets and closers, the
result-span groups, the user-turn markers, the digit alphabets of the question), the spec (what the net
examples/wire/bind_net.tern is checked against), the net's token embedding and export, the toolset entry, and the
drivers' helper (`skeleton`: a call with references in place of literals).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import circuit as CI

I64 = np.int64
K = 8                      # references per source in the first block (<|arg_1|>..<|arg_8|>, <|arg_r1|>..<|arg_r8|>)
KU = 16                    # question slots in all (the first block's 8, then <|arg_9|>..<|arg_16|> in the second)
J = 10                     # call references <|arg_c{j}_{k}|>: the j-th result span since the user turn, j = 1..J
KC = 4                     # its number k = 1..KC
M = 12                     # skeleton slots at most (opener .. closer): a five-element list element-wise
NET = ROOT / "examples/wire/bind_net.tern"
# a destination tool's closers and openers (the layout attributes; a dict attribute: its keys)
CLOSERS = {"calc": ("EQ",), "sort": ("GO",), "big": ("EQ",), "spell": ("EQ",), "vm": ("GO",)}
OPENERS = {"calc": ("CALC",), "sort": ("ops",), "big": ("CALL",), "spell": ("calls",), "vm": ("RUN",)}


def n_tokens(k=K, ku=KU, j=J, kc=KC):
    """The first block (2k + 8: bind, k question slots, last / all / init / tail, k result slots, rall, go, err), then
    the second (ku - k more question slots, j x kc call references): the first block's ids and meanings never move."""
    return 2 * k + 8 + (ku - k) + j * kc


def dims_for(S):
    """The layout dims {"ku", "j", "kc"} of a tools.json bind entry that gives only its size (entries written before
    the dims were recorded): the first block alone (24 tokens: M4's steps) or the full layout."""
    for ku, j, kc in ((K, 0, 0), (KU, J, KC)):
        if n_tokens(K, ku, j, kc) == int(S):
            return {"ku": ku, "j": j, "kc": kc}
    raise ValueError(f"no bind layout has {S} tokens")


S = n_tokens()


class Layout:
    def __init__(self, lo, k=K, ku=KU, j=J, kc=KC):
        self.lo, self.K, self.KU, self.J, self.KC = lo, k, ku, j, kc
        self.BIND = lo
        self.LAST, self.ALL, self.INIT, self.TAIL = lo + k + 1, lo + k + 2, lo + k + 3, lo + k + 4
        self.R = [lo + k + 5 + i for i in range(k)]
        self.RALL = lo + 2 * k + 5
        self.GO, self.ERR = lo + 2 * k + 6, lo + 2 * k + 7
        b2 = lo + 2 * k + 8                                 # the second block
        self.U = [lo + 1 + i for i in range(k)] + [b2 + i for i in range(ku - k)]
        self.C = [[b2 + (ku - k) + jj * kc + kk for kk in range(kc)] for jj in range(j)]
        self.S = n_tokens(k, ku, j, kc)
        self.refs = {*self.U, self.LAST, self.ALL, self.INIT, self.TAIL, *self.R, self.RALL,
                     *(x for row in self.C for x in row)}

    def tokens(self):
        return (["<|bind|>"] + [f"<|arg_{i + 1}|>" for i in range(self.K)] +
                ["<|arg_last|>", "<|arg_all|>", "<|arg_init|>", "<|arg_tail|>"] +
                [f"<|arg_r{i + 1}|>" for i in range(self.K)] + ["<|arg_rall|>", "<|bind_go|>", "<|bind_err|>"] +
                [f"<|arg_{i + 1}|>" for i in range(self.K, self.KU)] +
                [f"<|arg_c{jj + 1}_{kk + 1}|>" for jj in range(self.J) for kk in range(self.KC)])

    def reserved(self):
        return [self.GO, self.ERR]

    def name(self, t):
        return self.tokens()[t - self.lo]


def layout_of(tok):
    lo = tok.token_to_id("<|bind|>")
    return None if lo is None else Layout(lo)


# ---- the declarations ---------------------------------------------------------------------------------------------

def destinations(ts):
    """The toolset's destination tools: [{"kind", "own" (its digit tokens), "sep" (or None), "closers", "openers",
    "lo", "S"}], the tools with a call syntax in CLOSERS / OPENERS, in priority order."""
    dst = []
    for t in ts.tools:
        if t.kind not in CLOSERS or not t.S:
            continue
        own = getattr(t.lay, "own", None) or getattr(t.lay, "own_digits", None) or getattr(t.lay, "digits", None)
        closers = [int(getattr(t.lay, a)) for a in CLOSERS[t.kind] if hasattr(t.lay, a)]
        openers = []
        for a in OPENERS[t.kind]:
            v = getattr(t.lay, a, None)
            openers += [int(x) for x in v] if isinstance(v, dict) else [int(v)] if v is not None else []
        if own is None or not closers or not openers:
            continue
        dst.append(dict(kind=t.kind, own=[int(x) for x in own], sep=int(t.lay.SEP) if hasattr(t.lay, "SEP") else None,
                        closers=closers, openers=sorted(openers), lo=int(t.lo), S=int(t.S)))
    return dst


def declare(ts, lay, digits=None, user=2, end=4):
    """The bind net's view of a toolset: the destination tools (kind, own digits, separator or None, closers, block),
    the result-span groups (every tool's declared echo spans, and the echo's own; opens / closes / breaks / quotes),
    the digit alphabets of the question (`digits`: the base tokenizer's "0".."9", plus every tool's own and answer
    digits, so the toy's questions in tool digits count too), and the user-turn markers."""
    from . import tools as TL
    kinds = {t.kind for t in ts.tools}
    dst = destinations(ts)
    groups = []
    ec = ts.get("echo")
    if ec is not None:
        groups.append({"tool": "echo", "opens": [ec.lay.RES], "closes": [ec.lay.END], "breaks": [ec.lay.NONE],
                       "quotes": False})
    for t in ts.tools:
        if t.kind in ("echo", "bind") or TL.mode(t) == "mask" or not t.S:
            continue
        for sp in TL.spans_of(t, kinds) or ():
            groups.append({"tool": t.kind, "opens": sorted(sp.opens), "closes": sorted(sp.closes),
                           "breaks": sorted(sp.breaks), "quotes": bool(sp.quotes)})
    alph = [list(map(int, d)) for d in (digits or [])]
    for t in ts.tools:
        for a in ("own", "own_digits", "digits"):
            d = getattr(getattr(t, "lay", None), a, None)
            if d is not None and len(d) == 10 and list(map(int, d)) not in alph:
                alph.append(list(map(int, d)))
    return {"lo": lay.lo, "K": lay.K, "KU": lay.KU, "J": lay.J, "KC": lay.KC, "M": M, "dst": dst, "groups": groups,
            "digits": alph, "user": int(user), "end": int(end)}


def _layout(decl):
    return Layout(decl["lo"], decl["K"], decl.get("KU", decl["K"]), decl.get("J", 0), decl.get("KC", 0))


def _dval(decl):
    out = {}
    for a in decl["digits"]:
        for v, t in enumerate(a):
            out[int(t)] = v
    return out


# ---- the meaning ---------------------------------------------------------------------------------------------------

class Spec:
    """feed(t): the token at the next position; returns the token the net forces after it, or None. Written as the
    net computes it: every quantity is "the latest position with a flag", recomputed from the stream."""

    def __init__(self, decl):
        self.d = decl
        self.lay = _layout(decl)
        self.dval = _dval(decl)
        self.dst = {}
        for t in decl["dst"]:
            for x in range(t["lo"], t["lo"] + t["S"]):
                self.dst[x] = t
        self.closers = {c for t in decl["dst"] for c in t["closers"]}
        self._ccl = {c for g in decl["groups"] if g["tool"] != "echo" for c in g["closes"]}   # the calls' closes
        self._cref = {x: (jj, kk) for jj, row in enumerate(self.lay.C) for kk, x in enumerate(row)}
        self.skel = set(self.dst) | set(range(self.lay.lo, self.lay.lo + self.lay.S)) | set(self.dval)
        self.toks = []
        self.exp = None                  # (g, expansion) of the latest <|bind_go|>
        # the latest positions, per position (index p: up to and including p), kept as the stream is fed: the
        # "latest flag" reads below in O(1) instead of a scan back per read
        self._gsets = [(set(g["opens"]), set(g["closes"]), set(g["breaks"])) for g in decl["groups"]]
        self._gl = [[[0], [0], [0]] for _ in decl["groups"]]          # per group: latest open / close / break
        self._lu, self._le = [0], [0]                                 # latest <|user|>, latest <|end|>
        self._lb = [0]                                                # latest live <|bind|> (no quoting span open)
        self._lgo, self._lcl, self._ldd = [0], [0], [0]               # latest GO; GO or ERR; non-skeleton token

    def _track(self, p, t):
        """Position p holds t (just appended): extend the latest-position arrays."""
        if p == 0:
            return                                                    # position 0 (BOS) is never a latest
        for gl, (O, C, X) in zip(self._gl, self._gsets):
            gl[0].append(p if t in O else gl[0][-1])
            gl[1].append(p if t in C else gl[1][-1])
            gl[2].append(p if t in X else gl[2][-1])
        self._lu.append(p if t == self.d["user"] else self._lu[-1])
        self._le.append(p if t == self.d["end"] else self._le[-1])
        self._lgo.append(p if t == self.lay.GO else self._lgo[-1])
        self._lcl.append(p if t in (self.lay.GO, self.lay.ERR) else self._lcl[-1])
        self._ldd.append(p if t not in self.skel else self._ldd[-1])
        self._lb.append(p if t == self.lay.BIND and not self._spans(p)[0] else self._lb[-1])

    # -- the stream's structure, as the net reads it (latest flags) --
    def _latest(self, pred, upto):
        for j in range(upto, 0, -1):
            if pred(self.toks[j]):
                return j
        return 0

    def _group_state(self, g, p):
        gl = self._gl[self.d["groups"].index(g)]
        return (gl[0][p], gl[1][p], gl[2][p])

    def _spans(self, p):
        """(inside a quoting span, inside any span, the latest open of any group, the latest close) at p."""
        inside = in_span = False
        o_star = c_star = 0
        for g in self.d["groups"]:
            lop, lcl, lbr = self._group_state(g, p)
            both = lop > lcl and lop > lbr
            in_span |= both
            inside |= both and g["quotes"]
            o_star, c_star = max(o_star, lop), max(c_star, lcl)
        return inside, in_span, o_star, c_star

    def _in_user(self, p):
        return self._lu[p] > self._le[p]

    def _runs(self, p):
        """The digit runs up to p: [(start, end, idx, in_user at its digits, in a span)]; idx counts from the latest
        anchor (a <|user|> or a span open) before the run."""
        runs = []
        j = 1
        while j <= p:
            if self.toks[j] in self.dval:
                s = j
                while j + 1 <= p and self.toks[j + 1] in self.dval:
                    j += 1
                u = self._lu[s]
                opens = [gl[0][s] for gl in self._gl]
                anchor = max([u, *opens])
                prev = runs[-1] if runs else None
                idx = 1 + (prev[2] if prev is not None and prev[0] > anchor else 0)
                _, in_span, _, _ = self._spans(s)
                runs.append((s, j, idx, self._in_user(s), in_span))
            j += 1
        return runs

    def _numbers(self, p):
        """(user numbers [(start, length)] of the latest user turn, result numbers of the latest closed result span,
        per closed result span since the user turn its numbers: [[(start, length)]] in order of the closes) at p."""
        runs = self._runs(p)
        u = self._lu[p]
        _, _, o_star, c_star = self._spans(p)
        user = {}
        res = {}
        for s, e, idx, inu, ins in runs:
            if inu and e > u:
                user[idx] = (s, e - s + 1)
            if ins and e > o_star and c_star > o_star:
                res[idx] = (s, e - s + 1)
        nu = max(user) if user else 0
        nr = max(res) if res else 0
        user = [user[k] for k in range(1, nu + 1)] if all(k in user for k in range(1, nu + 1)) else []
        res = [res[k] for k in range(1, nr + 1)] if all(k in res for k in range(1, nr + 1)) else []
        # the calls' results: every close of a tool's group (not the echo's) after u, in order; its numbers are the
        # runs between its group's latest open before it (the forced closer of the call: a skeleton's closer is an
        # open token too, but an earlier one, so a skeleton's literal digits and an expansion's are not in the span)
        # and the close
        spans = []
        for c in range(u + 1, p + 1):
            if self.toks[c] not in self._ccl:
                continue
            gi = next(i for i, g in enumerate(self.d["groups"]) if self.toks[c] in g["closes"])
            o = self._gl[gi][0][c - 1]
            spans.append([(idx, (s, e - s + 1)) for s, e, idx, inu, ins in runs if o < s and e < c])
        spans = [[v for k, v in sorted(sp)] for sp in spans]
        return user, res, spans

    def _value(self, s, L):
        return [self.dval[self.toks[s + i]] for i in range(L)]

    def _expand(self, b, e):
        """The expansion of the skeleton toks[b+1..e], or None (invalid: <|bind_err|>)."""
        lay = self.lay
        slots = self.toks[b + 1:e + 1]
        if not 1 <= len(slots) <= self.d["M"] or slots[0] not in self.dst:
            return None
        t = self.dst[slots[0]]
        user, res, spans = self._numbers(b)   # resolved as of the <|bind|>: the skeleton's closer opens a span itself
        out = []
        for x in slots:
            if x in lay.refs:
                if x in self._cref:
                    jj, kk = self._cref[x]
                    if not (jj < len(spans) and kk < len(spans[jj])):
                        return None
                    out += [t["own"][v] for v in self._value(*spans[jj][kk])]
                elif x in lay.U or x == lay.LAST:
                    k = len(user) if x == lay.LAST else lay.U.index(x) + 1
                    if not 1 <= k <= len(user):
                        return None
                    out += [t["own"][v] for v in self._value(*user[k - 1])]
                elif x in lay.R:
                    k = lay.R.index(x) + 1
                    if not 1 <= k <= len(res):
                        return None
                    out += [t["own"][v] for v in self._value(*res[k - 1])]
                else:
                    nums = {lay.ALL: user, lay.INIT: user[:-1], lay.TAIL: user[1:], lay.RALL: res}[x]
                    if not nums or t["sep"] is None:
                        return None
                    for i, (s, L) in enumerate(nums):
                        if i:
                            out.append(t["sep"])
                        out += [t["own"][v] for v in self._value(s, L)]
            elif x in self.dval:
                out.append(t["own"][self.dval[x]])
            else:
                out.append(x)
        return out

    def feed(self, t):
        t = int(t)
        p = len(self.toks)
        self.toks.append(t)
        self._track(p, t)
        lay = self.lay
        inside, _, _, _ = self._spans(p)
        b = self._lb[p]                  # the latest live <|bind|>: one where no quoting span is open
        g, cl, dd = self._lgo[p], self._lcl[p], self._ldd[p]
        if t == lay.GO:
            self.exp = (p, self._expand(b, p - 1) or [])
        if g > b and self.exp is not None and self.exp[0] == g:
            i = p - g
            exp = self.exp[1]
            return exp[i] if i < len(exp) else None
        if b > cl and b > dd and t in self.closers and not inside:
            return lay.GO if self._expand(b, p) is not None else lay.ERR
        return None


def forced(decl, toks):
    sp = Spec(decl)
    return [sp.feed(t) for t in toks]


# ---- the net -------------------------------------------------------------------------------------------------------

def features(decl):
    """The net's token embedding (bind_net.tern's feature names)."""
    lay = _layout(decl)
    dval = _dval(decl)

    def table(fnames, V):
        F = np.zeros((V, len(fnames)), I64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[lay.BIND, col["BIND"]] = F[lay.GO, col["GO"]] = F[lay.ERR, col["ERR"]] = 1
        for k in range(lay.KU):
            F[lay.U[k], col[f"RU{k}"]] = 1
        for k in range(lay.K):
            F[lay.R[k], col[f"RR{k}"]] = 1
        for jj, row in enumerate(lay.C):
            for kk, x in enumerate(row):
                F[x, col[f"CJ{jj}"]] = F[x, col[f"CK{kk}"]] = F[x, col["CREF"]] = 1
        F[lay.LAST, col["LAST"]] = F[lay.ALL, col["ALL"]] = F[lay.RALL, col["RALL"]] = 1
        F[lay.INIT, col["INIT"]] = F[lay.TAIL, col["TAIL"]] = 1
        for t in lay.refs:
            F[t, col["REF"]] = 1
        F[decl["user"], col["USER"]] = F[decl["end"], col["END"]] = 1
        for t, v in dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]], F[t, col["SKEL"]] = 1, v, 1
        F[lay.lo:lay.lo + lay.S, col["SKEL"]] = 1
        for i, t in enumerate(decl["dst"]):
            F[t["lo"]:t["lo"] + t["S"], col[f"DST{i}"]] = 1
            F[t["lo"]:t["lo"] + t["S"], col["SKEL"]] = 1
            for c in t["closers"]:
                F[c, col["CLOSER"]] = 1
        for k, g in enumerate(decl["groups"]):
            for name, s in (("O", g["opens"]), ("C", g["closes"]), ("X", g["breaks"])):
                for t in s:
                    F[t, col[f"{name}{k}"]] = 1
            if g["tool"] != "echo":
                for t in g["closes"]:
                    F[t, col["CCL"]] = 1
        return F
    return table


def export(out_dir, decl, V):
    """Build and export the net (bind_net.tern in the interpreter) and bind.json (the declarations)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q = "".join("1" if g["quotes"] else "0" for g in decl["groups"])
    dst = ";".join(",".join(map(str, [*t["own"], -1 if t["sep"] is None else t["sep"]])) for t in decl["dst"])
    lay = _layout(decl)
    args = [str(decl["lo"]), str(V), str(lay.KU), str(lay.K), str(max(lay.J, 1)), str(max(lay.KC, 1)), str(decl["M"]),
            str(len(decl["groups"])), q or "-", dst, str(out_dir)]
    r = subprocess.run([sys.executable, "-m", "tern", str(NET), *args], capture_output=True, text=True, cwd=ROOT,
                       timeout=1800, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:] + r.stdout[-2000:])
    (out_dir / "bind.json").write_text(json.dumps(decl, indent=1) + "\n")
    return r.stdout


class BindTool:
    """tfs/tools.py's entry: after the filesystem and the other copying tools in priority (a quoted skeleton is the
    copier's), before every destination tool (its forced <|bind_go|> wins over the tool's error at the skeleton's
    closer). Its net depends on the other tools (alphabets, spans): the merge exports it with its toolset."""
    kind, priority, dirname = "bind", 0.7, "bind"

    @staticmethod
    def size(ku=KU, j=J, kc=KC, **_):
        return n_tokens(K, ku, j, kc)

    def __init__(self, lo, V, digits=None, user=2, end=4, ku=KU, j=J, kc=KC, **_):
        """ku, j, kc: the layout's dims (tools.json records them; an entry without them is sized by `dims_for`:
        a step merged with the 24-token first block keeps that layout, so its evaluation uses its own references)."""
        self.lo, self.V = lo, V
        self.lay = Layout(lo, K, ku, j, kc)
        self.S = self.lay.S
        self.digits = [list(map(int, d)) for d in digits] if digits else None
        self.user, self.end = int(user), int(end)
        self.net = None
        self.decl = None
        self.ts = None

    def bind(self, ts):
        self.ts = ts
        if self.decl is None:
            self.decl = declare(ts, self.lay, self.digits, self.user, self.end)

    def config(self):
        out = {"user": self.user, "end": self.end, "ku": self.lay.KU, "j": self.lay.J, "kc": self.lay.KC}
        if self.digits:
            out["digits"] = self.digits
        return out

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        assert self.ts is not None, "the bind tool is exported with its toolset"
        self.decl = declare(self.ts, self.lay, self.digits, self.user, self.end)
        return export(d, self.decl, self.V)

    def load(self, d):
        self.decl = json.loads((Path(d) / "bind.json").read_text())
        assert self.decl["lo"] == self.lo
        self.net = CI.Circuit(d, features(self.decl), self.V)
        return self.net

    def spec(self):
        return Spec(self.decl)


# ---- for the drivers -----------------------------------------------------------------------------------------------

def skeleton(lay, call, refs):
    """A call's tokens with its operands replaced by references: `refs` maps an operand's position range in the call
    (start, end) to a reference token; returns [<|bind|>, *skeleton]."""
    out = [lay.BIND]
    i = 0
    while i < len(call):
        hit = next(((s, e, r) for (s, e), r in refs.items() if s == i), None)
        if hit is not None:
            out.append(hit[2])
            i = hit[1]
        else:
            out.append(call[i])
            i += 1
    return out
