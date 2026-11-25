"""The front net (docs/tools_front.md): one compiled layer in front of every tool net, computing once what every tool
net re-implemented in its own heads (the turn structure, the result spans and quoting, which tool's call is open, the
numbers of the user turn and of the results, a result registry), published as named wires that consumer nets import
as features. This module: the declaration gathered from a toolset, the spec (the published values as a function of
the token stream, what examples/wire/front_net.tern is checked against), the net's token embedding and export, the
toolset entries (`FrontTool`: no tokens, forces nothing; `EchoFrontTool`: the echo re-expressed on the front net,
examples/wire/echo_front_net.tern, the echo's tokens and spec), and the runner that feeds a consumer net the front's
values (`FrontCircuit`, `FrontDecoder`).

The compile-time contract: a consumer net declares features named F_<name> for the published wires it reads
(`PUBLISHED(decl)` lists them); the runner fills them at every position from the front net's wires of those names
(toolnet.name), so the consumer's heads read them at any position as they read token flags. In a merged model the
front net is one more tool (priority -10: stepped first), its wires are the residual stream's: a consumer's levels
start after the front's.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import circuit as CI
from . import echo as EC
from . import net as N

I64 = np.int64
K = 8                      # numbers per source (the user turn, a result)
J = 8                      # results per turn in the registry
NET = ROOT / "examples/wire/front_net.tern"
ECHO_NET = ROOT / "examples/wire/echo_front_net.tern"


# ---- the declaration -------------------------------------------------------------------------------------------------

def declare(ts, digits=None, user=2, end=4, k=K, j=J):
    """The front net's view of a toolset: the result-span groups (the echo's own first, then every tool's declared
    spans, as tfs/bind.py orders them), the destination tools (openers, closers: which tool's call is open), the digit
    alphabets, the user-turn markers, the bind block (an open skeleton) and the ctx tokens (depth) when present."""
    from . import bind as BD
    from . import tools as TL
    kinds = {t.kind for t in ts.tools}
    groups = []
    ec = ts.get("echo") or ts.get("echo_front")
    if ec is not None:
        groups.append({"tool": "echo", "opens": [ec.lay.RES], "closes": [ec.lay.END], "breaks": [ec.lay.NONE],
                       "quotes": False})
    for t in ts.tools:
        if t.kind in ("echo", "echo_front", "bind", "front") or TL.mode(t) == "mask" or not t.S:
            continue
        for sp in TL.spans_of(t, kinds) or ():
            groups.append({"tool": t.kind, "opens": sorted(sp.opens), "closes": sorted(sp.closes),
                           "breaks": sorted(sp.breaks), "quotes": bool(sp.quotes)})
    dst = [{"kind": d["kind"], "openers": d["openers"], "closers": d["closers"], "lo": d["lo"], "S": d["S"]}
           for d in BD.destinations(ts)]
    alph = [list(map(int, d)) for d in (digits or [])]
    for t in ts.tools:
        for a in ("own", "own_digits", "digits"):
            d = getattr(getattr(t, "lay", None), a, None)
            if d is not None and len(d) == 10 and list(map(int, d)) not in alph:
                alph.append(list(map(int, d)))
    bd = ts.get("bind")
    bind = None if bd is None else {"lo": int(bd.lo), "S": int(bd.S), "go": int(bd.lay.GO), "err": int(bd.lay.ERR)}
    ctx = {}
    ak = ts.get("ask")
    if ak is not None and hasattr(ak.lay, "CTX"):
        ctx = {int(t): int(d) for d, t in ak.lay.CTX.items()}
    return {"K": int(k), "J": int(j), "groups": groups, "dst": dst, "digits": alph, "user": int(user),
            "end": int(end), "bind": bind, "ctx": ctx}


def PUBLISHED(decl):
    """The published wire names, in the net's order."""
    G, T, k, j = len(decl["groups"]), len(decl["dst"]), decl["K"], decl["J"]
    out = ["u", "en", "in_user"]
    for g in range(G):
        out += [f"lop{g}", f"lcl{g}", f"lbr{g}", f"sp{g}"]
    out += ["inside", "dead", "in_span", "o_star", "c_star", "closed", "call_open", "call_pos"]
    out += [f"active{t}" for t in range(T)]
    out += ["bind_b", "bind_open", "o", "start"]
    for i in range(k):
        out += [f"idx{i}", f"run{i}"]
    for i in range(k):
        out += [f"us{i}", f"uL{i}", f"uv{i}", f"rs{i}", f"rL{i}", f"rv{i}"]
    for i in range(k):
        out += [f"nu{i}", f"nr{i}"]
    out += ["nu_any", "nr_any"] + [f"ridx{i}" for i in range(j)] + ["qres", "depth"]
    return out


def _dval(decl):
    out = {}
    for a in decl["digits"]:
        for v, t in enumerate(a):
            out[int(t)] = v
    return out


# ---- the meaning ---------------------------------------------------------------------------------------------------

class Spec:
    """The published values as a function of the token stream, written as the net computes them: every quantity is
    "the latest position with a flag" (BOS = 0 when none) or an AND / comparison of such. feed(t) forces nothing
    (None); view(toks) -> {name: int array (T,)} over every published name."""

    def __init__(self, decl):
        self.d = decl
        self.dval = _dval(decl)
        self.user, self.end = decl["user"], decl["end"]
        self.G = [(set(g["opens"]), set(g["closes"]), set(g["breaks"]), bool(g["quotes"])) for g in decl["groups"]]
        self.openers = [set(d["openers"]) for d in decl["dst"]]
        self.opn = set().union(*self.openers) if self.openers else set()
        self.cls = {c for d in decl["dst"] for c in d["closers"]}
        self.isc = {c for _, C, _, _ in self.G for c in C}
        self.qcls = {c for _, C, _, q in self.G if q for c in C}
        b = decl.get("bind")
        self.bind = b
        self.skel = set(self.dval) | ({x for d in decl["dst"] for x in range(d["lo"], d["lo"] + d["S"])}
                                      | set(range(b["lo"], b["lo"] + b["S"]))) if b else set()
        self.ctx = {int(t): d for t, d in decl.get("ctx", {}).items()}

    def feed(self, t):
        return None

    def view(self, toks):
        toks = [int(x) for x in toks]
        T = len(toks)
        d = self.d
        k, j = d["K"], d["J"]
        G = len(self.G)
        names = PUBLISHED(d)
        v = {n: np.zeros(T, I64) for n in names}

        def latest(flag):
            """flag: (T,) 0/1 -> per position the latest j <= p (j >= 1) with flag, else 0."""
            out = np.zeros(T, I64)
            cur = 0
            for p in range(T):
                if p >= 1 and flag[p]:
                    cur = p
                out[p] = cur
            return out

        tk = np.array(toks)
        is_ = lambda S: np.array([t in S for t in toks], I64)  # noqa: E731
        bos = np.zeros(T, I64)
        bos[0] = 1
        u = latest(tk == self.user)
        en = latest(tk == self.end)
        v["u"], v["en"], v["in_user"] = u, en, (u > en).astype(I64)
        # spans
        anchor, o_star, c_star = u.copy(), np.zeros(T, I64), np.zeros(T, I64)
        inside, in_span = np.zeros(T, I64), np.zeros(T, I64)
        for g, (O, C, X, q) in enumerate(self.G):
            lop, lcl, lbr = latest(is_(O)), latest(is_(C)), latest(is_(X))
            both = ((lop > lcl) & (lop > lbr)).astype(I64)
            v[f"lop{g}"], v[f"lcl{g}"], v[f"lbr{g}"], v[f"sp{g}"] = lop, lcl, lbr, both
            in_span |= both
            if q:
                inside |= both
            anchor, o_star, c_star = np.maximum(anchor, lop), np.maximum(o_star, lop), np.maximum(c_star, lcl)
        closed = (c_star > o_star).astype(I64)
        v["inside"], v["dead"], v["in_span"] = inside, inside, in_span
        v["o_star"], v["c_star"], v["closed"] = o_star, c_star, closed
        # calls
        live_opn = is_(self.opn) & (1 - inside)
        call_pos = latest(live_opn)
        lc = latest(is_(self.cls) & (1 - inside))
        call_open = (call_pos > lc).astype(I64)
        v["call_open"], v["call_pos"] = call_open, call_pos
        for t, Ot in enumerate(self.openers):
            v[f"active{t}"] = call_open & np.array([toks[p] in Ot for p in call_pos], I64)
        # bind
        if self.bind:
            b = latest(is_({self.bind["lo"]}) & (1 - inside))
            cl = latest(is_({self.bind["go"], self.bind["err"]}))
            dd = latest((1 - is_(self.skel)) & (1 - bos))
            v["bind_b"], v["bind_open"] = b, ((b > cl) & (b > dd) & (b >= 1)).astype(I64)
        # digit runs
        dig = is_(set(self.dval))
        nd = latest((1 - dig) & (1 - bos))
        pos = np.arange(T, dtype=I64)
        o = pos - nd - 1
        start = dig & (o == 0)
        isc = is_(self.isc)
        shifted = lambda f: np.concatenate([[f[0]], f[:-1]])  # noqa: E731  (the flag at p - 1; at 0: at 0)
        prev = latest(shifted(start)) - 1
        after = (prev > anchor).astype(I64)
        idx = np.zeros((k, T), I64)
        for p in range(T):
            if not start[p]:
                continue
            if not after[p]:
                idx[0, p] = 1
            else:
                q = max(int(prev[p]), 0)
                for i in range(1, k):
                    idx[i, p] = idx[i - 1, q]
        run = np.zeros((k, T), I64)
        for p in range(T):
            if dig[p]:
                run[:, p] = idx[:, p - o[p]]
        v["o"], v["start"] = o, start
        for i in range(k):
            v[f"idx{i}"], v[f"run{i}"] = idx[i], run[i]
        # numbers
        for i in range(k):
            a = latest(run[i] & v["in_user"])
            v[f"us{i}"], v[f"uL{i}"], v[f"uv{i}"] = a - o[a], o[a] + 1, (a > u).astype(I64)
            bq = latest(run[i] & in_span)
            v[f"rs{i}"], v[f"rL{i}"], v[f"rv{i}"] = bq - o[bq], o[bq] + 1, ((bq > o_star) & closed).astype(I64)
        nu = latest(start & v["in_user"])
        nr = latest(start & in_span)
        nu_ok = (nu > u).astype(I64)
        nr_ok = ((nr > o_star) & closed).astype(I64)
        for i in range(k):
            v[f"nu{i}"] = idx[i, nu] & nu_ok
            v[f"nr{i}"] = idx[i, nr] & nr_ok
        v["nu_any"] = (sum(v[f"nu{i}"] for i in range(k)) > 0).astype(I64)
        v["nr_any"] = (sum(v[f"nr{i}"] for i in range(k)) > 0).astype(I64)
        # the registry
        prevc = latest(shifted(isc)) - 1
        after_c = (prevc > u).astype(I64)
        ridx = np.zeros((j, T), I64)
        for p in range(T):
            if not isc[p]:
                continue
            if not after_c[p]:
                ridx[0, p] = 1
            else:
                q = max(int(prevc[p]), 0)
                for i in range(1, j):
                    ridx[i, p] = ridx[i - 1, q]
        for i in range(j):
            v[f"ridx{i}"] = ridx[i]
        v["qres"] = isc & is_(self.qcls)
        if self.ctx:
            cx = latest(is_(set(self.ctx)))
            v["depth"] = np.array([self.ctx.get(toks[p], 0) for p in cx], I64)
        return v

    # -- readings of the view --
    def registry(self, toks, view=None):
        """The result registry as of the end of toks: [(j, close position, quoted, [(start, length)] numbers)] for the
        results of the latest user turn, j from 1."""
        vw = view if view is not None else self.view(toks)
        T = len(toks)
        out = []
        for p in range(T):
            jj = next((i for i in range(self.d["J"]) if vw[f"ridx{i}"][p]), None)
            if jj is None or p <= vw["u"][T - 1]:
                continue
            nums = [(int(vw[f"rs{i}"][p]), int(vw[f"rL{i}"][p])) for i in range(self.d["K"]) if vw[f"rv{i}"][p]]
            out.append((jj + 1, p, bool(vw["qres"][p]), nums))
        return out


def forced(decl, toks):
    return [None] * len(toks)


# ---- the net ---------------------------------------------------------------------------------------------------------

def features(decl):
    """The net's token embedding (front_net.tern's feature names)."""
    dval = _dval(decl)
    sp = Spec(decl)

    def table(fnames, V):
        F = np.zeros((V, len(fnames)), I64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[decl["user"], col["USER"]] = F[decl["end"], col["END"]] = 1
        for t, vv in dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]] = 1, vv
        for t, d in enumerate(decl["dst"]):
            for x in d["openers"]:
                F[x, col["OPN"]] = F[x, col[f"OPN{t}"]] = 1
            for x in d["closers"]:
                F[x, col["CLS"]] = 1
        for x in sp.isc:
            F[x, col["ISC"]] = 1
        for x in sp.qcls:
            F[x, col["QCLS"]] = 1
        if decl.get("bind"):
            b = decl["bind"]
            F[b["lo"], col["BIND"]] = F[b["go"], col["BGO"]] = F[b["err"], col["BERR"]] = 1
            for x in sp.skel:
                F[x, col["SKEL"]] = 1
        for t, d in decl.get("ctx", {}).items():
            F[int(t), col["CTX"]], F[int(t), col["CTXV"]] = 1, int(d)
        for g, grp in enumerate(decl["groups"]):
            for name, s in (("O", grp["opens"]), ("C", grp["closes"]), ("X", grp["breaks"])):
                for t in s:
                    F[t, col[f"{name}{g}"]] = 1
        return F
    return table


def _run(net, args, out_dir, timeout):
    r = subprocess.run([sys.executable, "-m", "tern", str(net), *args, str(out_dir)], capture_output=True, text=True,
                       cwd=ROOT, timeout=timeout, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:] + r.stdout[-2000:])
    return r.stdout


def export(out_dir, decl, V):
    """Build and export the front net (front_net.tern in the interpreter) and front.json (the declarations)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q = "".join("1" if g["quotes"] else "0" for g in decl["groups"])
    args = [str(V), str(decl["K"]), str(decl["J"]), str(len(decl["groups"])), q or "-", str(len(decl["dst"])),
            "1" if decl.get("bind") else "0", "1" if decl.get("ctx") else "0"]
    out = _run(NET, args, out_dir, 1800)
    (out_dir / "front.json").write_text(json.dumps(decl, indent=1) + "\n")
    return out


class FrontNet(CI.Circuit):
    """The front net's runner: tfs/circuit.py's, remembering the decoder it made last (a consumer's decoder made right
    after it, as tfs/model.py makes them in priority order, shares it: the front is stepped once per position)."""

    def __init__(self, d, features, V):
        super().__init__(d, features, V)
        self.cur = None

    def decoder(self):
        self.cur = N.Decoder(self)
        return self.cur

    def published(self, out, names):
        """{name: (T,)} of published wires from a forward's output."""
        return {n: out["vals"][self.names[n]] for n in names}


class FrontCircuit(CI.Circuit):
    """A consumer net's runner: its features F_<name> are filled at every position from the front net's published
    wires (forward: from the front's forward; the decoder: from the front's decoder, shared or its own)."""

    def __init__(self, d, features, V):
        super().__init__(d, features, V)
        self.imports = [(i, n[2:]) for i, n in enumerate(self.fnames) if n.startswith("F_")]
        self.imp_w = np.asarray(self.fw[[i for i, _ in self.imports]], I64)
        self.front = None
        self.front_w = None
        self._fv = None

    def attach(self, front):
        self.front = front
        self.front_w = np.array([front.names[n] for _, n in self.imports], I64)

    def forward(self, toks, virtual=None, front_out=None):
        assert self.front is not None, "a consumer net runs with its front net attached"
        fo = front_out if front_out is not None else self.front.forward(toks)
        self._fv = fo["vals"][self.front_w]
        return super().forward(toks, virtual)

    def inputs(self, toks):
        vals = super().inputs(toks)
        vals[self.imp_w] = self._fv
        return vals

    def decoder(self, front_dec=None):
        return FrontDecoder(self, front_dec)


class FrontDecoder(N.Decoder):
    def __init__(self, net, front_dec=None):
        super().__init__(net)
        fd = front_dec if front_dec is not None else getattr(net.front, "cur", None)
        self.fd = fd if fd is not None and len(fd.cols) == 0 else net.front.decoder()
        self.own = fd is not self.fd

    def step(self, tok):
        t = len(self.cols)
        if len(self.fd.cols) == t:                     # not stepped for this position yet (own, or shared and first)
            self.fd.step(tok)
        assert len(self.fd.cols) == t + 1, "the front decoder is out of step with its consumer"
        return super().step(tok)

    def _col(self, tok, t):
        v = super()._col(tok, t)
        v[self.net.imp_w, 0] = self.fd.cols[t][self.net.front_w]
        return v


class FrontTool:
    """tfs/tools.py's entry: no tokens, forces nothing; first in priority (stepped before every consumer). Its net is
    built from the toolset (spans, destinations, alphabets): the merge exports it with its toolset."""
    kind, priority, dirname = "front", -10, "front"
    S = 0

    @staticmethod
    def size(**_):
        return 0

    def __init__(self, lo, V, digits=None, user=2, end=4, K=K, J=J, **_):
        self.lo, self.V = lo, V
        self.digits = [list(map(int, d)) for d in digits] if digits else None
        self.user, self.end, self.K, self.J = int(user), int(end), int(K), int(J)
        self.net = None
        self.decl = None
        self.ts = None

    def bind(self, ts):
        self.ts = ts
        if self.decl is None:
            self.decl = declare(ts, self.digits, self.user, self.end, self.K, self.J)

    def config(self):
        out = {"user": self.user, "end": self.end, "K": self.K, "J": self.J}
        if self.digits:
            out["digits"] = self.digits
        return out

    def tokens(self):
        return []

    def reserved(self):
        return []

    def export(self, d):
        assert self.ts is not None, "the front net is exported with its toolset"
        self.decl = declare(self.ts, self.digits, self.user, self.end, self.K, self.J)
        return export(d, self.decl, self.V)

    def load(self, d):
        self.decl = json.loads((Path(d) / "front.json").read_text())
        self.net = FrontNet(d, features(self.decl), self.V)
        return self.net

    def spec(self):
        return Spec(self.decl)


class EchoFrontTool:
    """The echo on the front net: the echo's tokens, spec, priority and declarations (tfs/echo.py); the net
    examples/wire/echo_front_net.tern imports the front's span and quoting wires."""
    kind, priority, dirname = "echo_front", EC.EchoTool.priority, "echo_front"
    S = EC.S

    @staticmethod
    def size(**_):
        return EC.S

    def __init__(self, lo, V, **_):
        self.lo, self.V = lo, V
        self.lay = EC.Layout(lo)
        self.S = self.lay.S
        self.net = None
        self.decl = None
        self.ts = None

    def bind(self, ts):
        self.ts = ts
        fr = ts.get("front")
        assert fr is not None, "echo_front needs the front net in its toolset"
        if self.decl is None:
            self.decl = EC.declare(ts, self.lay)
        for a, b in zip(self.decl["groups"], fr.decl["groups"]):
            assert a["opens"] == b["opens"] and a["closes"] == b["closes"] and a["breaks"] == b["breaks"], \
                "the echo's groups must be the front net's"
        assert len(self.decl["groups"]) == len(fr.decl["groups"])
        if self.net is not None and fr.net is not None:
            self.net.attach(fr.net)

    def config(self):
        return {}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def echo_spans(self):
        return None

    def export(self, d):
        assert self.ts is not None
        self.decl = EC.declare(self.ts, self.lay)
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        out = _run(ECHO_NET, [str(self.lo), str(self.V), str(len(self.decl["groups"]))], d, 600)
        (d / "echo.json").write_text(json.dumps(self.decl, indent=1) + "\n")
        return out

    def load(self, d):
        self.decl = json.loads((Path(d) / "echo.json").read_text())
        assert self.decl["lo"] == self.lo
        self.net = FrontCircuit(d, EC.features(self.decl), self.V)
        return self.net

    def spec(self):
        return EC.Spec(self.decl)
