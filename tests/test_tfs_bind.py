"""The bind tool (tfs/bind.py, examples/wire/bind_net.tern, docs/tools_unified.md "Operand binding"): the compiled
net against its spec on skeletons with references to the question's numbers and to the latest result, the expansion
in the destination's digit alphabet, errors (a missing number, a separator-less destination, too many slots), dead
and quoted skeletons, random sessions over the filesystem, the calculator, the list tool, the echo and bind (every
forced token the composite spec's or exactly silent; the net's reads exact where it fires), and the drivers' helper."""

import numpy as np
import pytest

from tfs import bind as BD
from tfs import tools as TL

V0 = 70
U, E, A = 2, 4, 3           # the toy's <|user|>, <|end|>, <|assistant|> (BindTool's defaults: ids 2 and 4)


@pytest.fixture(scope="module")
def ts(tmp_path_factory):
    d = tmp_path_factory.mktemp("bind_tools")
    plan = TL.Toolset.plan(V0, ["fs", "calc", "sort", "echo", "bind"])
    plan.export(d, log=lambda s: None)
    return TL.Toolset.load(d)


class Session:
    def __init__(self, ts):
        self.ts, self.specs, self.toks, self.nxt = ts, [t.spec() for t in ts.tools], [], None
        self.put([0])

    def emit(self, x):
        self.toks.append(int(x))
        got = [s.feed(int(x)) for s in self.specs]
        self.nxt = next((g for g in got if g is not None), None)

    def put(self, xs):
        for x in xs:
            self.emit(x)
            while self.nxt is not None:
                self.emit(self.nxt)
        return self

    def after(self, xs):
        """The forced tokens after writing xs (those between the written tokens included)."""
        n = len(self.toks)
        self.put(xs)
        return [t for t in self.toks[n:] if True][len(xs) - len(xs):][0:] if False else self.toks[n:]

    def user(self, *parts):
        """A user turn: parts are lists of ids (numbers in a tool's digits) or ints (words)."""
        ids = [U]
        for p in parts:
            ids += p if isinstance(p, list) else [p]
        return self.put(ids + [E, A])


def run(ts, toks):
    want = ts.forced(toks)
    outs = [t.net.forward(toks) for t in ts.tools]
    got = []
    for p in range(len(toks)):
        g = ts.arbitrate([(o["code"][p], o["fire"][p]) for o in outs])
        fire = sum(f for _, f in g)
        code = sum(c for c, _ in g)
        assert fire in (0, 1)
        if fire == 0:
            assert not np.any(code), f"position {p}: code without a fire"
            got.append(None)
        else:
            got.append(int(sum(1 << b for b in range(len(code)) if code[b] > 0)))
    return want, got, outs[[t.kind for t in ts.tools].index("bind")]


def test_declarations(ts):
    bd = ts.get("bind")
    d = bd.decl
    assert [t["kind"] for t in d["dst"]] == ["calc", "sort"]
    ca, so = ts.get("calc").lay, ts.get("sort").lay
    assert d["dst"][0]["own"] == ca.own and d["dst"][0]["sep"] is None and d["dst"][0]["closers"] == [ca.EQ]
    assert d["dst"][1]["sep"] == so.SEP and d["dst"][1]["closers"] == [so.GO]
    assert [g["tool"] for g in d["groups"]] == ["echo", "fs", "calc", "sort"]
    assert ca.own in d["digits"] and so.own in d["digits"]
    assert TL.spans_of(bd, {t.kind for t in ts.tools}) is None          # not echoable
    assert bd.priority > ts.get("fs").priority and bd.priority < ts.get("calc").priority


def test_examples(ts):
    ca, so, el, bl = (ts.get(k).lay for k in ("calc", "sort", "echo", "bind"))
    s = Session(ts)
    # "what is 27 + 13 ?" (numbers in the calculator's digits) -> <|bind|> <|calc|> <|arg_1|> <|calc_add|> <|arg_2|> <|calc_eq|>
    s.user(10, 11, ca.number(27), 12, ca.number(13), 13)
    skel = [bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.U[1], ca.EQ]
    got = s.after(skel)
    assert got == [*skel, bl.GO, *ca.call(27, "add", 13), *ca.number(40), ca.DONE]
    assert s.after([el.RES]) == [el.RES, *ca.number(40), el.END]                   # the echo sees the answer
    # the result reference: "times the last number" = 40 * 13
    skel2 = [bl.BIND, ca.CALC, bl.R[0], ca.MUL, bl.LAST, ca.EQ]
    assert s.after(skel2) == [*skel2, bl.GO, *ca.call(40, "mul", 13), *ca.number(520), ca.DONE]
    # the list: the question's numbers in the list tool's digits; sort all, then add the two smallest from the result
    s.user(14, so.call("sort", [9, 2, 5])[1:-1], 15, so.number(7))                # "sort 9 , 2 , 5 then 7"
    skel3 = [bl.BIND, so.opid["sort"], bl.ALL, so.GO]
    assert s.after(skel3) == [*skel3, bl.GO, *so.call("sort", [9, 2, 5, 7]), *so.answer([2, 5, 7, 9])]
    skel4 = [bl.BIND, ca.CALC, bl.R[0], ca.ADD, bl.R[1], ca.EQ]
    assert s.after(skel4) == [*skel4, bl.GO, *ca.call(2, "add", 5), *ca.number(7), ca.DONE]
    # a literal mixed in, written in the other tool's digits: translated
    skel5 = [bl.BIND, ca.CALC, bl.R[0], ca.SUB, *so.number(10), ca.EQ]
    assert s.after(skel5) == [*skel5, bl.GO, *ca.call(7, "sub", 10), ca.MINUS, *ca.number(3), ca.DONE]
    # <|arg_rall|> into a sort: reverse the latest result (an echo of it is a result too)
    s.put([el.RES])
    assert s.toks[-1] == el.END and s.toks[-2:-1] != [el.NONE]
    skel6 = [bl.BIND, so.opid["rev"], bl.RALL, so.GO]
    assert s.after(skel6)[-len(so.answer([3])):] == so.answer([3])                 # the echo held "-3": digits 3
    # init / tail: "sort 8 , 1 , 3 then times 4" -> the list is every number but the last; the #356 chain
    s.user(14, so.call("sort", [8, 1, 3])[1:-1], 15, ca.number(4))
    assert s.after([bl.BIND, so.opid["sort"], bl.INIT, so.GO])[-len(so.answer([1, 3, 8])):] == so.answer([1, 3, 8])
    assert s.after([bl.BIND, ca.CALC, bl.R[0], ca.ADD, bl.R[1], ca.EQ])[-2:] == [*ca.number(4), ca.DONE]
    assert s.after([bl.BIND, ca.CALC, bl.R[0], ca.MUL, bl.LAST, ca.EQ])[-3:] == [*ca.number(16), ca.DONE]
    # "count 3 in 8 , 1 , 3": the list is every number but the first, the argument the first
    s.user(16, ca.number(3), 17, so.call("sort", [8, 1, 3])[1:-1])
    got = s.after([bl.BIND, so.opid["count"], bl.TAIL, so.ARG, bl.U[0], so.GO])
    assert got[-len(so.answer([1])):] == so.answer([1]) and so.ARG in got[-12:]
    s.user(18, ca.number(9))
    assert s.after([bl.BIND, so.opid["sort"], bl.INIT, so.GO])[-1] == bl.ERR         # one number: init is empty
    # errors: a number that is not there, every number into a tool without a separator, too many slots
    s.user(16, ca.number(5), 17)
    assert s.after([bl.BIND, ca.CALC, bl.U[1], ca.ADD, bl.U[0], ca.EQ])[-1] == bl.ERR
    assert s.after([bl.BIND, ca.CALC, bl.ALL, ca.ADD, bl.U[0], ca.EQ])[-1] == bl.ERR
    assert s.after([bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.U[0], ca.ADD, bl.U[0], ca.ADD, bl.U[0], ca.ADD,
                    bl.U[0], ca.ADD, bl.U[0], ca.EQ])[-1] == bl.ERR                  # 13 slots > M = 12
    # a dead skeleton (a word inside): nothing forced, the call runs as written
    assert s.after([bl.BIND, 18, *ca.call(1, "add", 2)]) == [bl.BIND, 18, *ca.call(1, "add", 2), *ca.number(3), ca.DONE]
    # an opener that is not a destination's: error
    assert s.after([bl.BIND, bl.U[0], ca.EQ])[-1] == bl.ERR
    want, got, _ = run(ts, s.toks)
    assert want == got


def test_quoted(ts):
    """A stored text holding a skeleton: read back, the filesystem copies it and bind stays silent on the copied
    <|bind|> and closer; a <|bind|> echoed is quoted too."""
    fs, ca, el, bl = (ts.get(k).lay for k in ("fs", "calc", "echo", "bind"))
    s = Session(ts)
    s.user(10, ca.number(4), 11, ca.number(6))
    skel = [bl.BIND, ca.CALC, bl.U[0], ca.MUL, bl.U[1], ca.EQ]
    s.put([fs.WRITE, 5, fs.TEXT, *skel, fs.END])
    # (writing: the filesystem is silent inside a write, so the skeleton in the text ran: bind_go, the call, 24)
    stored = s.toks[s.toks.index(fs.TEXT) + 1:len(s.toks) - 2]
    assert stored[:len(skel)] == skel and bl.GO in stored
    n = len(s.toks)
    s.put([fs.READ, 5, fs.END])
    copied = s.toks[n + 3:]
    assert copied == [fs.DATA, *stored, fs.DONE]                                    # as stored, nothing new
    assert s.after([el.RES]) == [el.RES, *stored, el.END]                           # echoed: quoted again
    want, got, b = run(ts, s.toks)
    assert want == got
    r = n + 3 + 1 + stored.index(bl.BIND)
    assert b["vals"][ts.get("bind").net.names["inside"], r] == 1 and b["fire"][r] == 0


def random_session(ts, rng, n=10):
    fs, ca, so, el, bl = (ts.get(k).lay for k in ("fs", "calc", "sort", "echo", "bind"))
    s = Session(ts)
    words = [int(x) for x in range(5, 30) if x not in (U, E, A)]
    for _ in range(n):
        # a user turn with 0..4 numbers (in either tool's digits, some two-digit lists)
        parts = [int(rng.choice(words))]
        k = int(rng.integers(0, 5))
        for _ in range(k):
            if rng.random() < 0.3:
                parts.append(so.call("sort", [int(x) for x in rng.integers(0, 100, int(rng.integers(2, 4)))])[1:-1])
            else:
                parts.append((ca if rng.random() < 0.5 else so).number(int(rng.integers(0, 1000))))
            parts.append(int(rng.choice(words)))
        s.user(*parts)
        for _ in range(int(rng.integers(1, 4))):
            r = rng.random()
            refs = [*bl.U[:3], bl.LAST, bl.ALL, bl.INIT, bl.TAIL, *bl.R[:3], bl.RALL]
            lists = [bl.ALL, bl.INIT, bl.TAIL, bl.RALL, bl.U[0], bl.R[0]]
            if r < 0.35:                                                            # a calculator skeleton
                op = [ca.ADD, ca.SUB, ca.MUL, ca.DIV][int(rng.integers(4))]
                a = refs[int(rng.integers(len(refs)))] if rng.random() < 0.8 else None
                b = refs[int(rng.integers(len(refs)))] if rng.random() < 0.8 else None
                skel = [bl.BIND, ca.CALC, *([a] if a is not None else ca.number(int(rng.integers(0, 50)))), op,
                        *([b] if b is not None else so.number(int(rng.integers(1, 9)))), ca.EQ]
                if rng.random() < 0.1:
                    skel.insert(2, int(rng.choice(words)))                        # dead
                s.put(skel)
            elif r < 0.55:                                                          # a list skeleton
                op = so.opid[["sort", "desc", "rev", "min", "max", "kth"][int(rng.integers(6))]]
                skel = [bl.BIND, op, lists[int(rng.integers(len(lists)))]]
                if op == so.opid["kth"]:
                    skel += [so.ARG, refs[int(rng.integers(len(refs)))]]
                s.put(skel + [so.GO])
            elif r < 0.65:
                s.put(ca.call(int(rng.integers(0, 100)), ["add", "sub", "mul"][int(rng.integers(3))],
                              int(rng.integers(0, 100))))
            elif r < 0.75:
                text = [int(rng.choice(words)) for _ in range(int(rng.integers(0, 3)))]
                if rng.random() < 0.5:
                    text += [bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.U[1], ca.EQ]
                s.put([fs.WRITE, int(rng.choice(words)), fs.TEXT, *text, fs.END])
            elif r < 0.85:
                s.put([fs.READ, int(rng.choice(words)), fs.END])
            else:
                s.put([int(rng.choice(words)), el.RES])
            if rng.random() < 0.5:
                s.put([el.RES])
        s.put([E])
    return s.toks


def test_sessions(ts):
    bd = ts.get("bind")
    n = dict(go=0, err=0, dig=0, sep=0, lit=0)
    for seed in range(8):
        toks = random_session(ts, np.random.default_rng(seed))
        want, got, b = run(ts, toks)
        assert want == got, f"seed {seed}"
        sp = bd.spec()
        for p, t in enumerate(toks):
            f = sp.feed(t)
            if not b["fire"][p]:
                assert f is None
                continue
            names = bd.net.names
            for k, nm in (("go", "c_go"), ("err", "c_err"), ("dig", "c_dig"), ("sep", "c_sep"), ("lit", "c_lit")):
                n[k] += int(b["vals"][names[nm], p])
            for h in ("bind", "go", "closing", "dead", "slot0"):
                assert b["exact"][h][p], (seed, p, h)
            if b["vals"][names["c_dig"], p]:
                assert b["exact"]["src"][p], (seed, p)
    assert n["go"] > 20 and n["err"] > 5 and n["dig"] > 60 and n["sep"] >= 5 and n["lit"] > 30, n


def test_decoder(ts):
    toks = random_session(ts, np.random.default_rng(7), n=6)
    net = ts.get("bind").net
    f = net.forward(toks)
    d = net.decoder()
    for p, t in enumerate(toks):
        code, fire, _ = d.step(t)
        assert fire == f["fire"][p] and np.array_equal(code, f["code"][p])


def test_skeleton_helper():
    lay = BD.Layout(500)
    from tfs import calc as C
    ca = C.Layout(600)
    call = ca.call(27, "add", 13)
    sk = BD.skeleton(lay, call, {(1, 3): lay.U[0], (4, 6): lay.U[1]})
    assert sk == [lay.BIND, ca.CALC, lay.U[0], ca.ADD, lay.U[1], ca.EQ]
    assert lay.tokens()[0] == "<|bind|>" and lay.tokens()[22:24] == ["<|bind_go|>", "<|bind_err|>"]
    assert lay.tokens()[lay.INIT - 500] == "<|arg_init|>" and lay.tokens()[lay.R[2] - 500] == "<|arg_r3|>"
    assert len(lay.tokens()) == BD.S == lay.S


def test_padding_must_not_hold_a_tool_block():
    """A tool placed on former padding ids (scripts/research_tools/bind_step.py: the bind block on a native package's
    padding) must be removed from the padding: the decoder masks every padding id at the readout, so a block left in
    the padding list is unwritable by the model. Toolset refuses the overlap; the trimmed padding is accepted."""
    from tfs import calc as C
    v0, V = 70, 200
    calc = TL.KINDS["calc"](v0, V, v0=v0)
    pad = list(range(v0 + C.S, V))                                       # the ids after the calculator: padding
    lo = v0 + C.S                                                        # the bind block on the first padding ids
    bl = TL.KINDS["bind"](lo, V, v0=v0)
    with pytest.raises(ValueError, match="overlaps a tool block"):
        TL.Toolset(v0, [calc, bl], V=V, padding=pad)
    ts = TL.Toolset(v0, [calc, bl], V=V, padding=[p for p in pad if not lo <= p < lo + BD.S])
    assert ts.get("bind").lo == lo and ts.M[lo] == 0 and ts.M[lo + BD.S] == -1     # <|bind|> writable, padding masked
    # a step merged with the 24-token first block (M4's: a tools.json entry with S = 24 and no dims) keeps that
    # layout: its padding past the 24 ids is no overlap, and its references are the first block's only
    e = {"kind": "bind", "lo": lo, "S": 24, "dir": "bind", "user": 2, "end": 4}
    old = TL.KINDS["bind"](lo, V, **TL._cfg(e), v0=v0)
    assert old.S == 24 and len(old.tokens()) == 24 and old.lay.KU == 8 and old.lay.J == 0 and not old.lay.C
    assert old.config()["ku"] == 8 and old.config()["j"] == 0
    ts_old = TL.Toolset(v0, [calc, old], V=V, padding=[p for p in pad if not lo <= p < lo + 24])
    assert ts_old.M[lo + 21] == 0 and ts_old.M[lo + 23] == -1 and ts_old.M[lo + 24] == -1   # rall, err, padding
    assert BD.dims_for(BD.S) == {"ku": BD.KU, "j": BD.J, "kc": BD.KC} and BD.BindTool.size() == BD.S
    with pytest.raises(ValueError):
        BD.dims_for(30)


def test_second_block_slots_and_call_references(ts):
    """The widened layout: question slots 9..16 and <|arg_c{j}_{k}|> (number k of the j-th result span since the
    user turn), on the net and the spec; the first block's ids and meanings unchanged."""
    ca, so, el, bl = (ts.get(k).lay for k in ("calc", "sort", "echo", "bind"))
    assert bl.GO == bl.lo + 22 and bl.ERR == bl.lo + 23 and bl.U[8] == bl.lo + 24 and bl.C[0][0] == bl.lo + 32
    s = Session(ts)
    nums = [11, 22, 33, 44, 55, 66, 77, 88, 99, 123, 7]
    parts = [10]
    for n in nums:
        parts += [ca.number(n), 11]
    s.user(*parts)                                                      # eleven numbers in the question
    got = s.after([bl.BIND, ca.CALC, bl.U[8], ca.ADD, bl.U[10], ca.EQ])     # the 9th + the 11th
    assert got[-4:] == [*ca.number(106), ca.DONE]
    got = s.after([bl.BIND, so.opid["sort"], bl.INIT, so.GO])          # all but the last: ten numbers
    assert got[-len(so.answer(sorted(nums[:-1]))):] == so.answer(sorted(nums[:-1]))
    # call references: call 1 = the calc (106), call 2 = the sort (11, 22, ..); call 3 reads call 2's 2nd x call 1's 1st
    got = s.after([bl.BIND, ca.CALC, bl.C[1][1], ca.MUL, bl.C[0][0], ca.EQ])
    assert got[-len(ca.number(22 * 106)) - 1:] == [*ca.number(22 * 106), ca.DONE]
    assert s.after([bl.BIND, ca.CALC, bl.C[3][0], ca.ADD, bl.U[0], ca.EQ])[-1] == bl.ERR    # no call 4 yet
    assert s.after([bl.BIND, ca.CALC, bl.C[0][1], ca.ADD, bl.C[1][1], ca.EQ])[-1] == bl.ERR  # call 1 has one number
    # an echo is not a call: after it call 3 is still the multiplication
    s.put([el.RES])
    got = s.after([bl.BIND, ca.CALC, bl.C[2][0], ca.SUB, bl.U[1], ca.EQ])
    assert got[-len(ca.number(22 * 106 - 22)) - 1:] == [*ca.number(22 * 106 - 22), ca.DONE]
    # a new user turn restarts the count
    s.user(12, ca.number(5), 13, ca.number(6))
    assert s.after([bl.BIND, ca.CALC, bl.C[0][0], ca.ADD, bl.U[0], ca.EQ])[-1] == bl.ERR
    s.put(ca.call(5, "add", 6))
    assert s.after([bl.BIND, ca.CALC, bl.C[0][0], ca.MUL, bl.U[1], ca.EQ])[-3:] == [*ca.number(66), ca.DONE]
    want, got, b = run(ts, s.toks)
    assert want == got
    names = ts.get("bind").net.names
    for p, t in enumerate(s.toks):
        if b["fire"][p] and b["vals"][names["c_dig"], p]:
            assert b["exact"]["src"][p], p
