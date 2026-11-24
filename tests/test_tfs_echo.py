"""The echo tool (docs/tfs_echo.md): the compiled net examples/wire/echo_net.tern against its spec tfs/echo.py, the
span declarations of tfs/tools.py, quoting and priority, and the SFT drivers' restatements.

At every position of random sessions (the filesystem, the calculator, the list tool and the echo, every forced token
followed) the composed nets force exactly the composite spec's token or are silent (code and fire exactly 0); the
echo's hard reads are exact where it fires; what the echo forces is always a token of the span it copies, or its own
end / none (never a call or reserved token that was not in the span); a <|result|> that the filesystem copies out of a
stored text is quoted: the echo stays silent on it, although it is first in priority."""

import numpy as np
import pytest

from tfs import calc as C
from tfs import echo as EC
from tfs import sort as SO
from tfs import tools as TL

V0 = 70


@pytest.fixture(scope="module")
def ts(tmp_path_factory):
    """fs, calc, sort and the echo in one toolset, nets exported and loaded (no hybrid)."""
    d = tmp_path_factory.mktemp("echo_tools")
    plan = TL.Toolset.plan(V0, ["fs", "calc", "sort", "echo"])
    plan.export(d, log=lambda s: None)
    return TL.Toolset.load(d)


def run(ts, toks):
    """(composite spec per position, composed (token or None) per position, the echo's forward)."""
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
    return want, got, outs[[t.kind for t in ts.tools].index("echo")]


class Session:
    """A transcript with every forced token followed (the composite spec)."""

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

    def after(self, x):
        """The forced tokens after writing x."""
        n = len(self.toks)
        self.put([x])
        return self.toks[n + 1:]


def random_session(ts, rng, n=12):
    fs, ca, so, el = (ts.get(k).lay for k in ("fs", "calc", "sort", "echo"))
    s = Session(ts)
    paths = [[5], [6, 7], [8]]
    for _ in range(n):
        r = rng.random()
        if r < 0.2:
            s.put(SO.random_call(so, rng, 0.15, 5))
        elif r < 0.35:
            call = ca.call(C.operand(rng, int(rng.integers(1, 4))), ["add", "sub", "mul", "div"][int(rng.integers(4))],
                           C.operand(rng, int(rng.integers(1, 4))))
            s.put(call if rng.random() > 0.15 else call[:2] + [ca.EQ])
        elif r < 0.5:
            text = [int(x) for x in rng.integers(1, 30, int(rng.integers(0, 4)))]
            if rng.random() < 0.5:
                text.insert(int(rng.integers(len(text) + 1)), el.RES)
            if rng.random() < 0.3:
                text += SO.random_call(so, rng, 0.15, 3)
            s.put([fs.WRITE, *paths[int(rng.integers(3))], fs.TEXT, *text, fs.END])
        elif r < 0.65:
            s.put([fs.READ, *paths[int(rng.integers(3))], fs.END])
        elif r < 0.7:
            s.put([fs.LIST, fs.END])
        else:
            s.put([int(x) for x in rng.integers(1, 30, int(rng.integers(0, 3)))] + [el.RES])
    return s.toks


def test_declarations(ts):
    """Group 0 is the echo's own; the filesystem quotes; the list tool's and calculator's spans are their answers."""
    ec = ts.get("echo")
    g = {x["tool"]: x for x in ec.decl["groups"]}
    assert ec.decl["groups"][0]["tool"] == "echo"
    fs, ca, so = ts.get("fs").lay, ts.get("calc").lay, ts.get("sort").lay
    assert g["fs"]["opens"] == [fs.DATA] and g["fs"]["closes"] == [fs.DONE] and g["fs"]["quotes"]
    assert fs.ITEM0 in g["fs"]["breaks"] and fs.LIST in g["fs"]["breaks"]
    assert g["calc"]["opens"] == [ca.EQ] and g["calc"]["closes"] == [ca.DONE] and ca.ERR in g["calc"]["breaks"]
    assert g["sort"]["opens"] == [so.GO] and g["sort"]["closes"] == [so.DONE] and not g["sort"]["quotes"]
    em = set(ec.decl["emark"])
    assert ca.ERR in em and so.ERR in em and fs.NONE in em and fs.DONE in em and ec.lay.END in em
    assert so.GO not in em and fs.DATA not in em and ca.EQ not in em


def test_examples(ts):
    fs, ca, so, el = (ts.get(k).lay for k in ("fs", "calc", "sort", "echo"))
    s = Session(ts)
    assert s.after(el.RES) == [el.NONE]                                     # nothing yet
    ans = s.put(so.call("sort", [31, 7, 31], None)).toks
    span = ans[ans.index(so.GO) + 1:-1]
    assert s.after(el.RES) == [*span, el.END]                               # the list tool's answer
    assert s.after(el.RES) == [*span, el.END]                               # an echo's result is its copy
    s.put([ca.CALC, ca.own[5], ca.SUB, ca.own[1], ca.own[7], ca.EQ])
    assert s.after(el.RES) == [ca.MINUS, ca.own[1], ca.own[2], el.END]       # 5 - 17 = -12
    s.put([ca.CALC, ca.own[1], ca.DIV, ca.own[0], ca.EQ])                  # an error: no span
    assert s.toks[-1] == ca.ERR and s.after(el.RES) == [el.NONE]
    assert s.after(el.RES) == [el.NONE]                                     # the echo of none is none
    s.put([fs.WRITE, 5, fs.TEXT, 9, 10, 11, fs.END])                        # a write's ack: no span
    assert s.after(el.RES) == [el.NONE]
    s.put([fs.READ, 5, fs.END])
    assert s.after(el.RES) == [9, 10, 11, el.END]                           # the file's text
    s.put([fs.LIST, fs.END])                                                # a list ends with done too: broken
    assert s.after(el.RES) == [el.NONE]
    s.put([fs.WRITE, 6, fs.TEXT, fs.END, fs.READ, 6, fs.END])               # an empty file: an empty span
    assert s.after(el.RES) == [el.END]
    want, got, _ = run(ts, s.toks)
    assert want == got


def test_quoted_result(ts):
    """A stored text holding <|result|>: read back, the filesystem copies it and the echo (first in priority) stays
    silent on the copied <|result|>; the span then holds a <|result|>, so echoing it is refused."""
    fs, so, el = (ts.get(k).lay for k in ("fs", "sort", "echo"))
    s = Session(ts)
    s.put(so.call("min", [4, 2], None))
    s.put([fs.WRITE, 5, fs.TEXT, 9, el.RES, 10, fs.END])
    # (writing: the filesystem is silent inside a write, so the echo answered the <|result|> in the text)
    stored = s.toks[s.toks.index(fs.TEXT) + 1:len(s.toks) - 2]
    assert stored[:2] == [9, el.RES] and el.END in stored
    s.put([fs.READ, 5, fs.END])
    assert s.toks[-len(stored) - 2:] == [fs.DATA, *stored, fs.DONE]          # copied as it is, nothing echoed
    assert s.after(el.RES) == [el.NONE]                                     # a span with a <|result|>: refused
    want, got, e = run(ts, s.toks)
    assert want == got
    r = s.toks.index(fs.DATA)
    q = s.toks.index(el.RES, r)
    assert e["vals"][ts.get("echo").net.names["live"], q] == 0 and e["fire"][q] == 0


def test_priority(ts):
    """The echo copies a stored text that holds a list call (and its answer): at the copied <|sort_go|> the list tool
    fires too, and the echo wins (no tool runs on echoed text)."""
    fs, so, el = (ts.get(k).lay for k in ("fs", "sort", "echo"))
    s = Session(ts)
    s.put([fs.WRITE, 5, fs.TEXT, *so.call("max", [3, 8], None), fs.END, fs.READ, 5, fs.END])
    text = s.toks[s.toks.index(fs.DATA) + 1:-1]
    assert so.GO in text
    assert s.after(el.RES) == [*text, el.END]
    toks = s.toks
    outs = {t.kind: t.net.forward(toks) for t in ts.tools}
    r = len(toks) - len(text) - 2
    g = r + text.index(so.GO) + 1                                           # the copied <|sort_go|>
    assert outs["sort"]["fire"][g] == 1 and outs["echo"]["fire"][g] == 1
    want, got, _ = run(ts, toks)
    assert want == got and got[g] == toks[g + 1]


def test_sessions(ts):
    """Random sessions: the nets equal the composite spec at every position, the echo's reads exact where it fires,
    and every token the echo forces is in the span it copies or its own end / none."""
    el, ec = ts.get("echo").lay, ts.get("echo")
    n = {"echo": 0, "copy": 0, "none": 0}
    # 20 sessions: one copies 0-19 tokens (most <|result|>s follow an ack, an error or no result: none); 10 copied 34
    for seed in range(20):
        toks = random_session(ts, np.random.default_rng(seed))
        want, got, e = run(ts, toks)
        assert want == got, f"seed {seed}"
        sp = ec.spec()
        for p, t in enumerate(toks):
            f = sp.feed(t)
            if not e["fire"][p]:
                assert f is None
                continue
            n["echo"] += 1
            cc = e["vals"][ec.net.names["c_copy"], p]
            for h in ("result", "result_mark") + (("echo_src",) if cc else ()):
                assert e["exact"][h][p], (seed, p, h)
            if f in (el.END, el.NONE):
                n["none"] += int(f == el.NONE)
                continue
            r, _, span = sp.cur
            assert f in span and f == span[p - r]            # a token of the copied span, at its offset
            n["copy"] += 1
    assert n["copy"] > 50 and n["none"] > 10


def test_no_new_tool_tokens(ts):
    """Whatever the context, the echo's output is the span's tokens (in order) and <|result_end|>, or
    <|result_none|>: it cannot produce a call or a reserved token the span did not hold."""
    el = ts.get("echo").lay
    decl = ts.get("echo").decl
    for seed in range(10):
        toks = random_session(ts, np.random.default_rng(100 + seed))
        out = EC.forced(decl, toks)
        r = None
        for p, f in enumerate(out):
            if toks[p] == el.RES:
                r = p
            if f is None or f in (el.END, el.NONE):
                continue
            span = EC.span_before(decl, toks, r)
            assert span is not None and f == span[p - r]


def test_decoder(ts):
    """The incremental decoder equals the teacher-forced forward."""
    toks = random_session(ts, np.random.default_rng(7), n=8)
    ec = ts.get("echo").net
    f = ec.forward(toks)
    d = ec.decoder()
    for p, t in enumerate(toks):
        code, fire, _ = d.step(t)
        assert fire == f["fire"][p] and np.array_equal(code, f["code"][p])


def test_undeclared(tmp_path, monkeypatch):
    """A tool without a declared span can't be echoed: after its answer <|result|> forces <|result_none|>, never an
    older tool's span."""
    monkeypatch.setitem(TL.SPANS, "sort", lambda t, kinds: None)
    plan = TL.Toolset.plan(V0, ["fs", "sort", "echo"])
    decl = plan.get("echo").decl
    assert [g["tool"] for g in decl["groups"]] == ["echo", "fs"]
    fs, so, el = (plan.get(k).lay for k in ("fs", "sort", "echo"))
    s = Session(plan)
    s.put([fs.WRITE, 5, fs.TEXT, 9, fs.END, fs.READ, 5, fs.END])
    assert s.after(el.RES) == [9, el.END]
    s.put(so.call("sort", [2, 1], None))
    assert s.after(el.RES) == [el.NONE]


def test_restate():
    el = EC.Layout(500)
    ids, mask = EC.restate(el, [7, 8])
    assert ids == [500, 7, 8, 501] and mask == [1, 0, 0, 0]
    assert EC.strip(el, [3, 500, 7, 8, 501, 4]) == [3, 7, 8, 4]
    assert EC.classify(el, [3, 500, 7, 8, 501], [7, 8], [7, 8]) == "ok"
    assert EC.classify(el, [3, 7, 8], [7, 8], [7, 8]) == "no_result"
    assert EC.classify(el, [3, 500, 502], [7, 8], [7, 8]) == "none"
    assert EC.classify(el, [3, 500, 7, 9, 501], [7, 8], [7, 9]) == "tool_input"
    assert EC.classify(el, [3, 500, 5, 501], [7, 8], [7, 9]) == "wrong_span"


def test_sft_turns():
    """The drivers restate through the echo: the model writes <|result|>, the span and <|result_end|> are forced."""
    from tfs import vm as VM
    from tfs import vm_sft
    el = EC.Layout(600)
    lay = VM.Layout(500)
    tm = {"user": 1, "assistant": 2, "end": 3}
    enc = {" what is sum": [10, 11, 12], " ?": [13], " is": [14], " .": [15], " i do not know .": [16]}.get
    _, reply, mask = vm_sft.turn(lay, lambda s: enc(s) or [17], tm, "sum", (4,), elay=el)
    r = reply.index(el.RES)
    assert reply[r - 1] == 14 and mask[r] == 1
    end = reply.index(el.END)
    assert reply[r + 1:end] == lay.number(10) and all(m == 0 for m in mask[r + 1:end + 1])
    assert reply[end + 1:] == [15, 3] and mask[end + 1:] == [1, 1]


SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("echo_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, D, NL, _, F = SMALL[:5]
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    for _ in range(2):
        w = rng.integers(0, V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00002"
    G.save_trainer(tr, src)
    mid = d / "fs" / "step_00002"
    M.merge(src, mid, log=lambda s: None, tools=["fs", "sort"])
    out = d / "echo" / "step_00002"
    M.merge(mid, out, log=lambda s: None, tools=["echo"])
    return mid, out


def test_merged_silent_and_forced(merged):
    """The echo added to a merged step: the old tokens' logits bit for bit, the other tools' nets unchanged; where no
    tool fires every token a model may write has the base logit and every reserved token (the echo's end / none
    included) is B nb lower; where one fires the composite spec's token is the argmax by more than B."""
    from tern import intref as R
    from tfs import merge as M
    from tfs import model as FM
    mid, out = merged
    assert M.check(mid, out, k=3) > 0
    for k in ("tfs", "sort"):
        for f in (mid / k).iterdir():
            assert f.read_bytes() == (out / k / f.name).read_bytes(), f"{k}/{f.name} changed"
    m = FM.ToolModel(out)
    ts = m.tools
    el, so, fs = ts.get("echo").lay, ts.get("sort").lay, ts.get("fs").lay
    s = Session(ts)
    s.put(so.call("desc", [5, 12, 3], None) + [el.RES, 9])
    s.put([fs.WRITE, 5, fs.TEXT, 9, el.RES, fs.END, fs.READ, 5, fs.END, el.RES, 4, el.RES])
    toks = s.toks
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    assert res[el.END] and res[el.NONE] and not res[el.RES]
    n = 0
    for p, t in enumerate(toks):
        lg = d.step(t)
        base = d.last[0]
        if want[p] is None:
            assert all(f == 0 for _, f in d.outs.values())
            assert np.array_equal(lg[~res], base[~res])
            assert np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32))
        else:
            assert int(np.argmax(lg)) == want[p]
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            n += int(d.outs["echo"][1] == 1)
    assert n > 5
