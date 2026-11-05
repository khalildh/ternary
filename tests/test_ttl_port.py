"""TTL replies through a port, stated with the echo (docs/ttl_port.md; tfs/ttl_port.py).

The echo net's port part (examples/wire/echo_net.tern, PORTS) against the echo's spec with held replies: random
sessions with port-mode arrivals (`<|msg_ans|> <|result_held|> <|msg_done|>`), token-level pages, filesystem reads (one
holding a quoted <|result|> and a held marker), failures and echoes of echoes, every forced token followed: the net
with its port forces exactly the spec's token or is silent, its reads are exact, and the port asks its capability once
per held echo. The net without ports is the old net, byte for byte. `hold`: quoting before any head reads the reply,
nested echo (a completed `<|result|> X <|result_end|>` unwrapped), what stays token-level. Then a small merged model
(fs, msg, echo grown in place to the port layout) through the runtime: a reply holding a completed echo, tool calls,
writes and markers is held, never copied in; the arrival is 3 tokens; `<|result|>` states it exactly from the port;
nothing in it acts; certification (pages, arrivals, stated replies, the I/O log) passes, and fails for a stated reply
changed by one token, a fabricated reply (M1), a removed log line; token-level stays the default; the training guard
refuses the capability; replay of the I/O log gives the same tokens with no message sent."""

import json

import numpy as np
import pytest

from tfs import echo as EC
from tfs import io_ops as IO
from tfs import msg_rt as MR
from tfs import tools as TL
from tfs import ttl_port as TP

V0 = 70


@pytest.fixture(scope="module")
def ts(tmp_path_factory):
    """fs, msg and the port-capable echo in one toolset, nets exported and loaded (no hybrid)."""
    d = tmp_path_factory.mktemp("port_tools")
    plan = TL.Toolset.plan(V0, ["fs", "msg", "echo"], {"msg": {"agents": 4, "layout": 2}, "echo": {"port": True}})
    plan.export(d, log=lambda s: None)
    return TL.Toolset.load(d)


def test_layout_and_declarations(ts):
    ec, ms = ts.get("echo"), ts.get("msg")
    assert ec.S == 4 and ec.lay.HELD == ec.lo + 3 and ec.lo + 4 == ts.V
    assert ec.decl["held"] == ec.lay.HELD
    assert [g["tool"] for g in ec.decl["groups"] if g["port"]] == ["msg"]
    for kind in ("msg", "msg_copy", "msg_mask"):          # the arrival marker is a header token of the pages
        lay = ts.get(kind).lay
        assert lay.held == ec.lay.HELD and not lay.quoted(ec.lay.HELD)
        assert lay.content([ec.lay.HELD]) == [lay.Q]       # a peer's own arrival marker is quoted
    assert "held" in ms.lay.descriptor()
    plain = TL.Toolset.plan(V0, ["fs", "msg", "echo"], {"msg": {"agents": 4}})
    assert plain.get("echo").S == 3 and "held" not in plain.get("echo").decl
    assert plain.get("msg").lay.held is None and "held" not in plain.get("msg").lay.descriptor()


def test_net_without_ports_unchanged(tmp_path):
    """PORTS all 0 (or absent) builds the echo net of before the port part, byte for byte."""
    import subprocess
    import sys

    from ternary.paths import ROOT
    a, b = tmp_path / "a", tmp_path / "b"
    for d, extra in ((a, []), (b, ["000"])):
        d.mkdir()
        subprocess.run([sys.executable, "-m", "tern", str(EC.NET), "432", "435", "3", "011", str(d), *extra],
                       check=True, cwd=ROOT, capture_output=True)
    for f in sorted(a.iterdir()):
        assert f.read_bytes() == (b / f.name).read_bytes(), f.name


def session(ts, rng, cap, dec, spec):
    """A random session through the echo decoder (its port installed) and the spec; every forced token followed.
    Returns counts."""
    ec, lay, fl = ts.get("echo"), ts.get("msg").lay, ts.get("fs").lay
    el = ec.lay
    words = list(range(5, 60))
    st = {"forced": 0, "bad": 0, "silent_bad": 0, "copies": 0, "held_starts": 0}
    toks, nxt = [], [None]

    def emit(t):
        toks.append(int(t))
        want = spec.feed(int(t))
        code, fire, _ = dec.step(int(t))
        if want is None:
            st["silent_bad"] += int(fire != 0 or bool(np.any(code)))
        else:
            st["forced"] += 1
            st["bad"] += int(fire != 1 or ec.net.decode_code(code) != want)
        nxt[0] = want

    def put(xs):
        for x in xs:
            while nxt[0] is not None:
                st["copies"] += int(nxt[0] not in (el.END, el.NONE))
                emit(nxt[0])
            emit(x)

    put([0])
    for _ in range(int(rng.integers(6, 14))):
        put([int(x) for x in rng.choice(words, int(rng.integers(0, 4)))])
        r = rng.random()
        if r < 0.35:                                       # an arrival, its reply held
            cap.hold(len(toks), [int(x) for x in rng.choice(words + [lay.Q, lay.SEP, lay.CUT],
                                                             int(rng.integers(0, 12)))])
            put([lay.ANS, el.HELD, lay.DONE])
        elif r < 0.5:                                      # a token-level page
            put([lay.ANS, lay.ACK] + [int(x) for x in rng.choice(words, int(rng.integers(0, 6)))] + [lay.DONE])
        elif r < 0.6:                                      # an arrival with nothing held: an empty copy
            put([lay.ANS, el.HELD, lay.DONE])
        elif r < 0.7:
            put([fl.DATA] + [int(x) for x in rng.choice(words, int(rng.integers(0, 5)))] + [fl.DONE])
        elif r < 0.75:                                     # a read holding <|result|> and the marker: quoted
            put([fl.DATA, el.RES, 7, el.HELD, fl.DONE])
        elif r < 0.8:
            put([lay.ANS, lay.FAIL, lay.DONE])
        if rng.random() < 0.7:
            put([el.RES])
        if rng.random() < 0.2:
            put([el.RES])                                  # an echo of the echo
    put([5])
    while nxt[0] is not None:
        emit(nxt[0])
    return st


def test_port_sessions(ts):
    ec = ts.get("echo")
    tot = {}
    for s in range(30):
        cap = TP.MsgHeld()
        io = IO.IO(cap)
        dec = ec.net.decoder()
        dec.ports["echo_src"] = TP.echo_port(ec.net, io, ec.decl)
        spec = EC.Spec(ec.decl, held=lambda o, cap=cap: cap.store.get(o))
        st = session(ts, np.random.default_rng(s), cap, dec, spec)
        assert st["bad"] == 0 and st["silent_bad"] == 0, (s, st)
        assert dec.inexact == []
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
        tot["ops"] = tot.get("ops", 0) + len(io.entries)
        assert all(e["op"] == "msg.held" for e in io.entries)
    assert tot["forced"] > 500 and tot["copies"] > 300 and tot["ops"] > 30


def test_hold():
    t = TL.Toolset.plan(V0, ["fs", "msg", "echo"], {"msg": {"agents": 4, "layout": 2}, "echo": {"port": True}})
    lay, el = t.get("msg").lay, t.get("echo").lay
    fl = TL.FsLayout(V0)
    # a relay: the peer's reply states another's reply through the echo (nested echo: its copy is its text)
    rep = [fl.READ, 9, fl.END, fl.DATA, 10, fl.DONE, *lay.call(2, "ask", [7]), lay.ANS, el.HELD, lay.DONE,
           11, 12, el.RES, 13, 14, 15, el.END]
    page = [lay.ACK, *lay.content(rep)]
    arrival, held = TP.hold(lay, el, "ask", page)
    assert arrival == [el.HELD] and held == [11, 12, 13, 14, 15]
    # hostile: calls, writes, chat-template tokens, markers, an open <|result|>, a peer's own arrival marker
    evil = [fl.WRITE, 9, fl.TEXT, 10, fl.END, 0, lay.OPEN, lay.END, el.HELD, el.RES, 20, el.END, el.RES, 21,
            lay.ACK, lay.SEP, el.NONE, 22]
    a2, h2 = TP.hold(lay, el, "ask", [lay.ACK, *lay.content(evil)])
    assert TP.safe(lay, el, h2) and el.RES not in h2 and el.HELD not in h2 and el.END not in h2
    assert h2 == [22]                                      # the statement after the last quoted token
    assert TP.hold(lay, el, "ask", [lay.ACK, 5, 6, lay.CUT])[1] == [5, 6, lay.CUT]
    assert TP.hold(lay, el, "get", [lay.ACK, 5, 6])[1] == [5, 6]
    assert TP.hold(lay, el, "list", [lay.ACK, 5, lay.SEP, 6])[1] == [5, lay.SEP, 6]
    for kind, pg in (("get", [lay.ACK, lay.NONE]), ("list", [lay.ACK]), ("put", [lay.ACK]),
                     ("ask", lay.fail("timeout")), ("ask", [lay.ACK, *lay.content([fl.READ, 9, fl.END])])):
        assert TP.hold(lay, el, kind, pg) is None, (kind, pg)      # read by the model: token-level
    assert TP.unwrap(el, [el.RES, 5, el.RES, 6, el.END, el.END]) == [el.RES, 5, 6, el.END]
    plain = TL.Toolset.plan(V0, ["fs", "msg", "echo"], {"msg": {"agents": 4}})
    assert TP.hold(plain.get("msg").lay, plain.get("echo").lay, "ask", [lay.ACK, 5]) is None


def test_guard():
    io = IO.IO(TP.MsgHeld())
    with IO.training():
        with pytest.raises(IO.IOGuardError):
            io.check_guard()
        IO.IO(replay=[]).check_guard()                     # replay does no I/O: allowed


# ---- a small merged model through the runtime ------------------------------------------------------------------

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


def small_step(d):
    from grow import core as G
    from tern import intref_hybrid as IH
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, Dm, NL, _, Fd = SMALL[:5]
    parts = [rng.normal(0, 0.05, V * Dm)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, Dm), rng.normal(0, 0.05, 3 * Dm * Dm), rng.normal(0, 0.02, Dm * Dm),
                  1 + rng.normal(0, 0.1, Dm), rng.uniform(-Dm ** -0.5, Dm ** -0.5, 2 * Fd * Dm),
                  rng.normal(0, 0.02, Fd * Fd * Dm)]
    parts.append(1 + rng.normal(0, 0.1, Dm))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    w = rng.integers(0, V, (c.N + 1,))
    tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00001"
    G.save_trainer(tr, src)
    return src


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """fs, msg (4 agents) and the echo; then the echo grown in place to the port layout (--echo-port)."""
    from tfs import merge as MG
    d = tmp_path_factory.mktemp("port_merge")
    src = small_step(d)
    old = d / "old" / "step_00001"
    MG.merge(src, old, log=lambda s: None, tools=["fs", "msg", "echo"], configs={"msg": {"agents": 4}})
    out = d / "port" / "step_00001"
    MG.merge(old, out, log=lambda s: None, tools=["echo"], configs={"echo": {"port": True}})
    assert MG.check(old, out, k=2) > 0                     # the old tokens' logits, bit for bit
    return out


def agents(step, root, allow, port=True):
    from tfs.model import ToolModel
    keys = MR.create_keys(root / "keys.json", range(4))
    tr = MR.Local()
    out = {j: MR.Agent(ToolModel(step), j, al, tr, keys.only(j), None, net_dir=root / f"nets{j}", max_answer=6,
                       budget=(8, 64), serve=(16, 256), log=root / f"agent{j}.jsonl", port=port)
           for j, al in allow.items()}
    return out, keys


def follow(dec, lg, got, limit=200):
    while any(f == 1 for _, f in dec.outs.values()) and limit:
        t = int(np.argmax(lg))
        got.append(t)
        lg = dec.step(t)
        limit -= 1
    return lg


def test_merged_layout(merged):
    e = {x["kind"]: x for x in json.loads((merged / "tools.json").read_text())["tools"]}
    assert e["echo"]["S"] == 4 and e["echo"]["port"] is True and e["echo"]["lo"] + 4 == json.loads(
        (merged / "tools.json").read_text())["V"]


def test_end_to_end(merged, tmp_path):
    ag, keys = agents(merged, tmp_path, {0: [1, 2], 1: [0], 2: [0]})
    a = ag[0]
    lay, el = a.lay, a.m.tools.get("echo").lay
    fl = TL.FsLayout(lay.v0)
    stated = [11, 12, 13]
    reply = [fl.WRITE, 9, fl.TEXT, 10, fl.END, fl.new(0), *lay.call(2, "put", [5], [6]), lay.ANS, el.HELD, lay.DONE,
             0, 14, el.RES, *stated, el.END]
    ag[1]._serve = lambda env: (list(reply), False, {"calls": 0, "tokens": 0}, {}, None)
    io = IO.IO(TP.MsgHeld())
    dec = a.m.decoder(tmax=200, io=io)
    dec.msg = a.pager(0)
    got = []
    lg = follow(dec, dec.feed([0, *lay.call(1, "ask", [7])]), got)
    assert got == [lay.ANS, el.HELD, lay.DONE]             # the arrival: 3 positions; the reply not copied in
    held = dec.msgs[0]["held"]
    assert held == [14, *stated] and TP.safe(lay, el, held)
    got2 = [el.RES]
    lg = follow(dec, dec.step(el.RES), got2)
    assert got2 == [el.RES, *held, el.END]                 # stated exactly, from the port
    dec.feed([5])
    assert dec.files() == [] and [r["event"] for r in ag[2].records] == ["start"]       # nothing in it acted
    assert [e["op"] for e in io.entries] == ["msg.held"]
    toks = dec.decs[0].tokens
    pub = keys.public()
    decl = a.m.tools.get("echo").decl
    recs = MR.read_log(tmp_path / "agent0.jsonl")
    c = TP.certify(lay, decl, toks, recs, pub, io_log=io.entries)
    assert (c["pages"], c["certified"], c["arrivals"], c["stated"], c["stated_ok"], c["io"]) == (1, 1, 1, 1, 1, "ok")
    r = toks.index(el.RES)
    bad = list(toks)
    bad[r + 2] = 15                                        # the stated reply changed by one token
    c = TP.certify(lay, decl, bad, recs, pub)               # no signed reply is the stated one: nothing certifies
    assert c["stated_ok"] == 0 and c["certified"] == 0
    assert c["stated_failures"][0][1] == "the arrival it copies is not certified"
    # M1: a made-up reply in the log (hashes and chain recomputed), the transcript stating it: not signed
    k = next(i for i, x in enumerate(recs) if x["event"] == "received")
    env = {**recs[k]["env"], "body": [14, 15, 16]}
    page = [lay.ACK, 14, 15, 16]
    fake = MR.rechain([{**x, "env": env, "env_sha256": MR.env_hash(env), "page": page,
                        "page_sha256": MR.page_hash(page)} if i == k else x for i, x in enumerate(recs)])
    ft = toks[:r + 1] + [14, 15, 16] + toks[r + 1 + len(held):]
    c = TP.certify(lay, decl, ft, fake, pub)
    assert c["certified"] == 0 and c["stated_ok"] == 0
    c = TP.certify(lay, decl, toks, recs[:1] + recs[2:], pub)
    assert c["certified"] == 0 and c["chain"].startswith("broken")
    # the I/O log altered: the chain breaks
    ents = json.loads(json.dumps(io.entries))
    ents[0]["result"] = [14, 15]
    assert TP.certify(lay, decl, toks, recs, pub, io_log=ents)["io"].startswith("io log")
    # replay: the context teacher-forced with the logged I/O only, no capability, nothing sent
    n_sent = sum(x["event"] == "sent" for x in a.records)
    rp = a.m.decoder(tmax=200, io=IO.IO(replay=io.entries))
    rp.msg = a.pager(0, known=toks)
    for t in toks:
        rp.step(t)
    assert rp.io.replay_done() and sum(x["event"] == "sent" for x in a.records) == n_sent
    assert rp.decs[0].tokens == toks


def test_token_level_default(merged, tmp_path):
    """Without port=True the same merged model pages the whole reply (token-level TTL), and certify as before."""
    ag, keys = agents(merged, tmp_path, {0: [1], 1: [0]}, port=False)
    a = ag[0]
    lay = a.lay
    ag[1]._serve = lambda env: ([11, 12], False, {"calls": 0, "tokens": 0}, {}, None)
    dec = a.m.decoder(tmax=100)
    dec.msg = a.pager(0)
    got = []
    follow(dec, dec.feed([0, *lay.call(1, "ask", [7])]), got)
    assert got == [lay.ANS, lay.ACK, 11, 12, lay.DONE] and "held" not in dec.msgs[0]
    c = MR.certify(lay, dec.decs[0].tokens + [got[-1]], MR.read_log(tmp_path / "agent0.jsonl"), keys.public())
    assert c["certified"] == 1
    with pytest.raises(RuntimeError):                     # port mode needs the capability on the decoder
        ag2, _ = agents(merged, tmp_path / "p", {0: [1], 1: [0]})
        ag2[1]._serve = lambda env: ([11, 12], False, {"calls": 0, "tokens": 0}, {}, None)
        d2 = ag2[0].m.decoder(tmax=100)
        d2.msg = ag2[0].pager(0)
        follow(d2, d2.feed([0, *lay.call(1, "ask", [7])]), [])
