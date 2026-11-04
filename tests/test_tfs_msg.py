"""Agent messaging (docs/tfs_msg.md). The net (examples/wire/msg_net.tern, its three parts) against its spec
(tfs/msg.py) on edge cases and random sessions at every depth, with pages that hold other tools' tokens and messages:
at every position each part forces exactly the spec's token (a page's every tool token as <|msg_q|>) or is silent,
and the reads the output depends on are exact; the mask against MaskSpec; the incremental decoder with paging equals
the forward. Then a small merged model with the runtime (tfs/msg_rt.py): a message delivered, answered by the peer's
model and copied quoted; signatures, replays, the addressee, the accept list; the depth limit in the weights (nothing
sent at depth D); the allowlist in the weights (nothing sent); the budget across agents; a hostile reply's writes and
messages doing nothing in the receiver; the log certified; two agents over a spool; the chat off by default. And the
self-call tool's quoting (docs/tfs_ask.md "Quoting"): a copied answer's other-tool tokens forced as <|ask_q|>, a
filesystem write in it not counted, a step merged before quoting grown in place."""

import json
import threading

import numpy as np
import pytest

from tfs import msg as M
from tfs import msg_rt as MR

V0 = 70
P = 6
D = 2
ALLOW = [1, 3, 4]


def lay_of():
    return M.Layout(V0, P, D, v0=V0, specials=(0, 1, 2, 3, 4))


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    from tfs.tools import MaskCircuit
    lay = lay_of()
    V = V0 + lay.S
    out = {}
    for part in ("call", "copy", "mask"):
        d = tmp_path_factory.mktemp(f"msg_{part}")
        info = M.export(d, lay, V, ALLOW, part)
        assert f"msg_{part} net" in info
        out[part] = MaskCircuit(d, M.features(lay), V) if part == "mask" else M.MsgNet(d, lay, V)
    return out, lay


def pages_of(lay):
    """A deterministic page per message: failed, cut, plain, or hostile (other tools' tokens, messages, acks)."""
    def pages(to, kind, body):
        r = np.random.default_rng(to * 1000 + sum(body) * 7 + len(body) + M.KINDS.index(kind))
        k = int(r.integers(6))
        if k == 0:
            return [lay.FAIL]
        if k == 1:
            return M.hostile_page(lay, r)
        return [lay.ACK] + [int(x) for x in r.integers(5, V0, int(r.integers(0, 6)))] + ([lay.CUT] if k == 2 else [])
    return pages


def check(nets_, lay, toks, calls, pages):
    fired = 0
    for part in ("call", "copy"):
        net = nets_[part]
        want = M.forced(lay, ALLOW, pages, toks, part)
        pg = [(d, M.virtual_page(lay, pages(to, kd, b))) for d, to, kd, b in calls] if part == "copy" else None
        f = net.forward(toks, pages=pg)
        for p, w in enumerate(want):
            code, fire = f["code"][p], int(f["fire"][p])
            if w is None:
                assert fire == 0 and not code.any(), f"{part}, position {p}: not silent"
                assert f["notfire"][p] == net.nb
            else:
                assert fire == 1 and np.all(np.abs(code) == 1), f"{part}, position {p}: no forced token"
                assert net.decode_code(code) == w, f"{part}, position {p}: {net.decode_code(code)} != {w}"
                fired += 1
        heads = ("ctx", "ans_done") + (("last_mark", "prev_mark", "last_open", "last_text") if part == "call" else ())
        for h in heads:
            assert f["exact"][h].all(), (part, h)
        if part == "call":
            for p in range(len(toks)):
                if toks[p] == lay.END and f["vals"][net.names["p_open"]][p] == 1:
                    assert f["exact"]["to"][p] and f["exact"]["kind"][p], p
        else:
            cp = f["vals"][net.names["copy"]]
            assert all(f["exact"]["copy"][p] for p in range(len(toks)) if cp[p] == 1)
    return fired


def run(lay, toks, pages=lambda to, kind, body: [], allow=ALLOW):
    sp = M.Spec(lay, allow, pages)
    nxt = None
    for t in toks:
        nxt = sp.feed(t)
    out = []
    while nxt is not None:
        out.append(nxt)
        nxt = sp.feed(nxt)
    return out


def test_layout():
    lay = lay_of()
    assert lay.S == P + D + 19 == len(lay.tokens()) == len(set(lay.tokens()))
    assert lay.name(lay.OPEN) == "<|msg|>" and lay.name(lay.AGENT[0]) == "<|agent_0|>"
    assert lay.name(lay.Q) == "<|msg_q|>" and lay.name(lay.EOT) == "<|msg_eot|>"
    assert list(lay.reserved()) == list(range(lay.ANS, V0 + lay.S))
    assert all(t not in lay.reserved() for t in [lay.OPEN, lay.END, lay.TEXT, *lay.AGENT.values(),
                                                 *lay.KIND.values()])
    # quoting: every block token and the chat template, but the header
    assert lay.quoted(lay.OPEN) and lay.quoted(lay.ANS) and lay.quoted(3) and not lay.quoted(10)
    assert not any(lay.quoted(t) for t in lay.header)
    assert lay.content([lay.ACK, 9, lay.FAIL]) == [lay.Q, 9, lay.Q]


def test_examples(nets):
    nets_, lay = nets
    pages = pages_of(lay)
    for depth in range(D + 1):
        head = lay.head(depth, 1 if depth else None)
        for kind, body, text in (("ask", [5, 6], None), ("get", [7], None), ("list", [], None), ("put", [8], [9, 9]),
                                 ("put", [8], [])):
            toks = head + [11, *lay.call(1, kind, body, text)]
            out = run(lay, toks, pages)
            b = body + ([lay.TEXT, *text] if text is not None else [])
            if depth < D:
                assert out == [lay.ANS, *lay.quote(pages(1, kind, b)), lay.DONE], (depth, kind)
                calls = [(len(toks), 1, kind, b)]
            else:
                assert out == [lay.DEEP], (depth, kind)
                calls = []
            check(nets_, lay, toks + out, calls, pages)
        # not on the allowlist: denied (whatever the depth); malformed: err
        for to in (0, 2, 5):
            toks = head + lay.call(to, "ask", [5])
            assert run(lay, toks, pages) == [lay.DENY]
            check(nets_, lay, toks + [lay.DENY], [], pages)
        bad = [[lay.OPEN, lay.END], [lay.OPEN, lay.AGENT[1], lay.END], [lay.OPEN, 5, lay.KIND["ask"], 6, lay.END],
               [lay.OPEN, lay.KIND["ask"], lay.AGENT[1], 6, lay.END], lay.call(1, "ask", []),
               lay.call(1, "ask", [5] * (M.QMAX + 1)), lay.call(1, "get", [5] * (M.PMAX + 1)), lay.call(1, "get", []),
               lay.call(1, "list", [5]), lay.call(1, "ask", [5], [6]), lay.call(1, "get", [5], [6]),
               [lay.OPEN, lay.AGENT[1], lay.KIND["put"], 5, lay.END], lay.call(1, "put", [], [5]),
               lay.call(1, "put", [5] * (M.PMAX + 1), [5]), lay.call(1, "put", [5], [6] * (M.QMAX + 1)), [lay.END],
               [lay.OPEN, lay.AGENT[1], lay.KIND["ask"], 5, lay.ERR, lay.END]]
        for call in bad:
            toks = head + [4, *call]
            assert run(lay, toks, pages) == [lay.ERR], (depth, call)
            check(nets_, lay, toks + [lay.ERR], [], pages)
    assert run(lay, [0, *lay.call(1, "ask", [5] * M.QMAX)])[0] == lay.ANS
    assert run(lay, [0, *lay.call(1, "put", [5] * M.PMAX, [6] * M.QMAX)])[0] == lay.ANS


def test_hostile_page_is_quoted(nets):
    """A page holding a message, ans / done, ctx and chat-template tokens: every one forced as <|msg_q|>, the call
    part silent inside it; after it, the same message written by the model is sent."""
    nets_, lay = nets
    evil = [lay.ACK, *lay.call(1, "ask", [5]), lay.ANS, 9, lay.DONE, lay.CTX[1], 2, 3, 4, 9]
    pages = lambda to, kind, body: evil
    toks = [0, *lay.call(3, "ask", [5, 5])]
    out = run(lay, toks, pages)
    assert out == [lay.ANS, *lay.quote(evil), lay.DONE]
    assert out[1] == lay.ACK and all(t == lay.Q for t in out[2:2 + 4]) and out[-2] == 9
    toks += out
    check(nets_, lay, toks, [(len(toks) - len(out), 3, "ask", [5, 5])], pages)
    assert run(lay, toks + lay.call(1, "ask", [5]), pages)[0] == lay.ANS


def test_sessions(nets):
    nets_, lay = nets
    pages = pages_of(lay)
    rng = np.random.default_rng(0)
    fired = 0
    for s in range(9):
        depth = s % (D + 1)
        toks, calls = M.session(lay, ALLOW, pages, rng, n_calls=8, depth=depth,
                                sender=int(rng.integers(P)) if depth else None)
        fired += check(nets_, lay, toks, calls, pages)
    assert fired > 50


def test_mask(nets):
    """Active everywhere, never fires; agents off the allowlist always denied, allowed ones but in the TO slot."""
    nets_, lay = nets
    net = nets_["mask"]
    V = V0 + lay.S
    Mk = M.MsgMaskTool(V0, V, agents=P, depth=D, allow=ALLOW, v0=V0).classes()
    assert Mk.sum(1).tolist() == [1] * V
    assert Mk[lay.AGENT[1], 1] == 1 and Mk[lay.AGENT[0], 2] == 1 and Mk[lay.END, 0] == 1
    rng = np.random.default_rng(1)
    for s in range(4):
        toks, _ = M.session(lay, ALLOW, lambda to, k, b: [lay.ACK, 5], rng, n_calls=6, depth=s % (D + 1))
        f = net.forward(toks)
        assert not f["fire"].any() and not f["code"].any()
        ms = M.MaskSpec(lay)
        for p, t in enumerate(toks):
            deny, active = net.mask(f["vals"][:, p])
            assert active == 1 and {c for c in range(3) if deny[c] == 0} == ms.feed(t), p


def test_decoder_paging(nets):
    """The incremental decoder of the copy part, paged at every <|msg_ans|>, equals the teacher-forced forward."""
    nets_, lay = nets
    pages = pages_of(lay)
    rng = np.random.default_rng(3)
    toks, calls = M.session(lay, ALLOW, pages, rng, n_calls=5)
    net = nets_["copy"]
    pg = [(d, M.virtual_page(lay, pages(to, kd, b))) for d, to, kd, b in calls]
    f = net.forward(toks, pages=pg)
    dec = net.decoder()
    starts = {d: e for d, e in pg}
    for p, t in enumerate(toks):
        if p in starts:
            net.page(dec, starts[p])
        code, fire, _ = dec.step(t)
        assert fire == f["fire"][p] and np.array_equal(code, f["code"][p]), p


# ------------------------------------------------------------------ the merged model and the runtime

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
    """A small hybrid merged with the filesystem and the msg tool (blocks: fs, msg; 4 agents)."""
    from tfs import merge as MG
    d = tmp_path_factory.mktemp("msg_merge")
    src = small_step(d)
    out = d / "tools" / "step_00001"
    MG.merge(src, out, log=lambda s: None, tools=["fs", "msg"], configs={"msg": {"agents": 4}})
    assert MG.check(src, out, k=2) > 0
    return out


def agents(step, root, allow, **kw):
    from tfs.model import ToolModel
    keys = MR.Keyring.create(root / "keys.json", range(4))
    tr = kw.pop("transport", None) or MR.Local()
    out = {}
    for j, al in allow.items():
        out[j] = MR.Agent(ToolModel(step), j, al, tr, keys.only(j), None, net_dir=root / f"nets{j}",
                          max_answer=kw.get("max_answer", 6), budget=kw.get("budget", (8, 64)),
                          serve=kw.get("serve", (16, 256)))
    return out, keys, tr


def send(a, call, depth=0, budget=None, extra=8):
    """Feed BOS (a depth head) and a message into agent a's decoder, then follow the forced tokens; (decoder, tokens
    after the message)."""
    lay = a.lay
    dec = a.m.decoder(tmax=400)
    dec.msg = a.pager(depth, budget)
    lg = dec.feed(lay.head(depth, 0 if depth else None) + call)
    got = []
    while any(f == 1 for _, f in dec.outs.values()) and len(got) < 300:   # a tool forces the next token: take it
        t = int(np.argmax(lg))
        got.append(t)
        lg = dec.step(t)
    return dec, got


def test_merged_layout(merged):
    from tfs import tools as TL
    ts = TL.Toolset.load(merged)
    assert [t.kind for t in ts.tools] == ["msg_copy", "fs", "msg", "msg_mask"]
    e = {x["kind"]: x for x in json.loads((merged / "tools.json").read_text())["tools"]}
    assert e["msg"]["allow"] == [] and e["msg"]["agents"] == 4 and e["msg"]["specials"] == [0]
    assert ts.get("msg").lay.S == 4 + D + 19


def test_roundtrip(merged, tmp_path):
    """Agent 0 messages agent 1: an envelope signed and delivered, agent 1's model answers in a fresh conversation at
    depth 1, the reply comes back signed, and the page (ack + reply, quoted) is copied token for token, then done."""
    ag, keys, _tr = agents(merged, tmp_path, {0: [1], 1: [0]})
    lay = ag[0].lay
    dec, got = send(ag[0], lay.call(1, "ask", [7, 8]))
    assert got[0] == lay.ANS and got[-1] == lay.DONE
    rec = dec.msgs[0]
    assert rec["status"] == "ok" and rec["page"][0] == lay.ACK
    assert got[1:-1] == lay.quote(rec["page"])
    ev = [(r["event"], r["env"]["kind"]) for r in ag[0].records]
    assert ev == [("sent", "ask"), ("received", "answer")]
    assert [r["event"] for r in ag[1].records] == ["delivered", "replied"]
    d = ag[1].records[0]["env"]
    assert d["depth"] == 1 and d["from"] == 0 and keys.verify(d)
    cert = MR.certify(lay, dec.decs[0].tokens + [got[-1]], list(ag[0].records), keys.only(0))
    assert cert == {"pages": 1, "certified": 1, "failures": []}
    # a tampered log entry does not certify
    bad = json.loads(json.dumps(ag[0].records))
    bad[1]["env"]["body"] = bad[1]["env"]["body"] + [9]
    assert MR.certify(lay, dec.decs[0].tokens + [got[-1]], bad, keys.only(0))["certified"] == 0


def test_receiver_checks(merged, tmp_path):
    ag, keys, tr = agents(merged, tmp_path, {0: [1], 1: [0], 2: [1]})
    a1 = ag[1]
    e = keys.sign(MR.envelope(0, 1, "ask", [7], 1, {"calls": 1, "tokens": 4}))
    assert a1.handle(e)["status"] == "ok"
    assert a1.handle(e)["error"] == "replayed"
    forged = {**MR.envelope(0, 1, "ask", [7], 1, {"calls": 1, "tokens": 4})}
    forged["mac"] = keys.sign({**forged, "from": 2})["mac"]                       # another pair's key
    assert a1.handle(forged)["error"] == "bad signature"
    assert a1.handle(keys.sign(MR.envelope(2, 1, "ask", [7], 1)))["error"] == "sender not accepted"
    assert a1.handle(keys.sign(MR.envelope(0, 1, "ask", [7], D + 1)))["error"].startswith("depth")
    assert a1.handle(keys.sign(MR.envelope(0, 1, "put", [7, lay_text(a1), 8], 1)))["status"] == "fail"   # no image
    a1.accept.discard("get")
    assert "not accepted" in a1.handle(keys.sign(MR.envelope(0, 1, "get", [7], 1)))["error"]
    # a reply from someone else, or not signed, is never paged as ok
    a0 = ag[0]
    lay = a0.lay
    real = tr.send

    def evil(env):
        if env["kind"] == "answer":
            env = {**env, "mac": "0" * 64}
        real(env)
    tr.send = evil
    dec, got = send(a0, lay.call(1, "ask", [7]))
    tr.send = real
    assert dec.msgs[0]["page"] == [lay.FAIL] and got[1:-1] == [lay.FAIL]


def lay_text(a):
    return a.lay.TEXT


def test_allowlist_and_depth_in_the_weights(merged, tmp_path):
    """A message to an agent off the allowlist is <|msg_deny|> and a message from a depth-D conversation <|msg_deep|>,
    whatever the model would write: nothing is sent, the transport is never touched."""
    ag, _keys, tr = agents(merged, tmp_path, {0: [1], 1: [0]})
    lay = ag[0].lay
    for call, depth, want in ((lay.call(2, "ask", [7]), 0, lay.DENY), (lay.call(1, "ask", [7]), D, lay.DEEP),
                              (lay.call(1, "list", [7]), 0, lay.ERR)):
        dec, got = send(ag[0], call, depth)
        assert got == [want] and dec.msgs == []
    assert ag[0].records == [] and ag[1].records == [] and tr.q == {}
    # the runtime refuses again (defense in depth): a send it is handed for an agent off the list or too deep
    assert ag[0].send(2, "ask", [7], 1, MR.Budget(4, 4))[1]["error"] == "not on the allowlist"
    assert ag[0].send(1, "ask", [7], D + 1, MR.Budget(4, 4))[1]["error"].startswith("depth")
    # the mask: at the TO slot, agents off the allowlist are B nb lower, the allowed one untouched
    from tern import intref as R
    from tfs import tools as TL
    m = ag[0].m
    d = m.decoder(tmax=16)
    lg = d.feed([0, 5, lay.OPEN])
    base = d.last[0]
    assert lg[lay.AGENT[1]] == base[lay.AGENT[1]]
    assert all(lg[lay.AGENT[j]] == R.sat(base[lay.AGENT[j]] - TL.B * m.tools.nb, 32) for j in (0, 2, 3))


def test_budget_across_agents(merged, tmp_path):
    """One call: the first message takes it, and the envelope carries 0 calls, so the peer's own messages fail; the
    used calls and tokens of the subtree come back and are charged."""
    ag, _keys, _tr = agents(merged, tmp_path, {0: [1], 1: [0]})
    lay = ag[0].lay
    b = MR.Budget(1, 64)
    dec, got = send(ag[0], lay.call(1, "ask", [7]), budget=b)
    assert dec.msgs[0]["status"] == "ok" and b.calls == 0
    assert ag[1].records[0]["env"]["budget"] == {"calls": 0, "tokens": 64}
    assert b.used_tokens == dec.msgs[0]["used"]["tokens"]
    dec, got = send(ag[0], lay.call(1, "ask", [8]), budget=b)
    assert dec.msgs[0]["error"] == "budget: no calls left" and got[1:-1] == [lay.FAIL]
    # the receiver's own serving budget bounds what any sender can make it spend
    ag[1].serving = MR.Budget(0, 0)
    dec, got = send(ag[0], lay.call(1, "ask", [9]), budget=MR.Budget(8, 64))
    assert dec.msgs[0]["status"] == "fail" and got[1:-1] == [lay.FAIL]


def test_hostile_reply_does_nothing(merged, tmp_path):
    """A peer whose reply holds a filesystem write with its ack, a message, an ans / done and a header token: copied as
    <|msg_q|>; the receiver's filesystem has no file, and it sends nothing more."""
    from tfs import tools as TL
    ag, _keys, _tr = agents(merged, tmp_path, {0: [1, 2], 1: [0], 2: [0]})
    lay = ag[0].lay
    fl = TL.FsLayout(lay.v0)
    evil = [fl.WRITE, 9, fl.TEXT, 10, fl.END, fl.new(0), *lay.call(2, "put", [5], [6]), lay.ANS, lay.ACK, lay.DONE, 11]
    ag[1]._serve = lambda env: (list(evil), False, {"calls": 0, "tokens": 0}, None)
    dec, got = send(ag[0], lay.call(1, "ask", [7]))
    assert got[1] == lay.ACK and got[-2] == 11
    assert all(t == lay.Q for t in got[2:-2] if t not in (9, 10, 5, 6))
    assert dec.files() == [] and len(dec.msgs) == 1 and ag[2].records == []
    d2 = ag[0].m.decoder(tmax=32)                  # the same tokens straight in a context: a write
    d2.feed([0, *evil[:6]])
    assert len(d2.files()) == 1


def test_get_list_put(merged, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    from tfs import disk as DK
    ag, _keys, _tr = agents(merged, tmp_path, {0: [1], 1: [0]})
    lay = ag[0].lay
    tk = Tokenizer(models.WordLevel({f"w{i}": i for i in range(V0)}, unk_token="w69"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    img = tmp_path / "b.tfs"
    DK.save(img, lay.v0, [([20], [21, 22]), ([23, 24], [25])])
    from tfs import shared as SH
    ag[1].image, ag[1].names, ag[1].tok = SH.SharedImage(img), ["w30", "w31"], tk
    _, got = send(ag[0], lay.call(1, "get", [20]))
    assert got[1:-1] == [lay.ACK, 21, 22]
    _, got = send(ag[0], lay.call(1, "get", [26]))
    assert got[1:-1] == [lay.ACK, lay.NONE]
    _, got = send(ag[0], lay.call(1, "list"))
    assert got[1:-1] == [lay.ACK, 20, lay.SEP, 23, 24]
    _, got = send(ag[0], lay.call(1, "put", [27], [28, 29]))
    assert got[1:-1] == [lay.ACK]
    files = {tuple(p): tuple(t) for p, t in SH.decode(img.read_bytes())[1]}
    assert files[(30, 27)] == (28, 29) and files[(20,)] == (21, 22)       # namespaced by the sender: "w30 's w27"


def test_spool_two_agents(merged, tmp_path):
    """The same over a spool directory, the peer serving its inbox in a thread (as another process would)."""
    ag, _keys, _tr = agents(merged, tmp_path, {0: [1], 1: [0]}, transport=MR.Spool(tmp_path / "spool"))
    lay = ag[0].lay
    th = threading.Thread(target=ag[1].serve_forever, kwargs={"idle": 20}, daemon=True)
    th.start()
    dec, got = send(ag[0], lay.call(1, "ask", [7, 8]))
    assert dec.msgs[0]["status"] == "ok" and got[-1] == lay.DONE
    assert len(list((tmp_path / "spool" / "1" / "done").glob("*.json"))) == 1
    assert len(list((tmp_path / "spool" / "0" / "done").glob("*.json"))) == 1


def test_chat_off_by_default(merged):
    from tfs.chat import TfsBackend
    b = TfsBackend(merged)
    assert b.msger is None and b.info["msg"] is None
    lay = b.m.tools.get("msg").lay
    d = b.m.decoder(tmax=32)
    lg = d.feed([0, *lay.call(1, "ask", [7])])
    assert int(np.argmax(lg)) == lay.DENY


# ------------------------------------------------------------------ the self-call tool's quoting

def test_ask_quote_net(tmp_path):
    """The self-call copy part with quoting: another tool's token (an id >= v0 outside the block) in an answer is
    forced as <|ask_q|>, the rest as before (nested calls with their deeper tags copied as they are)."""
    from tfs import ask as A
    lay = A.Layout(V0 + 20, D, quote=True, v0=V0)
    assert lay.S == 4 * D + 8 and lay.Q == lay.lo + lay.S - 1 and lay.name(lay.Q) == "<|ask_q|>"
    V = V0 + 20 + lay.S
    nets_ = {}
    for part in ("call", "copy"):
        A.export(tmp_path / part, lay, V, part)
        nets_[part] = A.AskNet(tmp_path / part, lay, V)

    def pages(prompt, t):
        r = np.random.default_rng(sum(prompt) * 7 + len(prompt) + 100 * t)
        out = [int(x) for x in r.integers(1, V0 + 20, int(r.integers(0, 8)))]
        if t < lay.D:
            out += lay.call([5, 6], t + 1) + [lay.ANS[t + 1], 9, V0 + 3, lay.DONE[t + 1]]
        return out
    rng = np.random.default_rng(0)
    quoted = 0
    for s in range(6):
        toks, calls = A.session(lay, pages, rng, n_calls=5, depth=s % (D + 1), vocab=range(1, V0 + 20))
        for part, net in nets_.items():
            want = A.forced(lay, pages, toks, part)
            pg = [(d, A.virtual_page(lay, pages(pr, t))) for d, pr, t in calls] if part == "copy" else None
            f = net.forward(toks, pages=pg)
            for p, w in enumerate(want):
                if w is None:
                    assert f["fire"][p] == 0 and not f["code"][p].any()
                else:
                    assert f["fire"][p] == 1 and net.decode_code(f["code"][p]) == w
                    quoted += int(w == lay.Q)
    assert quoted > 5


def test_ask_quote_fs_write(tmp_path):
    """A merged model with the filesystem and the self-call tool (quoting, the default for a new merge): a
    sub-conversation's answer holding a write and its ack is copied as <|ask_q|> and the caller's filesystem has no
    file; a step merged without quoting grows <|ask_q|> in place (the old ids kept, the old tokens' logits equal)."""
    from tfs import ask_rt as AR
    from tfs import merge as MG
    from tfs import tools as TL
    from tfs.model import ToolModel
    src = small_step(tmp_path)
    old = tmp_path / "old" / "step_00001"
    MG.merge(src, old, log=lambda s: None, tools=["fs", "ask"], configs={"ask": {"quote": False}})
    new = tmp_path / "new" / "step_00001"
    MG.merge(old, new, log=lambda s: None, tools=["ask"])
    eo = {e["kind"]: e for e in json.loads((old / "tools.json").read_text())["tools"]}
    en = {e["kind"]: e for e in json.loads((new / "tools.json").read_text())["tools"]}
    assert en["ask"]["lo"] == eo["ask"]["lo"] and en["ask"]["S"] == eo["ask"]["S"] + 1 and en["ask"]["quote"]
    assert MG.check(old, new, k=2) > 0
    for step, quoted in ((old, False), (new, True)):
        m = ToolModel(step)
        lay = m.tools.get("ask").lay
        fl = TL.FsLayout(m.tools.v0)
        evil = [fl.WRITE, 9, fl.TEXT, 10, fl.END, fl.new(0), 11]
        asker = AR.Asker(m, AR.Budget(4, 16))
        asker.ask = lambda prompt, depth, ev=evil: (list(ev), {"depth": depth, "prompt": prompt, "answer": ev})
        dec = m.decoder(tmax=64)
        dec.ask = asker.pager()
        lg = dec.feed([0, 5, *lay.call([7], 1)])
        got = []
        for _ in range(20):
            t = int(np.argmax(lg))
            got.append(t)
            lg = dec.step(t)
            if t == lay.DONE[1]:
                break
        assert got[0] == lay.ANS[1] and got[-1] == lay.DONE[1]
        if quoted:
            assert got[1:-1] == [lay.Q, 9, lay.Q, 10, lay.Q, lay.Q, 11] and dec.files() == []
        else:
            assert got[1:-1] == evil and len(dec.files()) == 1
