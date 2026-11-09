"""The unified tool evaluation (tfs/tooleval.py) and the signed provider transport behind the toolset
(tfs/remote.py), docs/tools_unified.md: held-out cases with fresh operands, the teacher's reply scores 100%, a reply
with a retyped operand is a wrong call (tool_input), the transport round trip equals the local spec and refuses
replays, tampering and foreign replies."""

import numpy as np
import pytest

from tfs import remote as RM
from tfs import tooleval as TE
from tfs import tools as TL

V0 = 70
TM = {"user": 1, "assistant": 2, "end": 3}


def enc(s):
    return [10 + (sum(map(ord, w)) % 50) for w in s.strip().split(" ") if w]      # a word-level stand-in, no digits


@pytest.fixture(scope="module")
def ts():
    return TL.Toolset.plan(V0, ["calc", "sort", "echo"])


def num_of(ts):
    ca, so = ts.get("calc").lay, ts.get("sort").lay

    def num(v):
        return so.call("sort", v)[1:-1] if isinstance(v, list) else ca.number(v)
    return num


def test_heldout_fresh_and_excluded(ts):
    a = TE.heldout(ts, 30, 1)
    b = TE.heldout(ts, 30, 1)
    assert [c.id for c in a] == [c.id for c in b] and [c.nums for c in a] == [c.nums for c in b]   # deterministic
    fams = {c.family for c in a}
    assert fams == set(TE.FAMILIES)                                      # every family (30 cases, 15 families)
    keys = [k for c in a for k in c.keys]
    assert len(keys) == len(set(keys))                                   # every operand pair / list fresh
    c = TE.heldout(ts, 30, 2, exclude=TE.keys_of(a))
    assert not (TE.keys_of(c) & TE.keys_of(a))                          # the exclusions hold
    chain = next(x for x in a if x.family == "chain.sort_add_mul")
    s = sorted(chain.nums["xs"])
    assert chain.answer == (s[0] + s[1]) * chain.nums["f"] and len(chain.calls) == 3
    assert [k for k, _ in chain.calls] == ["sort", "calc", "calc"]


def test_prompt_and_text(ts):
    c = TE.gen_chain_sort_add_mul(ts, np.random.default_rng(0))
    t = c.text()
    assert t.startswith("Sort the list [") and str(c.nums["f"]) in t
    p = TE.prompt(c, TM, enc, num_of(ts))
    so, ca = ts.get("sort").lay, ts.get("calc").lay
    assert p[:2] == [0, 1] and p[-2:] == [3, 2]
    assert so.SEP in p and all(x in p for x in ca.number(c.nums["f"]))   # the list in sort digits, the factor in calc's
    q = TE.prompt(c, TM, lambda s: [99] * len(s.split()))
    assert q[:2] == [0, 1] and q[-2:] == [3, 2] and 99 in q


class Teacher:
    """A runner that answers with the teacher's reply (optionally with a wrong operand in a call)."""

    def __init__(self, ts, cases, wrong=None):
        self.ts, self.cases, self.wrong = ts, {tuple(TE.prompt(c, TM, enc, num_of(ts))): c for c in cases}, wrong

    def __call__(self, prompt_ids, max_new):
        c = self.cases[tuple(prompt_ids)]
        calls = None
        if self.wrong is not None and c.family == self.wrong:
            ca = self.ts.get("calc").lay
            kind, call = c.calls[-1]
            calls = [*c.calls[:-1], (kind, [call[0], *ca.number(31), *call[1 + len(call[1:call.index(next(
                t for t in call if t in ca.ops))]):]])]
        reply, mask = TE.teacher_reply(c, self.ts, prompt_ids, enc, TM, calls=calls)
        return reply, [bool(m) for m in mask], dict(forced=sum(1 for m in mask if not m),
                                                    forced_ok=sum(1 for m in mask if not m))


def test_teacher_scores_perfectly(ts):
    cases = TE.heldout(ts, 30, 3)
    res = TE.score(cases, Teacher(ts, cases), ts, TM, enc, num_of(ts))
    s = res["summary"]
    assert s["counts"] == dict(call_exact=30, answer_ok=30, both=30) and s["forced_exact"] == 1.0
    assert s["both"][0] == 1.0 and s["both"][1] > 0.88
    el = ts.get("echo").lay
    row = next(r for r in res["rows"] if r["family"] == "chain.sort_add_mul")
    assert el.RES in row["reply"] and el.END in row["reply"] and row["got"] == row["want"]
    lst = next(r for r in res["rows"] if r["family"] == "sort.sort")
    assert isinstance(lst["got"], list) and lst["got"] == lst["want"]
    assert "chain.sort_add_mul" in TE.table(res)


def test_retyped_operand_is_tool_input(ts):
    """The #356 class: the model sorts and adds right, then multiplies by 31 instead of the factor: the call is not
    the case's, the echoed answer is the tool's (wrong) one, classified tool_input."""
    cases = [c for c in TE.heldout(ts, 60, 4) if c.family in ("chain.sort_add_mul", "calc.add")]
    res = TE.score(cases, Teacher(ts, cases, wrong="chain.sort_add_mul"), ts, TM, enc, num_of(ts))
    for r in res["rows"]:
        if r["family"] == "chain.sort_add_mul":
            assert not r["call_exact"] and r["why"] == "tool_input" and not r["answer_ok"]
        else:
            assert r["call_exact"] and r["answer_ok"]
    f = res["families"]
    assert f["chain.sort_add_mul"]["counts"]["both"] == 0 and f["calc.add"]["both"][0] == 1.0
    assert res["summary"]["errors"] == {"tool_input": f["chain.sort_add_mul"]["n"]}


def test_answer_of_literal_and_none(ts):
    ca, el = ts.get("calc").lay, ts.get("echo").lay
    reply = [*ca.call(5, "add", 6), *ca.number(11), ca.DONE, 20, *ca.number(11), 3]
    written = [True] * 5 + [False, False, False] + [True] * 4
    assert TE.answer_of(ts, reply, written) == 11                        # retyped: read from the text
    assert TE.calls_of(ts, reply, written) == [("calc", ca.call(5, "add", 6))]     # the retyped digits: no call
    reply2 = [*reply[:8], el.RES, el.NONE, 3]
    assert TE.answer_of(ts, reply2, [True] * 5 + [False] * 3 + [True, False, True]) is None
    assert TE.why_wrong(ts, reply2, True) == "none" and TE.why_wrong(ts, reply, True) == "no_result"
    assert TE.why_wrong(ts, reply, False) == "tool_input"
    p, lo, hi = TE.wilson(65, 100)
    assert abs(p - 0.65) < 1e-9 and 0.55 < lo < 0.56 and 0.73 < hi < 0.74


# ---- the transport -------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def link(ts):
    sk_p, pk_p = RM.keypair()
    sk_c, pk_c = RM.keypair()
    nonce = (7, 8, 9, 10)
    provider = RM.Provider(ts, local_key=sk_p, peer_key=pk_c, run_nonce=nonce, max_requests=16)
    remote = RM.Remote(ts, local_key=sk_c, peer_key=pk_p, run_nonce=nonce, send=provider.handle)
    return provider, remote, (sk_c, pk_p, nonce)


def test_round_trip(ts, link):
    provider, remote, _ = link
    ca, so = ts.get("calc").lay, ts.get("sort").lay
    assert remote.call("calc", ca.call(27, "add", 13)) == [*ca.number(40), ca.DONE]
    assert remote.call("calc", ca.call(5, "sub", 17)) == [ca.MINUS, *ca.number(12), ca.DONE]
    assert remote.call("calc", ca.call(1, "div", 0)) == [ca.ERR]
    assert remote.call("sort", so.call("sort", [9, 2, 5])) == so.answer([2, 5, 9])
    assert [e["kind"] for e in provider.log] == ["calc", "calc", "calc", "sort"]
    assert provider.log[-1]["result"] == remote.log[-1]["result"]


def test_refusals(ts, link):
    provider, remote, (sk_c, pk_p, nonce) = link
    ca = ts.get("calc").lay
    from tfs import signed_bytes as F
    body = RM.pack(100, nonce, RM.SKILLS["calc"], ca.call(1, "add", 2))
    frame = F.encode(body, profile=RM.PROFILE, sender_private_key=sk_c, recipient_public_key=pk_p)
    provider.handle(frame)
    with pytest.raises(ValueError, match="replay"):
        provider.handle(frame)                                           # the same ticket and nonce again
    bad = bytearray(frame)
    bad[F.HEADER.size + 4 * 7] ^= 1                                      # a flipped bit in the call
    with pytest.raises(ValueError, match="signature"):
        provider.handle(bytes(bad))
    with pytest.raises(ValueError, match="nonce"):
        provider.handle(F.encode(RM.pack(101, (0, 0, 0, 0), 1, ca.call(1, "add", 2)), profile=RM.PROFILE,
                                 sender_private_key=sk_c, recipient_public_key=pk_p))
    with pytest.raises(ValueError, match="skill"):
        provider.handle(F.encode(RM.pack(102, nonce, 77, ca.call(1, "add", 2)), profile=RM.PROFILE,
                                 sender_private_key=sk_c, recipient_public_key=pk_p))
    with pytest.raises(ValueError, match="tool's tokens"):
        provider.handle(F.encode(RM.pack(103, nonce, RM.SKILLS["sort"], ca.call(1, "add", 2)), profile=RM.PROFILE,
                                 sender_private_key=sk_c, recipient_public_key=pk_p))
    # a provider whose runner disagrees with the spec is refused; a client checks a wrong reply
    sk_p2, pk_p2 = RM.keypair()
    sk_c2, pk_c2 = RM.keypair()
    liar = RM.Provider(ts, local_key=sk_p2, peer_key=pk_c2, run_nonce=nonce,
                       serve=lambda kind, toks: [*ca.number(41), ca.DONE])
    r2 = RM.Remote(ts, local_key=sk_c2, peer_key=pk_p2, run_nonce=nonce, send=liar.handle)
    with pytest.raises(ValueError, match="runner's result"):
        r2.call("calc", ca.call(27, "add", 13))
    unchecked = RM.Provider(ts, local_key=sk_p2, peer_key=pk_c2, run_nonce=nonce)
    unchecked.handle = lambda frame, h=unchecked.handle: _swap(h(frame), sk_p2, pk_c2, ca)
    r3 = RM.Remote(ts, local_key=sk_c2, peer_key=pk_p2, run_nonce=nonce, send=unchecked.handle)
    with pytest.raises(ValueError, match="not the spec"):
        r3.call("calc", ca.call(27, "add", 13))


def _swap(frame, sk, pk, ca):
    """Re-sign a reply with another result (a provider that lies about the spec)."""
    from tfs import signed_bytes as F
    body = F.decode(frame, profile=RM.PROFILE, sender_public_key=sk.public_key(), recipient_public_key=pk)
    ticket, nonce, skill, _ = RM.unpack(body)
    return F.encode(RM.pack(ticket, nonce, skill, [*ca.number(41), ca.DONE]), profile=RM.PROFILE,
                    sender_private_key=sk, recipient_public_key=pk)


# ---- with the bind tool (operand references, tfs/bind.py) ------------------------------------------------------------

@pytest.fixture(scope="module")
def tsb():
    return TL.Toolset.plan(V0, ["calc", "sort", "echo", "bind"], configs={"bind": {"user": TM["user"], "end": TM["end"]}})


def test_bind_teacher_scores_perfectly(tsb):
    """Every family has skeletons; the teacher writing references (the net forcing the calls) scores 100%, and the
    calls the scorer reads back are the expanded calls, not the skeletons."""
    cases = TE.heldout(tsb, 30, 5)
    assert all(c.skeletons for c in cases) and all(len(c.skeletons) == len(c.calls) for c in cases)
    bl = tsb.get("bind").lay
    chain = next(c for c in cases if c.family == "chain.sort_add_mul")
    assert chain.skeletons[0][2] == bl.INIT and chain.skeletons[2][4] == bl.LAST and chain.skeletons[1][2] == bl.R[0]

    class BindTeacher(Teacher):
        def __call__(self, prompt_ids, max_new):
            c = self.cases[tuple(prompt_ids)]
            reply, mask = TE.teacher_reply(c, self.ts, prompt_ids, enc, TM, bind=True)
            return reply, [bool(m) for m in mask], dict(forced=sum(1 for m in mask if not m),
                                                        forced_ok=sum(1 for m in mask if not m))
    res = TE.score(cases, BindTeacher(tsb, cases), tsb, TM, enc, num_of(tsb))
    s = res["summary"]
    assert s["counts"] == dict(call_exact=30, answer_ok=30, both=30), s
    row = next(r for r in res["rows"] if r["family"] == "chain.sort_add_mul")
    assert bl.BIND in row["reply"] and bl.GO in row["reply"] and bl.ERR not in row["reply"]
    # the written tokens are the skeletons and the restatement only: no digit is written by the model
    ca, so = tsb.get("calc").lay, tsb.get("sort").lay
    digits = set(ca.own) | set(so.own)
    p = TE.prompt(chain, TM, enc, num_of(tsb))
    reply, mask = TE.teacher_reply(chain, tsb, p, enc, TM, bind=True)
    assert not any(m and t in digits for t, m in zip(reply, mask))


def test_write_data(tmp_path):
    """The toy's tokenizer and SFT data: the bind tool's turn markers are the tokenizer's (ids 2 and 4)."""
    from tfs import tooleval as T
    tsb = TL.Toolset.plan(V0, ["calc", "sort", "echo", "bind"])
    tj = tmp_path / "tok.json"
    T.toy_tokenizer(tj)
    st = T.write_data(tsb, tj, tmp_path / "d", 6, 2, seed=1, bind=True)
    assert st["train"]["sessions"] == 6 and st["train"]["trained"] > 0
    keys = T.keys_json(tmp_path / "d" / "keys.json")
    assert keys and all(k[0] in ("pair", "list") for k in keys)
    import numpy as np
    from tfs import data as D
    ids = D.read_tokens(tmp_path / "d" / "train.bin")
    mask = np.fromfile(tmp_path / "d" / "train.mask.bin", np.uint8)
    assert len(ids) == len(mask) == st["train"]["tokens"]
    bl = tsb.get("bind").lay
    assert bl.BIND in set(ids.tolist()) and bl.GO in set(ids.tolist())
    assert all(mask[i] == 0 for i, t in enumerate(ids.tolist()) if t == bl.GO)      # forced tokens are not targets


# ---- the out-of-template probes ----------------------------------------------------------------------------------------

def test_probe_templates_are_held_out():
    """Every family has probe templates; none is the training template; the probe set covers the no-tool families
    and varies the list format."""
    for fam, ts_ in TE.TEMPLATES.items():
        assert len(ts_) >= 3, fam
        assert len(set(ts_)) == len(ts_), fam
    rng = np.random.default_rng(0)
    for fam in TE.TEMPLATES:
        for _ in range(10):
            assert TE.template(rng, fam, True) != TE.TEMPLATES[fam][0]
            assert TE.template(rng, fam, False) == TE.TEMPLATES[fam][0]
    ts = TL.Toolset.plan(V0, ["calc", "sort", "echo"])
    cases = TE.heldout(ts, 34, 9, probe=True)
    assert {c.family for c in cases} == set(TE.PROBE_FAMILIES)
    assert len({c.fmt for c in cases if isinstance(c.nums.get("xs"), list)}) >= 3
    train = {t[0] for t in TE.TEMPLATES.values()}
    assert all(c.template not in train for c in cases)
    nt = next(c for c in cases if c.family == "notool.repeat")
    assert nt.calls == [] and nt.answer == nt.nums["a"]
    plain = TE.heldout(ts, 30, 9)
    assert all(c.template in train for c in plain) and all(c.fmt == "brackets" for c in plain)


def test_probe_teacher_with_references(tsb):
    """On the probe set the teacher's skeletons follow each template's operand order (the factor first, the count's
    argument last, a reversed subtraction): with references the teacher scores 100% on every probe family; the
    no-tool families are answered literally, with no call."""
    cases = TE.heldout(tsb, 68, 21, probe=True)
    bl = tsb.get("bind").lay

    class ProbeTeacher(Teacher):
        def __call__(self, prompt_ids, max_new):
            c = self.cases[tuple(prompt_ids)]
            reply, mask = TE.teacher_reply(c, self.ts, prompt_ids, enc, TM, bind=bool(c.calls), num=num_of(self.ts))
            return reply, [bool(m) for m in mask], dict(forced=sum(1 for m in mask if not m),
                                                        forced_ok=sum(1 for m in mask if not m))
    res = TE.score(cases, ProbeTeacher(tsb, cases), tsb, TM, enc, num_of(tsb))
    bad = {f: r["counts"] for f, r in res["families"].items() if r["counts"]["both"] < r["n"]}
    assert res["summary"]["counts"]["both"] == len(cases), bad
    first = [c for c in cases if c.family == "chain.sort_add_mul" and c.template.index("{f}") < c.template.index("{xs}")]
    assert first and all(c.skeletons[0][2] == bl.TAIL and c.skeletons[2][4] == bl.U[0] for c in first)
    rev = [c for c in cases if c.family == "calc.sub" and c.template.index("{b}") < c.template.index("{a}")]
    assert all(c.skeletons[0][2] == bl.U[1] and c.skeletons[0][4] == bl.U[0] for c in rev)
    nt = next(r for r in res["rows"] if r["family"] == "notool.repeat")
    assert bl.BIND not in nt["reply"] and tsb.get("echo").lay.RES not in nt["reply"] and nt["call_exact"]


def test_over_calling_fails_call_exact(tsb):
    """A model that calls the calculator on a no-tool question fails call_exact even when the answer comes out right."""
    cases = [c for c in TE.heldout(tsb, 34, 22, probe=True) if c.family == "notool.repeat"]
    ca = tsb.get("calc").lay

    class OverCaller(Teacher):
        def __call__(self, prompt_ids, max_new):
            c = self.cases[tuple(prompt_ids)]
            call = ca.call(c.nums["a"], "add", 0)
            reply, mask = TE.teacher_reply(c, self.ts, prompt_ids, enc, TM, calls=[("calc", call)], num=num_of(self.ts))
            return reply, [bool(m) for m in mask], dict(forced=sum(1 for m in mask if not m), forced_ok=0)
    res = TE.score(cases, OverCaller(tsb, cases), tsb, TM, enc, num_of(tsb))
    assert res["summary"]["counts"]["call_exact"] == 0 and res["summary"]["counts"]["answer_ok"] == len(cases)
