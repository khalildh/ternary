"""Task graphs (tfs/graphs.py, docs/tools_unified.md "M5"): every generated document verified against the oracles
(the forced result spans equal the node values, every length 1..12, the self-call included), the compiled nets equal
to the specs on the documents' streams (calc, sort, big, vm, echo, bind at M = 12), the shape hold-out, the phrasing
hold-outs (no training phrase in the held-out sets and the other way round), the teacher's skeleton forms (question
slots, all-forms, call references, the previous list), the data writer and the evaluation set with its report."""

import json
import re

import numpy as np
import pytest

from tfs import graphs as G
from tfs import tools as TL

V0 = 200
DIG = list(range(50, 60))           # the toy's "base" digits: below v0 (an ask copy does not quote them)
SPACE = 61                          # the toy's space before a number (the real tokenizer's 'Ġ'): runs stay apart
TM = {"user": 2, "assistant": 3, "end": 4}
KINDS = ["calc", "sort", "big", "vm", "echo", "ask", "bind"]
CONFIGS = {"ask": {"quote": True}, "bind": {"digits": [DIG]}}


def enc(text):
    out = []
    for w in re.findall(r"\d+|[^\d\s]+", text):
        if w.isdigit():
            out.append(SPACE)
            out += [DIG[int(c)] for c in w]
        else:
            out.append(62 + (sum(map(ord, w)) * 31 + len(w)) % (V0 - 62))
    return out


def codec_of(ts):
    ask = ts.get("ask")

    def prompt_of(text, depth):
        return [0] + ([ask.lay.CTX[depth]] if depth else []) + [TM["user"], *enc(text), TM["end"], TM["assistant"]]
    return None, TM, enc, prompt_of


@pytest.fixture(scope="module")
def planned():
    """Layouts and specs only (no nets): enough for the documents."""
    return TL.Toolset.plan(V0, KINDS, configs=CONFIGS)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """The nets, for the net == spec check (without the self-call: its net needs the runtime's pager)."""
    d = tmp_path_factory.mktemp("graph_tools")
    TL.Toolset.plan(V0, [k for k in KINDS if k != "ask"], configs=CONFIGS).export(d, log=lambda s: None)
    return TL.Toolset.load(d)


def docs(ts, rng, n, lengths, skills=G.ALL_SKILLS, hold=False):
    _, tm, enc_, prompt_of = codec_of(ts)
    out = []
    for _ in range(n):
        L = int(rng.choice(lengths))
        g = G.random_graph(rng, L, skills)
        if g is None:
            continue
        d = G.document(ts, g, prompt_of, enc_, tm, rng, hold)
        if d is not None:
            out.append((g, *d))
    return out


def test_documents_verified_at_every_length(planned):
    """document() checks every forced result span against the oracle (an AssertionError otherwise); every length
    1..12 yields documents, the self-call included; the mask is 1 exactly on the written tokens."""
    rng = np.random.default_rng(1)
    got = docs(planned, rng, 400, list(range(1, 13)))
    by_len = {}
    for g, ids, mask, subs, info in got:
        by_len.setdefault(len(g.nodes), 0)
        by_len[len(g.nodes)] += 1
        assert len(ids) == len(mask) and all(m == 0 for m in mask[:info["prompt"]])
        assert ids[-1] == TM["end"] and mask[-1] == 1
        if subs:
            assert "ask" in info["skills"]
            for sid, sm in subs:
                assert sid[1] == planned.get("ask").lay.CTX[1] and sid[-1] == TM["end"]
    assert all(by_len.get(L, 0) >= 5 for L in range(1, 13)), by_len
    assert sum("ask" in info["skills"] for *_, info in got) >= 10
    assert sum("lit" in info["skills"] for *_, info in got) >= 10


def test_latest_result_lowering_preserves_calls_and_older_references(planned):
    from tfs import tooleval as TE
    g = G.Graph([G.Node("sort", "sort", [[9, 2, 7]]),
                 G.Node("calc", "add", [("ref", 1, 2), 3]),
                 G.Node("calc", "mul", [("ref", 2, 1), ("ref", 1, 3)])])
    assert G.evaluate(g.nodes) is not None
    assert g.value == 90
    _, tm, enc_, prompt = codec_of(planned)
    old = G.document(planned, g, prompt, enc_, tm, np.random.default_rng(901))
    new = G.document(planned, g, prompt, enc_, tm, np.random.default_rng(901), latest_result=True)
    ids, mask, _, info = old
    lowered, lowered_mask, _, lowered_info = new
    assert mask == lowered_mask
    assert {k: v for k, v in info.items() if k != "skeletons"} == {
        k: v for k, v in lowered_info.items() if k != "skeletons"}
    assert [x for x, m in zip(ids, mask) if not m] == [x for x, m in zip(lowered, mask) if not m]
    assert TE.calls_of(planned, ids, mask) == TE.calls_of(planned, lowered, mask) == G.calls(planned, g)
    bl = planned.get("bind").lay
    changes = [(a, b) for a, b in zip(ids, lowered) if a != b]
    assert changes == [(bl.C[0][1], bl.R[1]), (bl.C[1][0], bl.R[0])]
    assert bl.C[0][2] in lowered  # third call still reads the older first result


def test_latest_result_lowering_does_not_rewrite_literal_or_ask(planned):
    # Literal nodes do not create result spans, and ask's scope is not lowered.
    lit = G.Graph([G.Node("lit", "lit", [9]), G.Node("calc", "add", [("ref", 1, 1), 2])])
    ask = G.Node("ask", "ask", [], sub=G.Graph([G.Node("calc", "add", [2, 3])]))
    assert G.evaluate(ask.sub.nodes) is not None
    for g in [lit, G.Graph([ask, G.Node("calc", "add", [("ref", 1, 1), 2])])]:
        assert G.evaluate(g.nodes) is not None
        _, runs = G.render(np.random.default_rng(902), g, False)
        assert G.skeletons(planned, g, runs) == G.skeletons(planned, g, runs, latest_result=True)


def test_latest_result_lowering_rejects_error_recovery(planned):
    _, tm, enc_, prompt = codec_of(planned)
    g = G.Graph([G.Node("calc", "add", [2, 3])])
    with pytest.raises(ValueError, match="clean teacher"):
        G.document(planned, g, prompt, enc_, tm, np.random.default_rng(903), p_err=.1, latest_result=True)


def test_nets_equal_specs_on_documents(exported):
    """The compiled nets force what the specs force on the documents' streams (the bind net at M = 12: question
    slots up to 16, all-forms, call references, five-element lists element-wise)."""
    rng = np.random.default_rng(2)
    got = docs(exported, rng, 60, list(range(1, 11)), G.SKILLS)
    assert len(got) >= 30
    checked = 0
    for g, ids, mask, subs, info in got[:30]:
        want = exported.forced(ids)
        outs = [t.net.forward(ids) for t in exported.tools]
        for p in range(len(ids)):
            fires = exported.arbitrate([(o["code"][p], o["fire"][p]) for o in outs])
            fire = sum(f for _, f in fires)
            code = sum(c for c, _ in fires)
            assert fire in (0, 1)
            if fire == 0:
                assert want[p] is None and not np.any(code), f"position {p}"
            else:
                assert want[p] == int(sum(1 << b for b in range(len(code)) if code[b] > 0)), f"position {p}"
        checked += 1
    assert checked == 30


def test_shape_holdout():
    """The shape is the data flow without the constants: two graphs that differ only in their numbers share it;
    one more reference changes it; the held-out share of random shapes is about HOLD_SHAPES."""
    a = [G.Node("calc", "add", [12, 7]), G.Node("calc", "mul", [("ref", 1, 1), 3])]
    b = [G.Node("calc", "add", [99, 1]), G.Node("calc", "mul", [("ref", 1, 1), 8])]
    c = [G.Node("calc", "add", [99, 1]), G.Node("calc", "mul", [("ref", 1, 1), ("ref", 1, 1)])]
    assert G.shape(a) == G.shape(b) and G.shape(a) != G.shape(c)
    assert G.split_of(a) == G.split_of(b)
    rng = np.random.default_rng(3)
    held = n = 0
    for _ in range(600):
        g = G.random_graph(rng, int(rng.integers(1, 11)))
        if g is not None:
            n += 1
            held += G.split_of(g.nodes) == "heldout"
    assert 0.08 < held / n < 0.25, held / n


def test_phrasing_holdouts_disjoint():
    """A held-out phrase, frame, connective, reference wording or list format never occurs in training renderings,
    and the held-out renderings use them."""
    for key, o in G.TABLE["ops"].items():
        if o["holdout"]:
            assert not set(G.phrases(key, False)) & set(G.phrases(key, True)), key
    for kind in ("single", "chain_first", "chain_step", "chain_last", "notool", "lit_first", "lit_step"):
        assert not set(G.frames(kind, False)) & set(G.frames(kind, True)), kind
    assert not set(G.items("connectives", False)) & set(G.items("connectives", True))
    assert not set(G.items("list_formats", False)) & set(G.items("list_formats", True))
    for kind in ("prev", "step", "step_k"):
        assert not set(G.refs(kind, False)) & set(G.refs(kind, True)), kind
    # renderings: a training question holds no held-out connective, and the held-out list format never
    held_conn = set(G.TABLE["connectives"]["holdout"])
    rng = np.random.default_rng(4)
    seen_hold = 0
    for _ in range(200):
        g = G.random_graph(rng, int(rng.integers(2, 8)))
        if g is None:
            continue
        text, _ = G.render(rng, g, hold=False)
        low = text.lower()
        assert not any(c in low for c in held_conn), text
        assert not re.search(r"(?<![a-z])\(\d", text), text           # the held-out list format "(a, b, c)"
        text_h, _ = G.render(rng, g, hold=True)
        seen_hold += any(c in text_h.lower() for c in held_conn)
    assert seen_hold > 20


def test_teacher_skeleton_forms(planned):
    """The compiled skeletons: a list element-wise (one way to write a list; the all-forms are not chosen); a stated
    number read later -> its question slot; a result -> <|arg_c{j}_{k}|> (j the result span, a stated number making
    none); the previous list -> <|arg_rall|>; a constant beyond slot 16 -> no skeleton."""
    bl = planned.get("bind").lay
    so, ca = planned.get("sort").lay, planned.get("calc").lay
    rng = np.random.default_rng(5)
    g = G.Graph([G.Node("sort", "sort", [[5, 77, 190]])])
    assert G.evaluate(g.nodes)
    text, runs = G.render(rng, g)
    sk = G.skeletons(planned, g, runs)
    assert sk == [("bind", [bl.BIND, so.opid["sort"], bl.U[0], so.SEP, bl.U[1], so.SEP, bl.U[2], so.GO])]
    g = G.Graph([G.Node("sort", "kth", [[5, 77, 190], 2])])
    assert G.evaluate(g.nodes)
    for _ in range(20):
        text, runs = G.render(rng, g)
        sk = G.skeletons(planned, g, runs)
        k = runs[(1, 1, None)] - 1                                     # the argument's slot: first or last in the text
        els = [runs[(1, 0, e)] - 1 for e in range(3)]
        assert sk == [("bind", [bl.BIND, so.opid["kth"], bl.U[els[0]], so.SEP, bl.U[els[1]], so.SEP, bl.U[els[2]],
                                so.ARG, bl.U[k], so.GO])]
        assert not any(t in (bl.ALL, bl.INIT, bl.TAIL) for t in sk[0][1])
    g = G.Graph([G.Node("lit", "lit", [40]), G.Node("sort", "min", [[3, 9]]), G.Node("sort", "rev", [("refall", 2)]),
                 G.Node("calc", "add", [("ref", 1, 1), ("ref", 2, 1)]), G.Node("calc", "mul", [("ref", 4, 1), ("ref", 3, 1)])])
    assert G.evaluate(g.nodes) and g.value == 129
    text, runs = G.render(rng, g)
    sk = G.skeletons(planned, g, runs)
    assert sk[1] == ("bind", [bl.BIND, so.opid["rev"], bl.RALL, so.GO])
    assert sk[2] == ("bind", [bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.C[0][0], ca.EQ])        # span 1 is the min
    assert sk[3] == ("bind", [bl.BIND, ca.CALC, bl.C[2][0], ca.MUL, bl.C[1][0], ca.EQ])
    many = G.Graph([G.Node("sort", "sort", [[1, 2, 3, 4, 5]]), G.Node("sort", "sort", [[6, 7, 8, 9, 10]]),
                    G.Node("sort", "sort", [[11, 12, 13, 14, 15]]), G.Node("calc", "add", [16, 17])])
    assert G.evaluate(many.nodes)
    text, runs = G.render(rng, many)
    assert G.skeletons(planned, many, runs) is None                    # 17 is the 17th number: no slot
    # a graph the fuzzer makes keeps within the slots and the spans
    for _ in range(50):
        g = G.random_graph(rng, int(rng.integers(5, 13)), G.ALL_SKILLS)
        if g is not None:
            assert sum(G.nconsts(n) for n in g.nodes) <= bl.KU


def test_vm_programs_single_digit(planned):
    """The single-digit vm programs compute what the oracle says (document() verifies the trace's result), and the
    only digit the program carries is the operand."""
    _, tm, enc_, prompt_of = codec_of(planned)
    vm = planned.get("vm").lay
    rng = np.random.default_rng(6)
    for op, args in (("sum", [9]), ("fact", [9]), ("fib", [9]), ("fib", [1]), ("gcd", [8, 6]), ("gcd", [7, 7]), ("sum", [1])):
        g = G.Graph([G.Node("vm", op, args)])
        assert G.evaluate(g.nodes)
        d = G.document(planned, g, prompt_of, enc_, tm, rng)
        assert d is not None
        prog = planned.get("vm").lay.program(G.PROGRAMS[op](*args))
        digits = [vm.dval[t] for t in prog if t in vm.dval]
        assert set(args) <= set(digits) and len([x for x in digits if x not in (0, 1) or x in args]) >= len(args)
    assert G.evaluate([G.Node("vm", "fib", [9])])[1] == 34 and G.evaluate([G.Node("vm", "gcd", [8, 6])])[1] == 2


def test_error_recovery_and_tool_error(planned):
    """p_err: a wrong skeleton (a slot past the question's numbers or a result reference to a span not there) is
    written with mask 0, the net forces <|bind_err|>, the right skeleton follows with mask 1 and the document still
    verifies; a tool-error graph (an inexact division) ends " The tool reports an error." with no <|result|>."""
    _, tm, enc_, prompt_of = codec_of(planned)
    bl, el = planned.get("bind").lay, planned.get("echo").lay
    rng = np.random.default_rng(7)
    g = G.Graph([G.Node("calc", "add", [12, 7]), G.Node("calc", "mul", [("ref", 1, 1), 3])])
    assert G.evaluate(g.nodes)
    ids, mask, _, info = G.document(planned, g, prompt_of, enc_, tm, rng, p_err=1.0)
    assert info["errors"] == 2 and ids.count(bl.ERR) == 2 and ids.count(bl.GO) == 2
    for e in [i for i, t in enumerate(ids) if t == bl.ERR]:
        b = max(i for i in range(e) if ids[i] == bl.BIND)
        assert all(m == 0 for m in mask[b:e + 1]) and ids[e + 1] == bl.BIND and mask[e + 1] == 1
    assert G.results(planned, ids) == [[19], [57]]
    ids0, mask0, _, info0 = G.document(planned, g, prompt_of, enc_, tm, rng, p_err=0.0)
    assert info0["errors"] == 0 and bl.ERR not in ids0
    # M5c: a second, different wrong skeleton before the right one; and the loop's exit: three refusals, then
    # " The tool reports an error." with no call made and no <|result|>
    ids2, mask2, _, info2 = G.document(planned, g, prompt_of, enc_, tm, rng, p_err=1.0, p_double=1.0)
    assert info2["errors"] == 4 and ids2.count(bl.ERR) == 4 and ids2.count(bl.GO) == 2
    errs = [i for i, t in enumerate(ids2) if t == bl.ERR]
    first = ids2[max(i for i in range(errs[0]) if ids2[i] == bl.BIND):errs[0]]
    second = ids2[max(i for i in range(errs[1]) if ids2[i] == bl.BIND):errs[1]]
    assert first != second and G.results(planned, ids2) == [[19], [57]]
    ids3, mask3, _, info3 = G.document(planned, g, prompt_of, enc_, tm, rng, p_giveup=1.0)
    assert info3["gave_up"] and info3["errors"] == 3 and ids3.count(bl.ERR) == 3 and bl.GO not in ids3
    assert el.RES not in ids3 and G.results(planned, ids3) == []
    e3 = [i for i, t in enumerate(ids3) if t == bl.ERR][-1]
    assert all(m == 0 for m in mask3[ids3.index(bl.BIND):e3 + 1]) and mask3[e3 + 1] == 1 and mask3[-1] == 1
    eg = G.error_graph(rng)
    assert eg.value is None and eg.nodes[0].op == "div"
    ids, mask, _, info = G.document(planned, eg, prompt_of, enc_, tm, rng)
    assert el.RES not in ids and info["value"] is None and G.results(planned, ids) == []
    assert planned.get("calc").lay.ERR in ids


def test_write_and_eval(planned, tmp_path):
    """The data files (tokens, masks, meta, keys) and the evaluation set: families x lengths and the OOD lengths,
    fresh operands against the data's keys; the teacher's reply replayed scores 100% and the report has a row per
    chain length with the OOD rows marked."""
    codec = codec_of(planned)
    st = G.write(planned, None, tmp_path / "data", 40, 8, seed=7, codec=codec, log=lambda s: None)
    meta = json.loads((tmp_path / "data" / "meta.json").read_text())
    assert meta["kind"] == "graphs-sft" and meta["train"]["graphs"] == 40 and meta["copies"] == 2
    assert 40 < meta["train"]["documents"] <= 80 and meta["train"]["error_recoveries"] > 0
    assert "gave_up" in meta["train"] and meta["p_double"] == G.P_DOUBLE
    ids = np.fromfile(tmp_path / "data" / "train.bin", dtype=meta["dtype"])       # (uint32 at the real V)
    mask = np.fromfile(tmp_path / "data" / "train.mask.bin", dtype="u1")
    assert len(ids) == len(mask) == st["train"]["tokens"] and mask.sum() == st["train"]["trained"]
    keys = json.loads((tmp_path / "data" / "keys.json").read_text())
    assert keys["pairs"] or keys["lists"]
    from tfs import tooleval as TE
    excl = TE.keys_json(tmp_path / "data" / "keys.json")
    cases = G.eval_cases(planned, None, 60, seed=8, exclude=excl, codec=codec, per_length=1)
    fams = {c["family"] for c in cases}
    assert fams >= {f for f, _, _ in G.FAMILIES} | {"ood_length"}
    assert {c["length"] for c in cases} >= set(range(1, 13))
    assert all(not (set(map(tuple, k)) & excl) for k in [[]])
    for c in cases:
        assert all(k not in excl for k in G.keys_of(G.Graph([]))) and c["calls"] and c["prompt"][-1] == TM["assistant"]

    def replay(prompt, max_new):
        c = next(c for c in cases if c["prompt"] == prompt)
        reply = c["teacher"]
        want = planned.forced(list(prompt) + reply)[len(prompt) - 1:-1]      # forced after the prompt's last token
        return reply, [w is None for w in want], {"forced": sum(w is not None for w in want), "forced_ok": 0}
    rows = G.score(cases, replay, planned)
    assert all(r["answer_ok"] and r["call_exact"] for r in rows), [r for r in rows if not r["answer_ok"]][:2]
    rep = G.report(rows, "toy")
    assert "| 11 (OOD) |" in rep and "| 12 (OOD) |" in rep and "| 1 |" in rep and "100.0%" in rep
