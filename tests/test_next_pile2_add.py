"""data/next-pile2b (phase0/next_pile2_add.py): the refer-back generator examples/next_synth/refer.tern (its answers
recomputed from the dialogue text, its variety, the compiled program equal to the interpreter), the splice on a tiny
synthetic pile (the base documents unchanged and in order, the new ones interleaved, masks / docsrc / long documents
consistent) and the OASST2 thread builder."""

import json
import os
import re
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

MAIN = ROOT / "examples" / "next_synth" / "main.tern"
TURN = re.compile(r"<\|user\|>(.*?)<\|end\|><\|assistant\|>(.*?)<\|end\|>", re.S)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=ROOT,
                       env=dict(os.environ, TERN_THREADS="2"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    d = tmp_path_factory.mktemp("refer")
    out = d / "refer.txt"
    stats = run([sys.executable, "-m", "tern", str(MAIN), "refer", str(out), "150000", "7"])
    return d, out.read_text(), stats


def dialogues(text):
    docs = [x for x in text.split("<|endoftext|>") if x]
    out = []
    for d in docs:
        turns = TURN.findall(d)
        assert "".join(f"<|user|>{u}<|end|><|assistant|>{a}<|end|>" for u, a in turns) == d, d[:300]
        out.append(turns)
    return out


def test_refer_structure_and_variety(generated):
    _, text, stats = generated
    ds = dialogues(text)
    assert stats["docs"] == len(ds) > 300
    assert all(v > 0 for v in stats["families"].values()), stats
    n = Counter(len(t) for t in ds)
    assert set(n) <= {2, 3, 4, 5} and all(n[k] > 10 for k in (2, 3, 4, 5)), n
    assert stats["distractors"] > 50 and stats["meta"] > 10
    # templates: user turns with numbers and capitalized words masked
    shape = lambda s: re.sub(r"\b[A-Z][a-z]+\b", "W", re.sub(r"\d+", "#", s))  # noqa: E731
    firsts = {shape(t[0][0]) for t in ds}
    follows = {shape(u) for t in ds for u, _ in t[1:]}
    assert len(firsts) > 150 and len(follows) > 400, (len(firsts), len(follows))
    # no special-token spellings inside turns, ASCII only
    assert all(re.fullmatch(r"[\x09\x0a\x20-\x7e]*", u + a) and "<|" not in u + a for t in ds for u, a in t)


def py_eval(code, call):
    ns = {}
    exec(code, ns)
    return eval(call, ns)


def js_to_py(js):
    m = re.search(r"function (\w+)\(([^)]*)\) \{\n  return (.*);\n\}", js)
    expr = m.group(3).replace("Math.max", "max").replace("Math.min", "min")
    return f"def {m.group(1)}({m.group(2)}):\n    return {expr}\n"


def test_refer_answers(generated):
    """The answers, recomputed from the text: arithmetic, letters, the code's values, the budget left, the week's
    totals, the meta questions, appointments, and 'another one' never repeating."""
    _, text, _ = generated
    ds = dialogues(text)
    checked = Counter()
    for t in ds:
        code = None
        for i, (u, a) in enumerate(t):
            for x, op, y, z in re.findall(r"(-?\d+) ([-+x]) (-?\d+) = (-?\d+)\.", a):
                x, y, z = int(x), int(y), int(z)
                assert z == {"+": x + y, "-": x - y, "x": x * y}[op], (u, a)
                checked["arith"] += 1
            for x, y in re.findall(r"(-?\d+) doubled is (-?\d+)", a):
                assert int(y) == 2 * int(x)
            if m := re.fullmatch(r'"(\w+)" has (\d+) letters\.', a):
                assert len(m.group(1)) == int(m.group(2))
                checked["letters"] += 1
            if m := re.fullmatch(r'"(\w+)" backwards is "(\w+)"\.', a):
                assert m.group(1)[::-1] == m.group(2)
            if m := re.search(r"```(python|javascript)\n(.*?)```", a, re.S):
                code = m.group(2) if m.group(1) == "python" else js_to_py(m.group(2))
                compile(code, "<refer>", "exec")
            if m := re.fullmatch(r"(\w+\([-\d, ]+\)) (?:returns|gives) (-?\d+)\.", a):
                assert py_eval(code, m.group(1)) == int(m.group(2)), (code, a)
                checked["code"] += 1
            if a.startswith("Your first message was: ") or a.startswith("You started with: "):
                assert a.split(": ", 1)[1] == f'"{t[0][0]}"'
                checked["meta"] += 1
            if a.startswith("Your previous message was: "):
                assert a.split(": ", 1)[1] == f'"{t[i - 1][0]}"'
            if u in ("Can you repeat your last answer?", "Say that again?", "What did you just say?"):
                assert a == t[i - 1][1]
                checked["meta"] += 1
            if m := re.fullmatch(r"You've sent me (\d+) messages? so far\.", a):
                assert int(m.group(1)) == i
            if m := re.fullmatch(r"You have \$(\d+) left\.", a):
                first = t[0][0]
                total = int(re.search(r"(?:is|have) \$(\d+)", first).group(1))
                spent = 0
                for uu, _ in t[:i]:
                    for x in re.findall(r"(?:spent|Then) \$(\d+)", uu):
                        spent += int(x)
                assert int(m.group(1)) == total - spent, t
                checked["budget"] += 1
            if m := re.fullmatch(r"(\d+) (\S+) in total\.", a):
                vals = [int(x) for x in re.findall(r"(\d+) " + re.escape(m.group(2)) + r" on", t[0][0])]
                assert sum(vals) == int(m.group(1)), t
                checked["tally"] += 1
        # appointments: the setup and the moves, then every "Your X is on D at T."
        if "I have a " in t[0][0] and " at " in t[0][0] and "week" in t[0][0]:
            when = {e: (d, h) for e, d, h in re.findall(r"an? ([a-z' -]+?) on (\w+day) at ([\w: ]+?)(?:,| and|\.)", t[0][0])}
            for u, a in t[1:]:
                if m := re.search(r"(?:Move the|The) ([a-z' -]+?) (?:to|moved to) (\w+day)\.", u):
                    when[m.group(1)] = (m.group(2), when[m.group(1)][1])
                if m := re.fullmatch(r"Your ([a-z' -]+) is on (\w+day) at (.+)\.", a):
                    assert when[m.group(1)] == (m.group(2), m.group(3)), t
                    checked["schedule"] += 1
        if re.search(r"rhymes with|synonym for|another word for", t[0][0]):
            got = re.findall(r'"(\w+)"', t[0][1]) or [t[0][1].strip(".").lower()]
            for u, a in t[1:]:
                if re.search(r"(?i)another|one more|two more", u) and not re.search(r"so far|first|How many", u):
                    got += re.findall(r'"(\w+)"', a)
            assert len(set(got)) == len(got), t
            checked["another"] += 1
    assert all(checked[k] > 3 for k in ("arith", "letters", "code", "meta", "budget", "tally", "schedule")), checked


def test_refer_compiled(generated):
    if not target.RUNS_COMPILED:
        pytest.skip("the compiled program: needs a native target")
    d, text, stats = generated
    exe = d / "next_synth"
    build(MAIN.read_text(), exe, MAIN)
    out = d / "refer.compiled.txt"
    st = run([str(exe), "refer", str(out), "150000", "7"])
    assert st == stats and out.read_text() == text


# ---------------------------------------------------------------- the splice

def chat_doc(rng, n):
    """A chat document: <|user|> words <|end|><|assistant|> words <|end|> <|endoftext|>."""
    k = max(1, n // 2)
    return np.array([2, *rng.integers(17, 1000, k), 4, 3, *rng.integers(17, 1000, n - k), 4, 0], np.uint32)


def test_splice(tmp_path):
    from phase0.next_pile import doc_mask
    from phase0.next_pile2_add import splice_files
    rng = np.random.default_rng(0)
    base = tmp_path / "base"
    base.mkdir()
    docs = [np.concatenate([rng.integers(17, 1000, int(rng.integers(5, 120))), [0]]).astype(np.uint32)
            for _ in range(400)]
    lab = rng.integers(0, 3, len(docs)).astype(np.uint32)
    masks = [rng.integers(0, 2, len(d)).astype(np.uint8) for d in docs]     # (any mask: copied as it is)
    np.concatenate(docs).tofile(base / "train.bin")
    np.concatenate(masks).tofile(base / "train.mask.bin")
    lab.tofile(base / "train.docsrc.bin")
    (base / "docsrc.txt").write_text("web\nbooks\nreplay:chat\n")
    new = []
    for name, n in (("ultrachat_mt", 60), ("refer", 90)):
        ds = [chat_doc(rng, int(rng.integers(4, 80))) for _ in range(n)]
        arr = np.concatenate(ds)
        e = np.cumsum([len(d) for d in ds])
        new.append((name, arr, np.concatenate([[0], e[:-1]]), e))
    out = tmp_path / "out"
    out.mkdir()
    stats, (srcs, st, en), n = splice_files(base, out, new, seed=3, long_min=100)
    tr = np.fromfile(out / "train.bin", np.uint32)
    mk = np.fromfile(out / "train.mask.bin", np.uint8)
    src = np.fromfile(out / "train.docsrc.bin", np.uint32)
    names = (out / "docsrc.txt").read_text().split()
    assert names == ["web", "books", "replay:chat", "ultrachat_mt", "refer"]
    assert len(tr) == len(mk) == n == sum(map(len, docs)) + sum(len(x[1]) for x in new)
    ends = np.flatnonzero(tr == 0) + 1
    starts = np.concatenate([[0], ends[:-1]])
    assert len(src) == len(ends) == len(docs) + 150
    old = src < 3
    # the base documents, in their order, with their masks and labels
    assert np.array_equal(np.concatenate([tr[s:e] for s, e in zip(starts[old], ends[old])]), np.concatenate(docs))
    assert np.array_equal(np.concatenate([mk[s:e] for s, e in zip(starts[old], ends[old])]), np.concatenate(masks))
    assert np.array_equal(src[old], lab)
    # the new ones: every one once, the chat mask, their labels
    for k, (name, arr, s0, e0) in enumerate(new):
        sel = np.flatnonzero(src == 3 + k)
        assert stats[name]["docs"] == len(sel) == len(s0)
        got = sorted(tuple(tr[starts[i]:ends[i]]) for i in sel)
        assert got == sorted(tuple(arr[s:e]) for s, e in zip(s0, e0))
        for i in sel:
            assert np.array_equal(mk[starts[i]:ends[i]], doc_mask(tr[starts[i]:ends[i]], "chat"))
        # spread over the run, not appended: some in the first and in the last quarter
        assert sel.min() < len(src) / 4 and sel.max() > 3 * len(src) / 4
    ln = ends - starts
    longs = np.load(out / "long_docs.npy")
    assert np.array_equal(longs, np.stack([starts[ln >= 100], ln[ln >= 100]], 1))


def test_oasst_threads():
    from phase0.next_pile2_add import norm_key, oasst_threads

    def m(role, text, rank=None, replies=(), **kw):
        return dict(dict(role=role, text=text, rank=rank, replies=list(replies), lang="en", review_result=True,
                         deleted=False), **kw)
    tree = dict(prompt=m("prompter", "Q1", replies=[
        m("assistant", "A1b", rank=1, replies=[m("prompter", "Q2b", replies=[m("assistant", "A2c", rank=0)])]),
        m("assistant", "A1a", rank=0, replies=[
            m("prompter", "Q2a", replies=[m("assistant", "A2a", rank=0), m("assistant", "bad", rank=1, deleted=True)]),
            m("prompter", "Q2x", replies=[]),
        ]),
    ]))
    th = oasst_threads(tree)
    texts = [[t for _, t in x] for x in th]
    assert texts == [["Q1", "A1a", "Q2a", "A2a"], ["Q1", "A1b", "Q2b", "A2c"]]       # rank order; "Q2x" -> 1 turn
    tree["prompt"]["lang"] = "ru"
    assert oasst_threads(tree) == []
    assert norm_key("<|user|>Hello, World<|end|>") == norm_key("hello world")


# ---------------------------------------------------------------- next-pile2c's renderers

def test_coqa_turns():
    from phase0.next_pile2_add import INTROS, NO_ANSWER, coqa_turns, conv
    row = dict(source="wikipedia", story="Ann has a red bike. She rides it to school.",
               questions=["What does Ann have?", "What color is it?", "Where does she ride it?", "Who gave it to her?"],
               answers=dict(input_text=["a bike", "red", "to school,", "unknown"]))
    t = coqa_turns(row)
    assert [r for r, _ in t] == ["user", "assistant"] * 4
    assert any(t[0][1] == i.format(p=row["story"], q="What does Ann have?") for i in INTROS)
    assert [x for _, x in t[1:]] == ["A bike.", "What color is it?", "Red.", "Where does she ride it?", "To school.",
                                     "Who gave it to her?", t[7][1]]
    assert t[7][1] in NO_ANSWER
    assert coqa_turns(row) == t                                   # deterministic
    assert coqa_turns(dict(row, source="race")) is None and coqa_turns(dict(row, source="mctest")) is None
    d = conv(t)
    assert d.startswith("<|user|>") and d.endswith("<|end|>") and d.count("<|assistant|>") == 4


def test_quac_turns():
    from phase0.next_pile2_add import NO_ANSWER, quac_turns
    d = dict(title="Ada Lovelace", background="An English mathematician.", section_title="Early life")
    para = dict(id="C_1_0", context="Ada was born in 1815. She studied mathematics. CANNOTANSWER", qas=[
        dict(question="When was she born?", yesno="x", orig_answer=dict(text="Ada was born in 1815.")),
        dict(question="Did she study?", yesno="y", orig_answer=dict(text="She studied mathematics")),
        dict(question="Who taught her?", yesno="x", orig_answer=dict(text="CANNOTANSWER")),
        dict(question="Was she born in 1900?", yesno="n", orig_answer=dict(text=". Ada was born in 1815,")),
    ])
    t = quac_turns(d, para)
    assert "CANNOTANSWER" not in "".join(x for _, x in t)
    p = "Ada Lovelace\n\nAn English mathematician.\n\nEarly life\n\nAda was born in 1815. She studied mathematics."
    assert p in t[0][1] and t[0][1].rstrip().endswith("When was she born?")
    assert [x for _, x in t[1:]] == ["Ada was born in 1815.", "Did she study?", "Yes. She studied mathematics.",
                                     "Who taught her?", t[5][1], "Was she born in 1900?", "No. Ada was born in 1815."]
    assert t[5][1] in NO_ANSWER
    # the honest reply varies across questions
    many = quac_turns(d, dict(para, qas=[dict(question=f"Q{i}?", yesno="x", orig_answer=dict(text="CANNOTANSWER"))
                                         for i in range(40)]))
    assert len({x for r, x in many if r == "assistant"}) >= 5


def test_codefb_turns():
    from phase0.next_pile2_add import codefb_turns

    def m(r, c):
        return dict(role=r, content=c)
    conv2 = [m("user", "Write f."), m("assistant", "def f(): pass"), m("user", "Execution result: \nNone"),
             m("assistant", "It works."), m("user", "thanks")]
    assert codefb_turns(conv2) == [("user", "Write f."), ("assistant", "def f(): pass"),
                                   ("user", "Execution result: \nNone"), ("assistant", "It works.")]
    assert codefb_turns(conv2[:2]) is None                         # one user turn
    st = Counter()
    packed = [m("user", "Write f."), m("assistant", "a"), m("user", "Write g, which " + "x" * 700), m("assistant", "b")]
    assert codefb_turns(packed, st) is None and st["new_task_followups"] == 1
    long_exec = [m("user", "Write f."), m("assistant", "a"), m("user", "Execution result: " + "1" * 700),
                 m("assistant", "b")]
    assert codefb_turns(long_exec) is not None


def test_smoltalk2_turns_and_dedupe():
    from phase0.next_pile2_add import fresh, norm_key, smoltalk2_turns
    msgs = [dict(role="user", content="Write a haiku."),
            dict(role="assistant", content="<think>\nhmm\n</think>\n\nOld pond"),
            dict(role="user", content="Now in capitals."), dict(role="assistant", content="<think>ok</think>OLD POND")]
    t = smoltalk2_turns(msgs)
    assert t == [("user", "Write a haiku."), ("assistant", "Old pond"), ("user", "Now in capitals."),
                 ("assistant", "OLD POND")]
    assert smoltalk2_turns(msgs[:2]) is None
    assert smoltalk2_turns(msgs[:3] + [dict(role="assistant", content="<think>never closed")]) is None
    st = Counter()
    other = [("user", "Something else"), ("assistant", "ok"), ("user", "more"), ("assistant", "ok")]
    docs = list(fresh([t, t, None, other, [("user", "write a HAIKU!"), ("assistant", "x")]],
                      {norm_key("Something else")}, st))
    assert docs == ["<|user|>Write a haiku.<|end|><|assistant|>Old pond<|end|><|user|>Now in capitals.<|end|>"
                    "<|assistant|>OLD POND<|end|>"]
    assert st == Counter(rows=5, duplicate=2, skipped=1, seen=1)


def test_piles():
    import phase0.next_pile2_add as A
    try:
        A.use("c")
        assert A.BASE.name == "next-pile2b" and A.OUT.name == "next-pile2c" and A.S8["steps"] == 233509
        assert {"ultrachat_mt", "oasst2_mt", "refer", "chat"} <= A.SEEN_LABELS
        assert set(A.NEW) == {"coqa_mt", "quac_mt", "codefb_mt", "smoltalk2_if"}
        assert all(cfg["reader"] in A.READERS for cfg in A.NEW.values())
        assert A.rebuild_cmds()[0].endswith("--pile c tasks")
    finally:
        A.use("b")
    assert A.OUT.name == "next-pile2b" and A.S8["steps"] == 219727 and "refer" in A.NEW
