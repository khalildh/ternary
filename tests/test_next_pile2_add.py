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
