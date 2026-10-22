"""The next pile (phase0/next_pile.py) and its synthetic generators (examples/next_synth/main.tern).

The generators' documents are checked by independent Python verifiers: every column fact, division step and check of
the self-correcting traces (a check passes exactly when the result it checks is right; a failed check is followed by a
redo; the accepted result is the true one; columns are aligned), the share of traces with a slip; the search traces'
solutions (countdown expressions, maze paths, sudoku grids) and that most traces back up; the recall documents'
answers (the planted key, the listed values, the book's sentences). The interpreter and the compiled program write the
same documents. The corpus builder's pieces: loss masks (chat turns, the token before <|back|>), the injected errors,
whole-document picks with repeats, and the writer.
"""

import json
import random
import re
import subprocess
import sys

import numpy as np
import pytest

from phase0 import next_pile as NP
from tern import target
from ternary.paths import ROOT

MAIN = ROOT / "examples" / "next_synth" / "main.tern"
EOT = "<|endoftext|>"
BACK = "<|back|>"

needs_compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs clang and an ARM64 target")


def interp(mode, out, nbytes, seed, *extra):
    r = subprocess.run([sys.executable, "-m", "tern", str(MAIN), mode, str(out), str(nbytes), str(seed), *map(str, extra)],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def docs_of(path):
    return [d for d in path.read_text().split(EOT) if d]


def chat_parts(d):
    m = re.fullmatch(r"<\|user\|>(.*)<\|end\|><\|assistant\|><\|think\|> (.*) <\|/think\|> (.*)<\|end\|>", d, re.S)
    assert m, d[:300]
    return m.group(1), m.group(2), m.group(3)


@pytest.fixture(scope="module")
def texts(tmp_path_factory):
    """Filler documents and books of made-up sentences for the recall generators."""
    d = tmp_path_factory.mktemp("synth_in")
    r = random.Random(4)
    words = [w for w in "the of and a to in is was he that it his for with as had on be at by this which from her "
             "they she or an were all one but not you are been we their has would there what so if when more who "
             "into some could them its time only my other do than first new very after upon".split()]

    def sentence():
        ws = [r.choice(words) for _ in range(r.randint(8, 24))]
        return ws[0].capitalize() + " " + " ".join(ws[1:]) + r.choice([".", ".", "!", "?"])

    def paragraph():
        return " ".join(sentence() for _ in range(r.randint(2, 6)))

    filler = EOT.join("\n".join(paragraph() for _ in range(r.randint(3, 12))) for _ in range(60)) + EOT
    (d / "filler.txt").write_text(filler)
    books = EOT.join("\n\n".join(paragraph() for _ in range(400)) for _ in range(4)) + EOT
    (d / "books.txt").write_text(books)
    return d


@pytest.fixture(scope="module")
def generated(tmp_path_factory, texts):
    d = tmp_path_factory.mktemp("synth_out")
    stats = {}
    stats["selfcorrect"] = interp("selfcorrect", d / "selfcorrect.txt", 150_000, 3)
    stats["search"] = interp("search", d / "search.txt", 60_000, 3)
    stats["passkey"] = interp("passkey", d / "passkey.txt", 120_000, 3, texts / "filler.txt")
    stats["mqar"] = interp("mqar", d / "mqar.txt", 120_000, 3, texts / "filler.txt")
    stats["bookqa"] = interp("bookqa", d / "bookqa.txt", 150_000, 3, texts / "books.txt")
    return d, stats


# ---------------------------------------------------------------- self-correcting arithmetic

def ev(expr):
    assert re.fullmatch(r"[\d +*-]+", expr), expr
    return eval(expr)  # noqa: S307 (digits and + - * only)


COL = re.compile(r"col \d+ : (?:(?P<lhs>[\d +*-]+?) needs a borrow : )?(?P<expr>[\d +*-]+) = (?P<val>\d+) , "
                 r"write (?P<w>\d)(?: carry (?P<c>\d+))?(?P<b> borrow 1)?$")
DIV = re.compile(r"(\d+) / (\d) = (\d) r (\d)$")


def fact_ok(seg):
    """Whether a column or division step is right (None: not a step)."""
    m = COL.match(seg)
    if m:
        v = int(m["val"])
        if ev(m["expr"]) != v:
            return False
        if m["lhs"] is not None:                       # a borrow: lhs < 0, the expression is lhs + 10
            return ev(m["lhs"]) < 0 and ev(m["expr"]) == ev(m["lhs"]) + 10 and int(m["w"]) == v and m["b"] is not None
        if " - " in m["expr"]:
            return 0 <= v <= 9 and int(m["w"]) == v and m["b"] is None
        return int(m["w"]) == v % 10 and int(m["c"] or 0) == v // 10
    m = DIV.match(seg)
    if m:
        x, d, q, r = map(int, m.groups())
        return divmod(x, d) == (q, r)
    return None


HEAD = re.compile(r"(?:step \d+ : )?(add|subtract|multiply) (\d+) ([-+*]) (\d+)$")
CHECK = re.compile(r"check (\d+) ([-+*/]) (\d+)")
VERDICT = re.compile(r"get (\d+)(?: r (\d+))? , want (\d+)(?: r (\d+))? : (ok|wrong)$")
RESULT = re.compile(r"(?:sum|difference|product) (\d+)$")
ALIGN = re.compile(r"align in (\d+) columns : (\d+) [-+] (\d+)$")


def verify_trace(think):
    """Walk one trace; returns (failed checks, accepted results per block); asserts every rule on the way."""
    for m in re.finditer(r"(\d)" + re.escape(BACK) + r"(\d)", think):
        assert m.group(1) != m.group(2), think
    clean = re.sub(r"\d" + re.escape(BACK), "", think)
    assert BACK not in clean
    segs = clean.split(" . ")
    blocks, failed = [], 0
    i = 0
    while i < len(segs):
        h = HEAD.match(segs[i])
        if not h:
            assert segs[i].startswith("so step"), segs[i]
            i += 1
            continue
        op, a, b = h[3], int(h[2]), int(h[4])
        truth = {"+": a + b, "-": a - b, "*": a * b}[op]
        i += 1
        while True:                                     # attempts until one passes its check
            forward, result, in_check = [], None, False
            while True:
                s = segs[i]
                i += 1
                if s.startswith("check "):
                    in_check = True
                    c = CHECK.match(s)
                    assert c and (int(c[1]), int(c[3])) == ((b, a) if c[2] == "*" else (result, int(c[3]))), (s, result)
                v = VERDICT.match(s)
                if v:
                    break
                if not in_check:
                    forward.append(s)
                    r = RESULT.match(s)
                    if r:
                        result = int(r[1])
                    al = ALIGN.match(s)
                    if al:
                        assert len(al[2]) == len(al[3]) == int(al[1]), s
                else:
                    assert fact_ok(s) is not False, (s, think)
            got, want = (v[1], v[2]), (v[3], v[4])
            ok = v[5] == "ok"
            assert ok == (got == want), s
            assert ok == (result == truth), (s, result, truth)
            # the check computed its own value: verify it independently
            c = CHECK.match([x for x in segs[:i] if x.startswith("check ")][-1])
            R, cop, B = int(c[1]), c[2], int(c[3])
            if cop == "-":
                assert int(got[0]) == R - B and int(want[0]) == a
            elif cop == "+":
                assert int(got[0]) == R + B and int(want[0]) == a
            elif cop == "/":
                assert (int(got[0]), int(got[1])) == divmod(R, B) and (int(want[0]), want[1]) == (a, "0")
            else:
                assert int(got[0]) == R * B and int(want[0]) == result
            if ok:
                assert all(fact_ok(x) is not False for x in forward), forward
                blocks.append((a, op, b, truth))
                break
            failed += 1
            assert segs[i] == "redo", segs[i]
            i += 1
    return failed, blocks


def test_selfcorrect_traces(generated):
    d, stats = generated
    docs = docs_of(d / "selfcorrect.txt")
    assert len(docs) == stats["selfcorrect"]["docs"] > 100
    with_fail = with_back = 0
    for doc in docs:
        q, think, ans = chat_parts(doc)
        failed, blocks = verify_trace(think)
        nums = [int(x) for x in re.findall(r"\d+", q)]
        if ans.startswith("The answer is"):           # word problems: two steps, the second on the first's result
            assert len(blocks) == 2 and blocks[1][0] == blocks[0][3]
            assert int(ans[len("The answer is "):-1]) == blocks[1][3]
            assert {blocks[0][0], blocks[0][2], blocks[1][2]} <= set(nums)
        else:                                          # "a op b = c.": the question's numbers, the accepted result
            a, op, b, c = blocks[0]
            assert len(blocks) == 1 and ans == f"{a} {op} {b} = {c}." and sorted(nums) == sorted([a, b])
        with_fail += failed > 0
        with_back += BACK in think
    assert stats["selfcorrect"]["with_failed_check"] == with_fail
    assert 0.3 <= with_fail / len(docs) <= 0.5, with_fail / len(docs)
    assert 0.05 <= with_back / len(docs) <= 0.2, with_back / len(docs)


# ---------------------------------------------------------------- search

def test_search_traces(generated):
    d, stats = generated
    docs = docs_of(d / "search.txt")
    kinds = {"countdown": 0, "maze": 0, "sudoku": 0}
    backs = 0
    for doc in docs:
        q, think, ans = chat_parts(doc)
        if q.startswith("Find a path"):
            kinds["maze"] += 1
            grid = q.split(":\n", 1)[1].split("\n")
            (sr, sc), = [(r, row.index("S")) for r, row in enumerate(grid) if "S" in row]
            r, c = sr, sc
            step = dict(up=(-1, 0), down=(1, 0), left=(0, -1), right=(0, 1))
            for run in ans.split(" , "):
                name, k = run.split()
                for _ in range(int(k)):
                    r, c = r + step[name][0], c + step[name][1]
                    assert grid[r][c] != "#"
            assert grid[r][c] == "E"
            backs += "dead end" in think
        elif q.startswith("Fill in"):
            kinds["sudoku"] += 1
            puzzle = q.split(":\n", 1)[1].split("\n")
            rows = ans.split("\n")
            for r in range(4):
                assert sorted(rows[r]) == list("1234")
                assert sorted(rows[x][r] for x in range(4)) == list("1234")
                assert all(p in (".", v) for p, v in zip(puzzle[r], rows[r]))
            for br in (0, 2):
                for bc in (0, 2):
                    assert sorted(rows[br + i][bc + j] for i in (0, 1) for j in (0, 1)) == list("1234")
            backs += "back to" in think
        else:
            kinds["countdown"] += 1
            nums = [int(x) for x in re.findall(r"\d+", q)]
            tgt = 24 if q.startswith("Make 24") else nums[-1]
            nums = nums[1:] if q.startswith("Make 24") else nums[:-1]
            expr, val = ans.rsplit(" = ", 1)
            assert int(val) == tgt and abs(eval(expr) - tgt) < 1e-9, ans  # noqa: S307 (digits, + - * / ( ) only)
            assert re.fullmatch(r"[\d +*/()-]+", expr)
            assert sorted(int(x) for x in re.findall(r"\d+", expr)) == sorted(nums)
            backs += "back to" in think or "dead end" in think
    assert all(v > 0 for v in kinds.values()), kinds
    assert kinds == {k: stats["search"][k] for k in kinds}
    assert backs / len(docs) >= 0.6


# ---------------------------------------------------------------- recall

def test_passkey(generated):
    d, _ = generated
    for doc in docs_of(d / "passkey.txt"):
        body, qa = doc.rsplit("\n\n", 1)
        m = re.fullmatch(r"What is the (pass key|secret code)(?: for the ([\w ]+))\? The \1(?: for the \2)? is ([\w-]+)\.",
                         qa) or re.fullmatch(r"What is the (pass key|secret code)()\? The \1 is ([\w-]+)\.", qa)
        assert m, qa
        key = m.group(3)
        if m.group(2):
            assert f"The pass key for the {m.group(2)} is {key}." in body
        else:
            assert re.search(rf"(pass key|secret code) is {re.escape(key)}\.", body, re.I)


def test_mqar(generated):
    d, _ = generated
    for doc in docs_of(d / "mqar.txt"):
        head, queries = doc.split("\n\nThe values of these keys, from the pairs above:\n")
        pairs = dict(re.findall(r"^(\S+) : (\S+)$", head, re.M))
        qs = [ln.split(" : ") for ln in queries.split("\n")]
        assert 4 <= len(qs) <= 16 or len(qs) == len(pairs)
        for k, v in qs:
            assert pairs[k] == v


def flat(s):
    return re.sub(r" +", " ", s.replace("\n", " "))


def test_bookqa(generated, texts):
    d, _ = generated
    books = flat((texts / "books.txt").read_text())
    for doc in docs_of(d / "bookqa.txt"):
        p, qa = doc.split("\n\nQuestion: ")
        fp = flat(p)
        assert fp in books
        m = re.fullmatch(r'Early in the text above, a sentence begins "(.*) \.\.\."\. How does it go on\?\nAnswer: "\.\.\. (.*)"',
                         qa, re.S)
        if m:
            sent = m.group(1) + " " + m.group(2)
        elif qa.startswith("In the text above"):
            m = re.fullmatch(r'In the text above, which sentence comes right after "(.*)"\?\nAnswer: "(.*)"', qa, re.S)
            sent = m.group(1)
            assert m.group(1) + " " + m.group(2) in fp
        else:
            m = re.fullmatch(r'Which of these sentences appears in the text above\?\n\(A\) (.*)\n\(B\) (.*)\nAnswer: '
                             r'\((A|B)\) "(.*)"', qa, re.S)
            a, b, which, sent = m.groups()
            other = b if which == "A" else a
            assert sent == (a if which == "A" else b) and other not in fp
        assert sent in fp
        assert fp.index(sent) < 0.35 * len(fp)


# ---------------------------------------------------------------- interpreter = compiled

@needs_compiled
def test_compiled_matches_interpreter(tmp_path, generated, texts):
    from tern.compiler import build
    d, _ = generated
    exe = tmp_path / "next_synth"
    build(MAIN.read_text(), str(exe), str(MAIN))
    for mode, nb, extra in (("selfcorrect", 150_000, []), ("search", 60_000, []),
                            ("passkey", 120_000, [texts / "filler.txt"]), ("mqar", 120_000, [texts / "filler.txt"]),
                            ("bookqa", 150_000, [texts / "books.txt"])):
        out = tmp_path / f"{mode}.txt"
        subprocess.run([str(exe), mode, str(out), str(nb), "3", *map(str, extra)], check=True, capture_output=True,
                       timeout=120)
        assert out.read_bytes() == (d / f"{mode}.txt").read_bytes(), mode


# ---------------------------------------------------------------- the builder

def test_doc_mask():
    chat = np.array([2, 50, 51, 4, 3, 60, 61, 9, 62, 4, 0], np.uint32)
    m = NP.doc_mask(chat, "chat")
    assert m.tolist() == [0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0]       # assistant turn; 61 (before <|back|>) masked
    text = np.array([40, 41, 9, 42, 43, 0], np.uint32)
    assert NP.doc_mask(text, "text").tolist() == [1, 0, 1, 1, 1, 1]
    assert NP.doc_mask(np.array([2, 50, 4, 0], np.uint32), "text").tolist() == [1, 1, 1, 1]


def toy_followers(V=3 ** 11):
    offsets = np.zeros(V + 1, np.int64)
    nexts, counts = [], []
    for t in range(V):
        offsets[t] = len(nexts)
        if 100 <= t < 200:
            nexts += [t + 1, t + 2, t + 3]
            counts += [5, 3, 2]
    offsets[V] = len(nexts)
    return dict(offsets=offsets, nexts=np.array(nexts, np.int64), counts=np.array(counts, np.int64),
                frequent=np.arange(1000, 1100, dtype=np.int64))


def test_injector():
    inj = NP.Injector(toy_followers(), np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for n in (5, 50, 3000, 9000):
        d = np.r_[rng.integers(100, 200, n - 1), 0].astype(np.uint32)
        out, wrongs = inj(d)
        k = 1 + (n > 2000) + (n > 8000)
        assert len(wrongs) == k and len(out) == n + 2 * k
        assert [int(out[w + 1]) for w in wrongs] == [9] * k
        for w in wrongs:
            prev, wrong, right = int(out[w - 1]), int(out[w]), int(out[w + 2])
            assert wrong != right and (wrong in (prev + 1, prev + 2, prev + 3) or 1000 <= wrong < 1100)
        keep = np.ones(len(out), bool)
        for w in wrongs:
            keep[[w, w + 1]] = False
        assert np.array_equal(out[keep], d)
        m = NP.doc_mask(out, "text")
        assert m[wrongs].sum() == 0 and m.sum() == len(out) - k
    assert inj(np.array([5, 0], np.uint32))[1] == []                # nothing to inject into


def test_pick_rep():
    rng = np.random.default_rng(0)
    starts = np.array([0, 10, 30], np.int64)
    ends = np.array([10, 30, 60], np.int64)
    s, e = NP.pick_rep(starts, ends, 100, rng)
    assert (e - s).sum() >= 100 and 4 <= len(s) <= 6                  # one whole pass + part of a second
    assert sorted(set(s.tolist())) == [0, 10, 30]
    s, e = NP.pick_rep(starts, ends, 25, rng)
    assert len(set(s.tolist())) == len(s)                             # no repeat when one pass is enough


def test_write_docs_masks(tmp_path):
    a = np.array([7, 8, 0, 9, 10, 11, 0], np.uint32) + np.array([100, 100, 0, 100, 100, 100, 0], np.uint32)
    b = np.array([2, 50, 4, 3, 60, 4, 0], np.uint32)
    order = (np.array([1, 0, 0], np.int8), np.array([0, 0, 3]), np.array([7, 3, 7]))
    inj = NP.Injector(toy_followers(), np.random.default_rng(0))
    n, trained, st, longs = NP.write_docs_masks(tmp_path / "t", [a, b], ["text", "chat"], order, inject=[inj, None],
                                                rate=1.0, rng=np.random.default_rng(0), long_min=5)
    ids = np.fromfile(tmp_path / "t.bin", np.uint32)
    m = np.fromfile(tmp_path / "t.mask.bin", np.uint8)
    assert len(ids) == len(m) == n == 7 + 3 + 2 + 4 + 2
    assert ids[:7].tolist() == b.tolist() and m[:7].tolist() == [0, 0, 0, 0, 1, 1, 0]
    assert st[0]["injected_docs"] == 2 and st[0]["back"] == 2 and st[1]["back"] == 0
    assert (m[np.flatnonzero(ids == 9) - 1] == 0).all() and trained == int(m.sum())
    assert longs.tolist() == [[0, 7], [7, 5], [12, 6]]


def test_shares():
    assert abs(sum(s["share"] for s in NP.SOURCES.values()) - 1) < 1e-9
    synth = sum(NP.SOURCES[n]["share"] for n in ("selfcorrect", "search", "passkey", "mqar", "bookqa"))
    assert 0.05 <= synth <= 0.08
    assert set(NP.NOTES) == set(NP.SOURCES)
