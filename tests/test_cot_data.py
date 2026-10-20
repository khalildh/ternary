"""phase0/cot_data.py: every trace's steps are true and end in the right answer; the conversation encodes in the chat
template with the think markers; answers parse back."""

import random
import re

import numpy as np
import pytest

from phase0 import cot_data as CD


@pytest.mark.parametrize("seed", range(3))
def test_traces_are_correct(seed):
    r = random.Random(seed)
    for _ in range(3000):
        a, b = r.randint(0, 99999), r.randint(0, 99999)
        assert CD.add_trace(a, b)[1] == a + b
        hi, lo = max(a, b), min(a, b)
        assert CD.sub_trace(hi, lo)[1] == hi - lo
        d = r.randint(2, 9)
        assert CD.mul1_trace(a, d)[1] == a * d
        b2 = r.randint(10, 99)
        assert CD.mul2_trace(a % 1000, b2)[1] == (a % 1000) * b2


def test_steps_are_true_facts():
    """Every 'x op y [+ c] = z' in every trace holds."""
    pat = re.compile(r"(\d+) ([+*-]) (\d+)(?: \+ (\d+))? = (\d+)")
    for kind, q, t, ans in CD.problems(2000, 7):
        for x, op, y, c, z in pat.findall(t):
            v = {"+": int(x) + int(y), "-": int(x) - int(y), "*": int(x) * int(y)}[op] + (int(c) if c else 0)
            assert v == int(z), (kind, t)
        if kind != "cmp":
            assert int(re.findall(r"digits ((?:\d )*\d)", t)[-1].replace(" ", "")) == CD.gold_number(ans)


def test_word_and_cmp_answers():
    for kind, q, t, ans in CD.problems(2000, 3, kinds=("word", "cmp"), weights=(1, 1)):
        nums = [int(x) for x in re.findall(r"\d+", q)]
        if kind == "cmp":
            assert CD.gold_number(ans) == max(nums)


def test_encoding_and_parse():
    from tokenizers import Tokenizer
    path = CD.DATA / "mix" / "tokenizer.json"
    if not path.exists():
        pytest.skip("no data/mix/tokenizer.json")
    tok = Tokenizer.from_file(str(path))
    kind, q, t, ans = next(CD.problems(1, 0))
    ids = CD.encode_conv(tok, CD.conversation(q, t, ans))
    assert ids[0] == 2 and ids[-1] == 0 and 3 in ids and 5 in ids and 6 in ids
    from phase0.sft_data import chat_mask
    m = chat_mask(ids)
    a = int(np.flatnonzero(ids == 3)[0])
    assert m[:a + 1].sum() == 0 and m[a + 1:-1].all()
    assert CD.answer_number(f"{CD.THINK} {t} {CD.UNTHINK} {ans}") == CD.gold_number(ans)
