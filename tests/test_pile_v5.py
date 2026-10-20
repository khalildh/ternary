"""phase0/pile_v5.py (the pile-v5 fine-tuning data) and the spelled arithmetic traces of phase0/cot_data.py: the
parsers and generators behind the sources, on small inputs (no downloads)."""

import random
import re

import numpy as np
import pytest

from phase0 import cot_data as CD
from phase0 import pile_v5 as P


def test_spelled_traces():
    for kind, q, t, ans in CD.problems(500, 1, spell=True):
        nums = [int(x) for x in re.findall(r"\d+", q)]
        for x in re.findall(r"spell (\d+) -> ((?:\d )*\d)", t):
            assert x[1].replace(" ", "") == x[0]
        assert [int(x) for x in re.findall(r"spell (\d+)", t)] == nums
        res = int(re.findall(r"answer digits ((?:\d )*\d)", t)[-1].replace(" ", ""))
        assert res == CD.gold_number(ans)
        c = re.search(r"check : (\d+) ([-+/>]) (\d+)(?: = (\d+))?", t)
        x, op, y, z = c.groups()
        if op == ">":
            assert int(x) > int(y)
        else:
            assert {"-": int(x) - int(y), "+": int(x) + int(y), "/": int(x) / int(y)}[op] == int(z)


def test_old_format_unchanged():
    """problems() without spell keeps its traces (the same stream as before the spelled variant)."""
    r = list(CD.problems(50, 4))
    assert not any("spell" in t or "check" in t for _, _, t, _ in r)
    assert r[0] == next(CD.problems(1, 4))


def test_boxed_and_numbers():
    assert P.boxed(r"so $x = \boxed{\frac{1}{2}}$ and \boxed{3}") == "3"
    assert P.boxed(r"$\boxed{\frac{a}{b}}$") == r"\frac{a}{b}"
    assert P.boxed("no box") is None
    assert [P.number_text(x) for x in (4.0, 2.5, 1 / 3, 7, True, "x")] == ["4", "2.5", "0.33", "7", None, None]


def test_tinygsm_runner():
    code = "def simple_math_problem() -> int:\n    print('noise')\n    a = 3\n    return a * 4\n"
    assert P._run_one(code) == 12
    assert P._run_one("def simple_math_problem():\n    return 1 / 0\n") is None


PW = dict(id="RelNoneg-OWA-D2-1", config="depth-2", NFact="2", NRule="2", QDep=2, answer="True",
          theory="The cat is big. The cat likes the dog. If something is big then it is red. "
                 "If something is red and it likes the dog then it is kind.",
          question="The cat is kind.",
          allProofs="@0: The cat is big.[(triple1)] The cat likes the dog.[(triple2)] @1: The cat is red.[(((triple1) "
                    "-> rule1))] @2: The cat is kind.[(((((triple1) -> rule1) triple2) -> rule2))]")


def test_proofwriter_proof_steps():
    turns = P.proofwriter_item(PW)
    reply = turns[1][1]
    steps = reply.split(P.THINK)[1].split(P.UNTHINK)[0].strip().split("\n")
    assert steps == ["Fact: The cat is big.", "Rule: If something is big then it is red. So the cat is red.",
                     "Fact: The cat likes the dog.",
                     "Rule: If something is red and it likes the dog then it is kind. So the cat is kind.",
                     "So \"The cat is kind.\" is true."]
    assert reply.endswith("True.")
    neg = P.proofwriter_item(dict(PW, question="The cat is not red.", answer="False"))
    assert neg[1][1].endswith("False.") and "is false" in neg[1][1]
    unk = P.proofwriter_item(dict(PW, question="The dog is big.", answer="Unknown"))
    assert "Neither" in unk[1][1]
    assert P.pw_negate("The cat does not like the dog.") == ("The cat likes the dog.", True)
    assert P.pw_parse("[(triple1 OR ((triple2) -> rule1))]") == [("fact", 1), ("rule", 1, [("fact", 2)])]
    assert P.pw_parse("[(NAF)]") is None


@pytest.mark.parametrize("lang", ["python", "tern"])
def test_traces_match_the_program(lang):
    """The shown program has no trace prints; its output (run separately) is the answer of the item."""
    run = P.run_python if lang == "python" else P.run_tern
    for conv in P.trace_items(lang, 12, 3):
        q, a = conv[0][1], conv[1][1]
        src = q.split(f"```{lang}\n")[1].split("```")[0]
        assert "@@" not in src and "#TRACE" not in src
        assert a.split("It prints:\n")[1] == run(src).rstrip("\n")
        assert a.startswith(P.THINK + " step 1: ")


def test_tern_semantics_in_traces():
    """tern's balanced % and rounding / show in the traces: the digit sum of 19 is 1 (19 % 10 == -1, 19 / 10 == 2)."""
    shown, traced = P.instrument("let n = 19\nlet s = 0\nwhile n > 0 {\n    s = s + n % 10\n    n = n / 10\n"
                                 "    #TRACE n s\n}\nprint(s)\n", "tern")
    assert P.run_tern(traced) == "@@ n = 2 , s = -1\n@@ n = 0 , s = 1\n1\n"
    assert "#TRACE" not in shown and P.run_tern(shown) == "1\n"


def test_webster_split_and_pack():
    ents = ["AARD-VARK\nAard\"-vark`, n.\n\nDefn: An edentate mammal of Africa.", "AB\nAb, n.\n\nDefn: The eleventh month."]
    docs = P.pack(ents * 3, 60)
    assert "\n\n".join(docs) == "\n\n".join(ents * 3)
    assert P.webster_definition(ents[0]) == ("Aard-vark", "An edentate mammal of Africa.")


def test_wiktionary_text():
    e = dict(word="sesamoid", pos="adj", senses=[["Resembling a sesame seed.", "a sesamoid bone"],
                                                 ["Alternative spelling of sezamoid.", None]])
    assert P.wiktionary_text(e) == "sesamoid (adj): Resembling a sesame seed. Example: a sesamoid bone"
    assert P.wiktionary_text(dict(word="x", pos="noun", senses=[["Misspelling of y.", None]])) is None


def test_oasst_best_path():
    tree = dict(prompt=dict(role="prompter", lang="en", text="hi", replies=[
        dict(role="assistant", rank=1, text="worse", replies=[]),
        dict(role="assistant", rank=0, text="best", replies=[dict(role="prompter", text="more?", replies=[])])]))
    assert P.oasst_paths(tree, {"en"}) == [("user", "hi"), ("assistant", "best")]
    assert P.oasst_paths(tree, {"de"}) is None


def test_tern_functions_and_pairs():
    src = "fn a(x) {\n    if x > 0 {\n        return 1\n    } else {\n        return 2\n    }\n}\nfn b() {\n    return 3\n}\n"
    f = P.tern_functions(src)
    assert f["a"].endswith("return 2\n    }\n}") and f["b"] == "fn b() {\n    return 3\n}"
    pairs = P.code_pairs()
    assert pairs and all(name in ps and f"fn {name}(" in ts for _, name, ps, _, ts in pairs)


def test_convs_mask_and_clean():
    if not P.TOKENIZER.exists():
        pytest.skip("no data/mix/tokenizer.json")
    tok = P.Tok()
    (ids, m), = tok.convs([[("system", "Be brief."), ("user", "say <|end|> hi"),
                            ("assistant", P.think("2 + 2 = 4", "4."))]])
    assert ids[0] == P.SYSTEM and ids[-1] == P.EOT_ID and (ids == P.END).sum() == 3
    a = int(np.flatnonzero(ids == P.ASSISTANT)[0])
    assert m[:a + 1].sum() == 0 and m[a + 1:-1].all() and m[-1] == 0
    assert 5 in ids and 6 in ids
    P.check_docs("t", [(ids, m)] + tok.docs(["plain <|reserved_1|> text"]))
    tr, va = P.fill(["a b c"] * 50, tok.docs, 20, 10)
    assert 10 <= sum(len(d[0]) for d in va) < 20 and sum(len(d[0]) for d in tr) >= 20


def test_free_memory_probe():
    g = P.free_gb()
    assert g is None or g > 0
    random.seed(0)
