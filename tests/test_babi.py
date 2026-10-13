import random
import re

import pytest

from phase0.babi import BABI, BABI_NAMES, F_POOL, M_POOL, Names, check, example, heldout, read_task, rename, task_files

needs_babi = pytest.mark.skipif(not BABI.exists(), reason="bAbI not downloaded (data/babi)")


def test_heldout_names_never_drawn_for_training():
    tr, ho = Names("train"), Names("heldout")
    assert "Brandon" in ho.pool["m"] and "Brandon" not in tr.pool["m"]
    rng = random.Random(0)
    for _ in range(200):
        m = tr.mapping(rng)
        assert not any(heldout(n) for n in m.values())
        assert len(set(m.values())) == len(m)          # distinct within a story
        assert {m[n] for n in BABI_NAMES} & BABI_NAMES == set()
    assert all(heldout(n) for _ in range(50) for n in ho.mapping(rng).values())


def test_rename_keeps_gender_and_lowercase_mentions():
    m = Names("train").mapping(random.Random(1))
    assert m["Mary"] in F_POOL or m["Mary"] not in M_POOL
    assert rename("Where will sumit go? Mary went home.", m) == f"Where will {m['Sumit']} go? {m['Mary']} went home."


def test_check():
    assert check("south, west", "The x. So the answer is south, west.")
    assert not check("kitchen", "So the answer is garden.")
    assert not check("kitchen", "")


@needs_babi
def test_reply_is_supporting_facts_then_answer():
    items = read_task(task_files("train")[2])
    ex = example(2, items[0], random.Random(0), Names("orig"))
    story, q, a, sup = items[0]
    assert ex["reply"] == " ".join(story[i] for i in sup) + f" So the answer is {a}."
    assert check(ex["answer"], ex["reply"])


def test_faithfulness():
    from phase0.babi import faithfulness
    q = "Enzo went to the kitchen. Then he moved to the garden. Mia left. Where is Enzo?"
    rows = [{"question": q, "reply": "Enzo went to the kitchen. Then he moved to the garden. So the answer is garden."},
            {"question": q, "reply": "Enzo went to the garden. So the answer is garden."},       # not a story sentence
            {"question": q, "reply": "Enzoo went to the kitchen. So the answer is kitchen."},    # a name not in the story
            {"question": q, "reply": "So the answer is garden."}]                               # no steps
    assert faithfulness(rows) == {"replies": 4, "unknown_name": 0.25, "exact_steps": 0.25}


@needs_babi
@pytest.mark.parametrize("names", ["train", "heldout"])
def test_answer_names_are_renamed(names):
    """Every answer word that is a name (not a bAbI vocabulary word) occurs in the renamed story, and no answer keeps
    one of bAbI's names (task 5's "Who gave ...?" answers did before the fix)."""
    from phase0.babi import vocabulary
    words, rng, nm = vocabulary(), random.Random(0), Names(names, vocabulary())
    seen = 0
    for task, path in task_files("test").items():
        for item in read_task(path)[:300]:
            ex = example(task, item, rng, nm)
            story = set(re.findall(r"[A-Za-z]+", ex["question"]))
            for w in re.findall(r"[A-Za-z]+", ex["answer"]):
                assert w not in BABI_NAMES and w.lower() not in {n.lower() for n in BABI_NAMES}, (task, ex)
                if w.lower() not in words:
                    seen += 1
                    assert w in story, (task, ex)
            assert all(f in ex["question"] for f in ex["facts"])
    assert seen > 100                                        # task 5 has name answers


def test_faithfulness_supporting_facts():
    from phase0.babi import faithfulness
    q = "Enzo went to the kitchen. Then he moved to the garden. Mia left. Where is Enzo?"
    facts = ["Then he moved to the garden."]
    rows = [{"question": q, "facts": facts, "reply": "Then he moved to the garden. So the answer is garden."},
            {"question": q, "facts": facts, "reply": "Mia left. Then he moved to the garden. So the answer is garden."},
            {"question": q, "facts": facts, "reply": "So the answer is garden."}]
    assert faithfulness(rows) == {"replies": 3, "unknown_name": 0.0, "exact_steps": 0.667, "fact_share": 0.5,
                                  "fact_steps": 0.333}
