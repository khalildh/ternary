import random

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
