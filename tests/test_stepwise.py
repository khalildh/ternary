import random

from phase0.finetune_chat import data_arg
from phase0.stepwise import FAMILIES, check, conversation, problem, reply


def test_replies_end_with_their_answer():
    rng = random.Random(0)
    for _ in range(2000):
        p = problem(rng)
        assert check(p, reply(p)) and check(p, reply(p, direct=True)), p
        msgs = conversation(p)["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]


def test_every_family_and_both_yes_no():
    rng = random.Random(1)
    seen = {problem(rng)["family"] for _ in range(500)}
    assert seen == set(FAMILIES)
    answers = {problem(rng, "compare")["answer"] for _ in range(200)}
    assert {"yes", "no"} <= answers


def test_check_rejects_wrong_answers():
    p = problem(random.Random(2), "add")
    wrong = str(int(p["answer"]) + 1)
    assert not check(p, f"So the answer is {wrong}.")
    assert not check(p, "")


def test_data_arg():
    assert data_arg("data/chat/a.jsonl") == ("data/chat/a.jsonl", 1.0)
    assert data_arg("data/chat/a.jsonl:0.4") == ("data/chat/a.jsonl", 0.4)
