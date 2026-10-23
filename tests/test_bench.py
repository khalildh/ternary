"""bench/: the task builders' prompts (lm-evaluation-harness formats), decontamination of training splits, the chat
checks' answer matching and fixed question set, the vision scorers, the runner's table."""

import json

from bench import chat_checks as C
from bench import run as R
from bench import tasks as T
from bench import vision as Vi


def test_harness_prompts():
    hs = {"activity_label": "Roof shingle removal", "ctx_a": "A man is sitting on a roof.", "ctx_b": "he",
          "endings": ["is using wrap [title] to wrap.", "starts pulling up roofing."], "label": "1"}
    assert T.hellaswag_item(hs) == {"context": "Roof shingle removal: A man is sitting on a roof. He",
                                    "choices": [" is using wrap. to wrap.", " starts pulling up roofing."], "gold": 1}
    arc = {"question": "Q?", "choices": {"label": ["1", "2"], "text": ["a", "b"]}, "answerKey": "2"}
    assert T.arc_item(arc) == {"context": "Question: Q?\nAnswer:", "choices": [" a", " b"], "gold": 1}
    assert T.lambada_item({"text": "he said to her hello"}) == {"context": "he said to her", "target": " hello"}
    wg = {"sentence": "Sarah was better than Maria so _ got the easier cases.", "option1": "Sarah", "option2": "Maria",
          "answer": "2"}
    assert T.winogrande_item(wg) == {"contexts": ["Sarah was better than Maria so Sarah",
                                                  "Sarah was better than Maria so Maria"],
                                     "continuation": " got the easier cases.", "gold": 1}


def test_custom_probes_are_fixed():
    add, mul = T.arith_items("+"), T.arith_items("*")
    assert len(add) == len(mul) == 100 and add == T.arith_items("+")
    for it in add + mul:
        a, op, b, _ = it["context"].split()
        v = int(a) + int(b) if op == "+" else int(a) * int(b)
        assert it["choices"][it["gold"]] == f" {v}" and len(set(it["choices"])) == 4
    caps = T.capitals_items()
    assert len(caps) == len(T.CAPITALS) and all(len(set(c["choices"])) == 4 for c in caps)


def test_facts_big_is_fixed_and_balanced():
    """facts_big: same items every build, 4 distinct options with leading spaces, gold balanced per category, no
    context shared with facts / capitals, in NEVER_TRAIN; a changed set is a new benchmark (update the hash)."""
    import hashlib
    from collections import Counter
    items = T.facts_big_items()
    assert items == T.facts_big_items() and 800 <= len(items) <= 1000
    for it in items:
        assert len(set(it["choices"])) == 4 and all(c.startswith(" ") for c in it["choices"])
        assert 0 <= it["gold"] < 4 and it["category"]
    for cat in {it["category"] for it in items}:
        n = Counter(it["gold"] for it in items if it["category"] == cat)
        assert max(n.values()) - min(n.get(g, 0) for g in range(4)) <= 1, cat
    ctxs = [it["context"] for it in items]
    assert len(set(ctxs)) == len(ctxs)
    assert not set(ctxs) & {it["context"] for it in T.facts_items() + T.capitals_items()}
    assert "facts_big" in T.NEVER_TRAIN and "facts_big" in T.EVAL_TASKS
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    assert hashlib.sha256(text.encode()).hexdigest()[:12] == "ae9b3b5e73cd"


def test_decontamination():
    ev = [{"context": "one two three four five six seven eight nine ten eleven twelve thirteen", "choices": [" x"],
           "gold": 0}, {"context": "Question: why is the sky blue?\nAnswer:", "choices": [" a"], "gold": 0}]
    d = T.Decontaminator()
    d.add(ev)
    tr = [{"context": "zero one two three four five six seven eight nine ten eleven twelve thirteen", "choices": [" y"],
           "gold": 0},                                                   # shares a 13-gram
          {"context": "Question: Why is the sky blue?\nAnswer:", "choices": [" b"], "gold": 0},   # same context
          {"context": "Question: why is grass green?\nAnswer:", "choices": [" c"], "gold": 0}]
    keep, dropped = d.clean(tr)
    assert dropped == 2 and keep == tr[2:]


def test_chat_matching():
    assert C.check("The capital is Lisbon.<|end|>", ["lisbon"], "word")
    assert not C.check("<|user|>Lisbon", ["lisbon"], "word")                    # after a marker: not the reply
    assert C.check("2 + 3 = 5", ["5"], "number", "Please compute 2 + 3.")       # operands skipped
    assert not C.check("2 + 3 = 6", ["5"], "number", "Please compute 2 + 3.")
    assert C.check("Sure: 42", ["42"], "number", "Repeat the number 42.")        # the answer itself is in the question
    assert C.check("seven days", ["7"], "number") and not C.check("five then 7", ["5"], "number")
    assert C.check("No, it is not. Yes.", ["no"], "yesno") and not C.check("Yes, no", ["no"], "yesno")
    assert C.rep4([1, 2, 3, 4, 1, 2, 3, 4]) == 1 - 4 / 5 and C.rep4([1, 2]) == 0.0


def test_chat_question_set_is_fixed():
    """A changed question set is a new benchmark: update the hash (and docs/modelbench.md) deliberately."""
    assert len(C.QUESTIONS) == 50 and {k for k, *_ in C.QUESTIONS} == set(C.KINDS)
    assert C.questions_hash() == 0x9659b9e


def test_vision_scorers():
    def loglik(image, ctx, cont):
        return (-1.0 if "dog" in cont else -2.0), 2
    items = [{"image": "a.jpg", "question": "What is it?", "choices": ["cat", "dog"], "gold": 1}]
    m = Vi.score_vqa(loglik, items)
    assert m["vqa.acc"] == 1.0 and m["vqa.chance"] == 0.5
    assert Vi.score_captions(loglik, [{"image": "a.jpg", "caption": "a dog"}])["caption.nll"] == 0.5


def test_table(tmp_path):
    rec = {"model": "m", "metrics": {"lm.nll": 3.0, "tasks.hellaswag.acc_norm": 0.3, "tasks.hellaswag.chance": 0.25,
                                     "tasks.hellaswag.acc_se": 0.01, "chat.acc": 0.1}}
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    t = R.table(p)
    assert "| m | 3.000 | - | - | 30.0 |" in t and "| chance | - | - | - | 25.0 |" in t and "±1.0" in t
