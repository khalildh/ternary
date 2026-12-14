from itertools import permutations

import pytest

from scripts.research.field_cpu.path_language import lessons, synthesize
from scripts.research.field_cpu.path_order import LESSON, TASKS, evaluate
from scripts.research.field_cpu.path_paraphrases import word_lessons
from tfs import path_language
from tfs.tensor_recurrence import Graph


@pytest.fixture(scope="module")
def base():
    return path_language.learn_words(path_language.train(lessons()), word_lessons())


def test_transfer_to_git(base):
    for request, _ in TASKS:
        with pytest.raises(ValueError):
            path_language.instructions(base, request)
    results = evaluate()
    assert len(results) == 4 and all(row["correct"] for row in results)


def test_saved_graph_accepts_exactly_two_orders(base, tmp_path):
    grammar, models = path_language.learn_order(base, *LESSON)
    grammar.save(tmp_path / "grammar")
    language = Graph.load(tmp_path / "grammar"), models
    accepted = set()
    for words in permutations("select element 4 from the end".split()):
        text = " ".join(words)
        try:
            rules = path_language.instructions(language, text)
        except ValueError:
            continue
        assert path_language.apply(rules, "a/b/c/d/e/f") == "c"
        accepted.add(text)
    assert accepted == {"select element 4 from the end", "from the end select element 4"}


def test_preserve_argument_and_direction(base):
    language = path_language.learn_order(base, *LESSON)
    parts = list("abcdefghijkl")
    for count in range(1, 13):
        for direction, index in (("beginning", count-1), ("end", -count)):
            text = f"from the {direction} select element {count}"
            rules = path_language.instructions(language, text)
            assert path_language.apply(rules, "/".join(parts)) == parts[index]
    original = path_language.instructions(language, "remove the last 3 segments")
    assert path_language.apply(original, "a/b/c/d") == "a"


def test_wrong_direction_or_repeated_tokens_fail_teaching(base):
    for phrase in ("from the end keep component 2", "from the start keep keep 2",
                   "keep component 2 from the start", "from the start keep component 2 then remove"):
        with pytest.raises(ValueError):
            path_language.learn_order(base, phrase, LESSON[1])


@pytest.mark.parametrize("request_text", [
    "from the end never select element 3", "from the end select element 3 unless safe",
    "from the start keep component 3 and publish", "from the end select element zero",
    "from the start remove element 3", "from the end select element 3 or 4",
])
def test_invalid_requests_never_reach_tools(base, request_text):
    language = path_language.learn_order(base, *LESSON)
    with pytest.raises(ValueError):
        synthesize(language, [lambda _: pytest.fail("unexpected tool")], request_text, "a/b/c/d")
