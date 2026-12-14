import pytest

from scripts.research.field_cpu.path_language import lessons, synthesize
from scripts.research.field_cpu.path_paraphrases import TASKS, evaluate, word_lessons
from tfs import path_language
from tfs.tensor_recurrence import Graph


@pytest.fixture(scope="module")
def base():
    return path_language.train(lessons())


@pytest.fixture(scope="module")
def language(base):
    return path_language.learn_words(base, word_lessons())


def test_unseen_combinations_in_git(base):
    for request, _ in TASKS:
        with pytest.raises(ValueError):
            path_language.instructions(base, request)
    rows = evaluate()
    assert len(rows) == 6 and all(row["correct"] for row in rows)


def test_reloaded_transfers_direction_and_count(language, tmp_path):
    grammar, models = language
    grammar.save(tmp_path / "language")
    restored = Graph.load(tmp_path / "language"), models
    parts = list("abcdefghijkl")
    for n in range(2, 12):
        for text, expected in (
            (f"remove the first {n} segments", parts[n:]),
            (f"remove the last {n} segments", parts[:-n]),
            (f"select element {n} from the beginning", [parts[n-1]]),
            (f"select element {n} from the end", [parts[-n]]),
        ):
            rules = path_language.instructions(restored, text)
            assert path_language.apply(rules, "/".join(parts)) == "/".join(expected)


@pytest.mark.parametrize("text", [
    "select the first 3 segments", "remove element 2 from the end",
    "select beginning 2 from the element", "remove the middle 2 segments",
    "please never remove the first 3 segments", "remove the last 2 segments unless ready",
    "select element 4 from the start or end", "remove the first 2 segments and upload",
])
def test_decline_before_any_probe(language, text):
    with pytest.raises(ValueError):
        synthesize(language, [lambda _: pytest.fail("unexpected tool call")], text, "a/b/c/d/e")


def test_conflicting_and_unaligned_lessons(base, language):
    phrase, pairs = word_lessons()[0]
    _, other = word_lessons()[2]
    with pytest.raises(ValueError, match="conflicting"):
        path_language.learn_words(base, [(phrase, pairs), ("remove component 2 from the start", other)])
    with pytest.raises(ValueError, match="unique"):
        path_language.learn_words(base, [(phrase, other)])
    with pytest.raises(ValueError, match="one new word"):
        path_language.learn_words(base, [("remove the first 2 segments", pairs)])
    with pytest.raises(ValueError, match="original grammar"):
        path_language.learn_words(language, word_lessons())
