import pytest

from scripts.research.field_cpu.path_multi import TASKS, TEACHING, base, evaluate
from tfs import path_language, path_phrases
from tfs.tensor_recurrence import Graph


def test_unseen_combinations_reach_git():
    original = base()
    for request, _ in TASKS:
        with pytest.raises(ValueError):
            path_language.instructions(original, request)
    results = evaluate()
    assert len(results) == 6 and all(row["correct"] for row in results)


def test_three_separate_changes_after_reload(tmp_path):
    lesson = "strip away the leading 2 parts", TEACHING[1][1]
    grammar, models = path_phrases.learn(base(), [lesson])
    grammar.save(tmp_path / "grammar")
    restored = Graph.load(tmp_path / "grammar"), models
    parts = list("abcdefghijkl")
    for n in range(2, 12):
        for request, expected in (
            (f"strip away the last {n} components", parts[:-n]),
            (f"drop the leading {n} components", parts[n:]),
            (f"remove the last {n} parts", parts[:-n]),
            (f"strip away the leading {n} parts", parts[n:]),
        ):
            rules = path_language.instructions(restored, request)
            assert path_language.apply(rules, "/".join(parts)) == "/".join(expected)


@pytest.mark.parametrize("phrase", [
    "pick out component component 2 counting backwards",
    "pick out 2 component counting backwards",
    "pick out component 2 from the end please",
    "pick out component 2",
    "pick out component 2 from the start",
    "pick out component 2 counting backwards unless necessary",
    "pick out component 2 counting backwards and pick out component 3",
])
def test_reject_ambiguous_or_unmatched_lessons(phrase):
    with pytest.raises(ValueError):
        path_phrases.learn(base(), [(phrase, TEACHING[0][1])])


def test_reject_conflicting_substitutions_within_one_clause():
    with pytest.raises(ValueError, match="conflicting"):
        path_phrases.learn(base(), [("choose component 2 choose", TEACHING[0][1])])
