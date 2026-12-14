from itertools import product

import pytest

from scripts.research.field_cpu.path_contrasts import BACK, FRONT, TASKS, TEACHING, base, evaluate
from scripts.research.field_cpu.path_language import synthesize
from tfs import path_language, path_phrases
from tfs.tensor_recurrence import Graph


def test_holdout_vs_whole_phrase_learning():
    baseline = path_phrases.learn(base(), TEACHING)
    for request, _ in TASKS:
        with pytest.raises(ValueError):
            path_language.instructions(baseline, request)
    rows = evaluate()
    assert len(rows) == 6 and all(row["correct"] for row in rows)


def test_reload_all_recombinations(tmp_path):
    grammar, models = path_phrases.learn_contrasts(base(), reversed(TEACHING))
    grammar.save(tmp_path / "grammar")
    language = Graph.load(tmp_path / "grammar"), models
    parts = list("abcdefghijkl")
    for verb, direction, n in product(("trim", "discard"),
                                      ("leading", "initial", "trailing", "final"), range(2, 12)):
        text = f"{verb} {direction} {n} components"
        expected = parts[n:] if direction in ("initial", "leading") else parts[:-n]
        rules = path_language.instructions(language, text)
        assert path_language.apply(rules, "/".join(parts)) == "/".join(expected)


def test_separate_only_after_supporting_contrast():
    language = path_phrases.learn_contrasts(base(), TEACHING[::2])
    rules = path_language.instructions(language, "trim leading 3 components")
    assert path_language.apply(rules, "a/b/c/d") == "d"
    with pytest.raises(ValueError):
        path_language.instructions(language, "trim initial 3 components")


def test_conflicting_directions():
    with pytest.raises(ValueError, match="conflicting"):
        path_phrases.learn_contrasts(base(), (
            *TEACHING[:2], ("discard leading 2 components", BACK),
            ("discard trailing 2 components", FRONT)))


@pytest.mark.parametrize("text", [
    "trim 2 components", "discard middle 2 components", "leading trim 2 components",
    "discard initial final 2 segments", "trim leading 3 components except files",
    "trim trailing 2 components then execute", "trim leading 2 components or discard final 3 segments",
])
def test_unsupported_requests_stop_before_tools(text):
    language = path_phrases.learn_contrasts(base(), TEACHING)
    with pytest.raises(ValueError):
        synthesize(language, [lambda _: pytest.fail("unexpected tool call")], text, "a/b/c/d/e")
