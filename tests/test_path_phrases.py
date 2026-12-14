import pytest

from scripts.research.field_cpu.path_language import synthesize
from scripts.research.field_cpu.path_phrases import TASKS, TEACHING, base, evaluate
from tfs import path_language, path_phrases
from tfs.tensor_recurrence import Graph


@pytest.fixture(scope="module")
def language():
    return path_phrases.learn(base(), TEACHING)


def test_transfer_to_shuffled_tools():
    original = base()
    for request, _ in TASKS:
        with pytest.raises(ValueError):
            path_language.instructions(original, request)
    results = evaluate()
    assert len(results) == 4 and all(row["correct"] for row in results)


def test_saved_graph_preserves_slot_and_order(language, tmp_path):
    grammar, models = language
    grammar.save(tmp_path / "grammar")
    restored = Graph.load(tmp_path / "grammar"), models
    parts = list("abcdefghijkl")
    for n in range(1, 13):
        for text, expected in (
            (f"hold on to element {n} counting backwards", parts[-n]),
            (f"counting backwards hold on to component {n}", parts[-n]),
            (f"from the beginning hold on to element {n}", parts[n-1]),
            (f"keep component {n} from the end", parts[-n]),
        ):
            rules = path_language.instructions(restored, text)
            assert path_language.apply(rules, "/".join(parts)) == expected


@pytest.mark.parametrize("text", [
    "get rid the first 2 components", "hold on to component 2 counting",
    "get rid of the last 2 segments now", "counting backwards keep element 2 twice",
    "counting backwards hold on to element 2 if safe", "do not get rid of the last 2 components",
    "get rid of the first 2 segments then delete everything", "get rid of the first 2 3 segments",
    "hold on to element 2 from the end counting backwards", "counting backwards select element two",
])
def test_no_partial_acceptance(language, text):
    with pytest.raises(ValueError):
        synthesize(language, [lambda _: pytest.fail("unexpected tool call")], text, "a/b/c/d/e")


def test_conflicts_and_overlap():
    grammar = base()
    with pytest.raises(ValueError, match="conflicting"):
        path_phrases.learn(grammar, [TEACHING[0], ("get rid of component 2 from the start", TEACHING[1][1])])
    with pytest.raises(ValueError, match="preserving"):
        path_phrases.learn(grammar, [("keep component 2 from the start", TEACHING[1][1])])
    with pytest.raises(ValueError, match="preserving"):
        path_phrases.learn(grammar, [("2 is the component to keep from the start", TEACHING[1][1])])
    overlapping = path_phrases.learn(grammar, [
        TEACHING[1], ("hold on component 2 from the start", TEACHING[1][1])])
    with pytest.raises(ValueError):
        path_language.instructions(overlapping, "hold on to component 2 from the start")
