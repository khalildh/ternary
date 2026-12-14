import pytest

from scripts.research.field_cpu.path_language import evaluate, lessons, synthesize
from tfs import path_language
from tfs.tensor_recurrence import Graph


def test_reload_and_generalize_counts(tmp_path):
    grammar, models = path_language.train(lessons())
    grammar.save(tmp_path / "grammar")
    for label, model in models.items():
        model.save(tmp_path / label)
    language = (Graph.load(tmp_path / "grammar"),
                {label: Graph.load(tmp_path / label) for label in models})
    for depth in range(3, 13):
        parts = [f"item{i}" for i in range(depth)]
        for n in range(2, depth):
            for text, expected in (
                (f"drop the first {n} components", parts[n:]),
                (f"drop the last {n} components", parts[:-n]),
                (f"keep component {n} from the start", [parts[n-1]]),
                (f"keep component {n} from the end", [parts[-n]]),
            ):
                rules = path_language.instructions(language, text)
                assert path_language.apply(rules, "/".join(parts)) == "/".join(expected)


@pytest.mark.parametrize("text", [
    "drop the first 5 components", "keep component 0 from the start",
    "keep component 13 from the end", "drop the first few components",
    "never drop the first 2 components", "drop the last 2 components if safe",
    "keep component 3 from the start then drop the last 2 components",
])
def test_decline_before_probing(text):
    language = path_language.train(lessons())
    with pytest.raises(ValueError):
        synthesize(language, [lambda _: pytest.fail("unexpected probe")], text, "a/b/c/d/e")


def test_reject_unidentifiable_count_dependence():
    group = lessons()[0]
    with pytest.raises(ValueError, match="insufficient"):
        path_language.train([group[:1]])
    with pytest.raises(ValueError, match="ambiguous"):
        path_language.train([(("clip 2", (("a/b", "a"),)),)])


def test_shuffled_commands_from_language():
    rows = evaluate()
    assert len(rows) == 6
    assert all(row["correct"] and 5 <= row["calls"] <= 7 for row in rows)
