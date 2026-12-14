import pytest

from scripts.research.field_cpu.config_requests import EXAMPLES, NeedsSection, evaluate, render
from tfs.edit_language import interpret, train
from tfs.tensor_recurrence import Graph


def test_argument_order_and_graph_reload(tmp_path):
    train(EXAMPLES).save(tmp_path / "grammar")
    graph = Graph.load(tmp_path / "grammar")
    assert interpret(graph, "Use 23 for ttl, then rename dns to resolver.") == [
        ("set", "ttl", "23"), ("rename", "dns", "resolver")]
    with pytest.raises(ValueError, match="ambiguous"):
        interpret(train(EXAMPLES+EXAMPLES), "remove ttl")


def test_section_clarification_preserves_other_keys():
    data = b"[one]\n\tjobs = 2\n[two]\n\tjobs = 4\n"
    edits = interpret(train(EXAMPLES), "set jobs to 6")
    with pytest.raises(NeedsSection) as question:
        render(data, edits)
    assert question.value.choices == ["one", "two"]
    assert render(data, edits, "two") == data.replace(b"= 4", b"= 6")
    with pytest.raises(ValueError):
        render(data, edits, "three")


@pytest.mark.parametrize("request_text", [
    "rename dns to not", "rename dns to proxy and drop ttl", "rename dns to proxy; remove ttl",
    "rename dns to proxy and remove ttl unless needed", "rename dns to proxy and",
    "rename dns to proxy and set ttl to -3", "rename dns to proxy and rename dns to alias",
])
def test_decline_incomplete_or_conflicting_instructions(request_text):
    with pytest.raises(ValueError):
        render(b"[dns]\n\tttl = 4\n", interpret(train(EXAMPLES), request_text))


def test_composed_requests():
    report = evaluate()
    assert report["correct"] == 12 and report["clarified"] == 3
    assert report["declined"] == report["unsupported"] == 10
