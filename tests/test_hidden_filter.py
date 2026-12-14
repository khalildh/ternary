import pytest

from tfs.hidden_filter import apply, closure, infer
from tfs.tensor_recurrence import Graph


def second(data):
    out = bytearray()
    count = 0
    for x in data:
        if x == 10:
            count = 0
        if x == 98:
            count += 1
        out.append(66 if count == 2 and x == 98 else x)
    return bytes(out)


def test_counterexample_splits_hidden_states_and_reloads(tmp_path):
    sparse = infer(b"ab\n", second, [b"bbb"])
    assert apply(sparse, b"bbbb") != second(b"bbbb")
    trained = infer(b"ab\n", second, [b"bbb", b"bbbbbb"])
    assert trained.meta["states"] == 3
    assert trained.meta["refinements"] == 1
    trained.save(tmp_path / "counter")
    graph = Graph.load(tmp_path / "counter")
    data = b"b"+b"a"*1024+b"bbbb\nbab"
    assert apply(graph, data) == second(data)
    assert apply(graph, b"b") == b"b"
    with pytest.raises(ValueError, match="unseen"):
        apply(graph, b"z")


def test_discovery_graph_roundtrip(tmp_path):
    closure(1, 1, 1, 4).save(tmp_path / "table")
    graph = Graph.load(tmp_path / "table")
    state = graph.fresh()
    state["prefix"][1, 0, 0] = 1
    state["full"][0, 0, 0] = 1
    state["full"][1, 0, :2] = [1, 2]
    assert graph(state)[1]["choice"].item() == 0
    state["full"][1, 0, 1] = 1
    assert graph(state)[1]["choice"].item() == -1


def test_binary_variable_emissions():
    def transform(data):
        return data.replace(b"x", b"").replace(b"a", b"\x00\xff")
    graph = infer(b"ax", transform, [b"axa", b"xx"])
    assert graph.meta["states"] == 1
    assert apply(graph, b"") == b""
    assert apply(graph, b"axxaa") == b"\x00\xff"*3


def test_budgets_and_invalid_tools():
    with pytest.raises(ValueError, match="prefix"):
        infer(b"ab", lambda x: x[::-1], [b"ab"])
    with pytest.raises(ValueError, match="budget"):
        infer(b"ab", second, [b"bbb"], budget=3)
    with pytest.raises(ValueError, match="capacity"):
        infer(b"ab", second, [b"bbbbbb"], limit=2)
    with pytest.raises(ValueError, match="oversized"):
        infer(b"ab", second, [b"bbbbbb"], width=3)
    with pytest.raises(ValueError, match="validation"):
        infer(b"ab", second, [b"bc"])


def test_probe_suffixes_distinguish_before_validation():
    model = infer(b"ab", second, [b"ab"], suffixes=[b"bb", b"bb"])
    assert model.meta["states"] == 3
    assert apply(model, b"baaaabbb") == second(b"baaaabbb")
    for word in (b"", b"c"):
        with pytest.raises(ValueError, match="suffixes"):
            infer(b"ab", lambda _: pytest.fail("unexpected call"), [b"ab"], suffixes=[word])
