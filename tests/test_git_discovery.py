import numpy as np
import pytest

from scripts.research.field_cpu.contract_eval import CASES, fixture
from scripts.research.field_cpu.git_config_plan import edit, learn
from scripts.research.field_cpu.git_discovery import bind, discover, effect_graph, signatures
from tfs.config_contract import train, transform
from tfs.tensor_recurrence import Graph


def test_help_boundaries():
    manual = """
    --get-all        get values: name
Action
    --editor         run an editor: name
    --file           write outside: name
    --unset          remove a setting: name [<pattern>]
    --add            append: name value
    --unknown        action: one two

Other
    --get            get: name
"""
    assert signatures(manual) == {"--unset": 1, "--add": 2}


def test_serialized_effect_selection(tmp_path):
    effect_graph(3, 4).save(tmp_path / "effects")
    graph = Graph.load(tmp_path / "effects")
    state = graph.fresh()
    state["targets"][:, 0, :2] = [1, 2]
    state["replies"][0, 2, :2] = [1, 2]
    state["replies"][1, :, :2] = [1, 2]
    state["replies"][2, :, :3] = [1, 2, 3]
    np.testing.assert_array_equal(graph(state)[1]["choice"], [2, 0, -1])


def test_missing_capability():
    case = CASES[0]
    model = train([(fixture(case, i), fixture(case, i, True)) for i in range(2)])
    with pytest.raises(ValueError, match="capability"):
        bind(model, ["--rename-section", None, "--replace-all"])


def test_bind_two_replacements_without_rename():
    def example(i):
        before = f"[scheduler]\n\tjobs = {i}\n\tdelay = {i+3}\n\tname = queue{i}\n".encode()
        after = f"[scheduler]\n\tjobs = 7\n\tdelay = 9\n\tname = queue{i}\n".encode()
        return before, after

    signatures_found, selected = discover()
    assert all(option in signatures_found for option in selected)
    examples = [example(1), example(2)]
    model = train(examples)
    slots = bind(model, selected)
    assert len(slots) == 2
    plan = learn(slots, examples)
    assert plan["status"] == "solved" and len(plan["ids"]) == 2
    before, expected = example(4)
    result = before
    for i in plan["ids"]:
        result = edit(slots[i], result)
    assert result == transform(model, before) == expected
