import json
from pathlib import Path

import pytest

from tfs.fact_planner import Graph, prepare, solve

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/planning"


@pytest.mark.parametrize("name,length", [("delivery", 5), ("build", 8)])
def test_plan_after_reload(tmp_path, name, length):
    spec = json.loads((EXAMPLES / f"{name}.json").read_text())
    prepare(spec).save(tmp_path)
    result = solve(Graph.load(tmp_path))
    assert result["reached"] and len(result["plan"]) == length
    facts = set(spec["initial"])
    for label in result["plan"]:
        rule = spec["actions"][label]
        assert set(rule.get("require", [])) <= facts
        assert not facts.intersection(rule.get("exclude", []))
        facts.difference_update(rule.get("remove", []))
        facts.update(rule.get("add", []))
    assert facts == set(result["final"])
    assert set(spec["require"]) <= facts
    assert not facts.intersection(spec.get("exclude", []))


def test_missing_prerequisite_and_empty_plan():
    spec = json.loads((EXAMPLES / "delivery.json").read_text())
    del spec["actions"]["charge"]
    assert not solve(prepare(spec))["reached"]
    spec["initial"] = ["delivered", "at depot"]
    result = solve(prepare(spec))
    assert result["reached"] and result["plan"] == []


def test_temporary_regression_required():
    # One goal already holds. It must be undone to achieve both.
    spec = dict(initial=["closed"], require=["closed", "inside"], actions={
        "open": {"remove": ["closed"]},
        "put in": {"exclude": ["closed"], "add": ["inside"]},
        "close": {"add": ["closed"]}})
    assert solve(prepare(spec))["plan"] == ["open", "put in", "close"]
    with pytest.raises(ValueError, match="limit"):
        prepare(spec, limit=2)
    spec["actions"]["close"]["remove"] = ["closed"]
    with pytest.raises(ValueError, match="contradictory"):
        prepare(spec)
