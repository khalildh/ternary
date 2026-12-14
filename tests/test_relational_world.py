import json
from pathlib import Path

import pytest

from tfs.fact_planner import Graph, solve
from tfs.relational_world import compile_task, fit, ground

ROOT = Path(__file__).resolve().parents[1] / "examples/planning"


def example(name):
    return json.loads((ROOT / (name+".json")).read_text())


def test_transfer_after_reload(tmp_path):
    model = json.loads(json.dumps(fit(example("observations"))))
    assert ground(model, "move new x y") == dict(
        require=["at new x", "route x y"], exclude=["closed y"],
        add=["at new y"], remove=["at new x"])
    task = example("transfer")
    compile_task(model, task).save(tmp_path)
    result = solve(Graph.load(tmp_path))
    assert result["reached"] and result["plan"] == [
        "move book desk cart", "open shelf", "move book cart shelf"]
    assert "at pen desk" in result["final"]
    task["actions"].remove("open shelf")
    assert not solve(compile_task(model, task))["reached"]


def test_observation_order_and_argument_binding():
    rows = example("observations")
    assert fit(rows) == fit(rows[::-1])
    for bad in ("move x a a", "move x a", "fly x", "open  a"):
        with pytest.raises(ValueError):
            ground(fit(rows), bad)


@pytest.mark.parametrize("sample,reason", [
    (dict(before=[], action="open x", after=[]), "indistinguishable"),
    (dict(before=["closed x"], action="open x", after=["closed x"]), "inconsistent"),
    (dict(before=[], action="open x", after=["closed y"]), "outside"),
    (dict(before=[], action="open x y", after=[]), "arity"),
    (dict(before=[], action="stop", after=None), "no successes")])
def test_reject_incompatible_evidence(sample, reason):
    with pytest.raises(ValueError, match=reason):
        fit(example("observations")+[sample])


def test_zero_arity_and_idempotence():
    rows = [dict(before=[], action="start", after=["ready"]),
            dict(before=["ready"], action="start", after=["ready"])]
    assert ground(fit(rows), "start") == dict(require=[], exclude=[], add=["ready"], remove=[])


def test_discover_with_reserved_states():
    from tfs.discovery import discover

    def probe(action, before):
        assert set(before) != {"ready x", "noise x"}
        if "ready x" not in before or "busy x" in before:
            return None
        return sorted(set(before) | {"done x"})

    actions = {"run x": ["ready x", "busy x", "noise x", "done x"]}
    seeds = lambda _: [[], ["ready x"], ["ready x", "done x"]]
    allowed = lambda _, s: s != {"ready x", "noise x"}
    model, rows = discover(actions, probe, seeds, allowed)
    assert ground(model, "run y") == dict(require=["ready y"], exclude=["busy y"],
                                           add=["done y"], remove=[])
    assert len(rows) == len({tuple(row["before"]) for row in rows})
    with pytest.raises(ValueError, match="coverage"):
        discover(actions, probe, lambda _: [[]])


def test_random_world_replay():
    from scripts.research.field_cpu.transfer_eval import trial
    result = trial(0, 0)
    assert result["optimal"] and result["exact"] == result["held_out"]
    assert result["probes"] < 24*12
