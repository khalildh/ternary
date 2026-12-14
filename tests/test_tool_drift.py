from itertools import permutations
import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.tool_drift import Agent, evaluate
from tfs.pipeline_monitor import monitor
from tfs.tensor_recurrence import Graph


def test_monitor_after_reload(tmp_path):
    monitor(2, 3).save(tmp_path / "monitor")
    graph = Graph.load(tmp_path / "monitor")
    first = np.array([[0, 1, 0], [1, 0, 0]])
    second = np.array([[0, 1, 1], [1, 0, 0]])
    current = np.array([[0, 1, 2], [1, 0, 0]])
    state = dict(first=first, second=second, current=current)
    assert not graph(state)[1]["retry"].item()
    current[1, 0] = 0
    obs = graph(state)[1]
    assert obs["failed"].tolist() == [0, 1]
    assert obs["retry"].item()


def test_all_slot_changes():
    data = b"g\nb\nk\na\nm\nh\ni\nf\n"
    for original, changed in permutations(list(permutations(range(3))), 2):
        agent = Agent("monitor_only")
        def invoke(slot, blob):
            rows = blob.splitlines(keepends=True)
            return b"".join((rows[::-1], rows[1:], sorted(rows))[layout[slot]])

        for layout in (original, changed):
            assert agent.answer(invoke, data) == b"k\na\nm\nh\ni\n"
            assert len(agent.program) == 5


def test_real_tools():
    if not all(shutil.which(cmd) for cmd in ("tac", "tail", "sort")):
        pytest.skip("requires GNU utilities")
    result = evaluate(turns=4)
    assert result["policies"]["monitored"]["max_steps"] == 5
    for key in ("always", "monitored", "monitor_only"):
        assert result["policies"][key]["stale"] == 0
        assert result["policies"][key]["abstained"] == 0


def test_abstain_on_persistent_mismatch():
    def invoke(slot, blob):
        rows = blob.splitlines(keepends=True)
        return b"".join((rows[::-1], rows[1:], sorted(rows))[slot])

    agent = Agent("monitor_only")
    # Repeated boundary rows violate the uniqueness assumed by the two examples.
    assert agent.answer(invoke, b"a\n"*9) is None
    assert agent.counts["retries"] == agent.counts["abstained"] == 1
    assert agent.program is None
