"""The clock takes its prompt and feedback from numerical graph wires."""
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.research.field_cpu.lowered_actor import D, Graph, SLOTS, V, add_request, region
from scripts.research.field_cpu.lowered_eval import episode, exact
from scripts.research.field_cpu.lowered_train import conversations


def test_masks_are_actor_private():
    first, second, root = conversations([(15, 7, 2, 9), (86, 9, 2, 18)])
    assert first[1] == second[1] == [0]*7 + [1]*3
    ids, mask = root
    assert len(ids) == len(mask) == 32
    assert [t for t, m in zip(ids[7:], mask[7:]) if not m] == [
        D.RESULT, D.NUM+9, D.DONE, D.RESULT, D.NUM+18, D.DONE]
    assert ids[-3:] == [D.PUBLISH, D.NUM+18, D.RET]


def test_lowered_memory_and_decision(tmp_path):
    # A single synthetic halt edge isolates the newly lowered nodes.
    g = Graph()
    g.meta.update(vocabulary=V, capacity=7)
    for k, n in (("regs",len(region.REGS)), ("fault",1), ("p",7), ("prompt_length",1)):
        g.outputs[k] = g.state(k, np.zeros(n, np.int64))
    halt = np.zeros(len(region.REGS), np.int64)
    halt[region.REGS.index("halt")] = 1
    g.outputs["regs"] = g.const(halt)
    g.observers["prompt"] = g.op("pack", "s:p", "s:prompt_length")
    weights = np.zeros((30, 769), np.int64)
    weights[1, 0] = 2
    weights[2, 0] = 2
    add_request(g, np.r_[1, 30, weights.ravel()]).save(tmp_path)
    g = Graph.load(tmp_path)
    s = g.fresh()
    s["operands"][:] = [7, 2]
    s["instruction"][0] = 1
    s["lesson"][:] = 1
    result, diag = g(s)
    assert diag["program"].item() == 1  # tied scores select first, lesson unavailable now
    assert diag["prompt"].tolist() == [0, D.CHAIN, D.NUM+7, 85, D.NUM+2, D.UNKNOWN, D.QEND, 7]
    assert s["valid"].sum() == 0 and result["valid"].sum() == 1
    idle, diag = g(result)
    assert not diag["memory_write"].item()
    assert all(np.array_equal(result[k], idle[k]) for k in result)
    result["regs"] = np.zeros_like(halt)
    result["lesson"] = np.array([3])
    revised, diag = g(result)
    assert diag["program"].item() == 0
    assert revised["cursor"].item() == 1
    assert revised["actions"][0] == 2
    for i in range(SLOTS):
        revised["regs"] = np.zeros_like(halt)
        revised["instruction"] = np.full(768, i+2)
        revised, _ = g(revised)
    assert revised["valid"].sum() == SLOTS and revised["cursor"].item() == 1
    assert not np.any(np.all(revised["keys"] == s["instruction"], axis=1))
    for fault, lesson in ((1, 2), (0, 31), (0, 0)):
        s["fault"][:] = fault
        s["lesson"][:] = lesson
        assert g(s)[0]["valid"].sum() == 0


def test_trained_graph_without_callbacks():
    path = os.getenv("TERN_LOWERED_GRAPH")
    if not path:
        pytest.skip("requires exported continual actor")
    graph = Graph.load(Path(path))
    x = np.zeros(768, np.int8)
    _, memory = episode(graph, x, 5, 2, lesson=8)  # add, then multiply
    row, saved = episode(graph, x, 7, 2, memory)
    assert exact(row, (15, 86), 7, 2)
    assert row["events"] == [9, 18]
    assert all(np.array_equal(saved[k], memory[k]) for k in memory)
