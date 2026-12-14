"""Program split, actor masking, and saved four-call graph regression checks."""
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.research.field_cpu.chain_train import T, WIDTH, programs
from scripts.research.field_cpu.chain_policy import EXTRA, FIRST, NEW, REST, TAIL, NEXT, combine
from scripts.research.field_cpu.chain_transfer import NEW_FIRST, NEW_REST
from scripts.research.field_cpu.agent_trial import prompts
from scripts.research.field_cpu.lowered_train import conversations, D
from scripts.research.field_cpu.lowered_eval import Graph, episode, exact


def test_splits():
    for n in (3, 4):
        train, test = set(programs(n)), set(programs(n, True))
        assert len(train | test) == 5**n and not train & test
    trained = {text for i in range(8) for text in prompts(i)[:24]}
    trained.update(phrase for group in EXTRA+TAIL for phrase in group)
    assert not trained.intersection(NEW+NEXT)
    assert not trained.intersection(FIRST+REST)
    trained.update(FIRST+REST)
    assert not trained.intersection(NEW_FIRST+NEW_REST)
    assert combine("double it", np.zeros(768, np.int8)).dtype == np.int8


def test_four_call_mask():
    trace = [(15, 7, 2, 9), (86, 9, 2, 18), (85, 18, 2, 16), (15, 16, 2, 18)]
    *children, (root, mask) = conversations(trace, WIDTH)
    assert len(children) == 4 and len(root) == len(mask) == T
    assert root[:9] == [D.BOS, D.CHAIN, D.NUM+7, 15, D.NUM+2, 86, 85, 15, D.QEND]
    for k, (_, _, _, result) in enumerate(trace):
        pos = 9+k*11
        assert mask[pos:pos+11] == [1]*8+[0]*3
        assert root[pos+8:pos+11] == [D.RESULT, D.NUM+result, D.DONE]
    with pytest.raises(ValueError):
        next(conversations(trace + trace, WIDTH))


def test_four_call_export():
    folder = os.getenv("TERN_FOUR_CALL")
    if not folder:
        pytest.skip("requires trained graph and evaluation features")
    folder = Path(folder)
    graph = Graph.load(folder / "graph")
    with np.load(folder / "queries.npz") as data:
        x = np.stack([data["first"][0], data["tail"][2], data["tail"][1], data["tail"][0]])
    row, _ = episode(graph, x, 7, 2)
    assert row["program"] == (15, 86, 85, 15)
    assert exact(row, row["program"], 7, 2)
    assert row["events"] == [9, 18, 16, 18]
    with pytest.raises(ValueError):
        episode(graph, np.vstack([x, x[0]]), 7, 2)
    with pytest.raises(ValueError):
        episode(graph, x, 7, 2, lesson=2)
