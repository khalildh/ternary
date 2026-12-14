import numpy as np
import pytest

from tfs.clarification import Graph, calibrate, ranking
from tfs.table_dialogue import Dialogue
from tfs.table_query import train


def scores(left, right):
    return dict(lexical=np.array(left, np.int64), neural=np.array(right, np.int64))


def test_ranks_and_ties():
    sample = scores([0, 7, 7], [4, 2, 1])
    assert ranking(3)(sample)[1]["cost"].tolist() == [2, 1, 2]
    with pytest.raises(ValueError):
        calibrate([], 0.9)
    with pytest.raises(ValueError):
        calibrate([(sample, 3)])


def test_calibrated_choices_after_reload(tmp_path):
    positive = scores([1, 0, 2], [0, 1, 2])
    graph = calibrate([(positive, 2)]*9)
    assert graph.meta["cutoff"] == 0
    graph.save(tmp_path)
    graph = Graph.load(tmp_path)
    assert graph(positive)[1]["decision"].item() == 2
    assert graph(scores([1, 0, 2], [0, 3, 2]))[1]["decision"].item() == -1
    assert graph(scores([2, 1, 0], [2, 1, 0]))[1]["decision"].item() == 0
    assert graph(scores([0, 1, 1], [0, 1, 1]))[1]["decision"].item() == -1
    conservative = calibrate([(positive, 2)], 0.99)
    assert conservative(positive)[1]["included"].tolist() == [1, 1, 1]


def test_clarification_clears_stale_filter_and_requires_complete_reply():
    d = Dialogue(train(), [["name", "score"], ["A", "2"], ["B", "6"]])
    assert d.ask_or_clarify('mean score for "A"')["result"] == "2"
    refusal = d.ask_or_clarify("delete the largest score")
    assert "abstained" in refusal and "result" not in refusal and d.last is None
    assert "abstained" in d.ask_or_clarify("maximum?")
    with pytest.raises(ValueError):
        d.specify("score", "delete")
    assert d.specify("score", "mean")["result"] == "4"
    assert d.ask_or_clarify('and for "B"?')["result"] == "6"
