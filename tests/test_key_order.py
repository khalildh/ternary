import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.key_eval import evaluate, identify
from tfs.key_order import encode_keys, key_graph, predict, probe_selector
from tfs.tensor_recurrence import Graph


def test_real_sort_rules():
    if not shutil.which("sort"):
        pytest.skip("requires GNU sort")
    rows = evaluate(trials=2)["rules"]
    assert len(rows) == 12
    assert all(r["identified"] and r["calls"] == 1 and r["exact"] == 2 for r in rows)


def test_numeric_ties_and_extremes():
    data = b"0\t2\n000\t1\n-0\t9\n9999999999\t4\n-9999999999\t3\n"
    mask = np.eye(8, dtype=np.int64)
    assert predict(data, 2, mask[4]) == b"-9999999999\t3\n0\t2\n000\t1\n-0\t9\n9999999999\t4\n"
    assert predict(data, 2, mask[6]) == b"9999999999\t4\n0\t2\n000\t1\n-0\t9\n-9999999999\t3\n"
    assert predict(b"1\n10\n01\n1\n", 1, mask[0][:4]) == b"01\n1\n1\n10\n"


def test_no_separating_probe_or_unsupported_behavior():
    for invoke, expected in ((lambda x: x, 2), (lambda x: b"9\n9\n", 0)):
        mask, calls = identify(invoke, [b"1\n2\n"], 1)
        assert calls == 1 and mask.sum() == expected
        with pytest.raises(ValueError, match="unique"):
            predict(b"3\n10\n", 1, mask)
    mask, calls = identify(lambda x: pytest.fail("uninformative probe"), [b"0\n0\n"], 1)
    assert calls == 0 and mask.sum() == 4


def test_serialized_discovery(tmp_path):
    key_graph(1, 4).save(tmp_path / "sort")
    graph = Graph.load(tmp_path / "sort")
    data = b"10\n2\n-1\n0\n"
    state, obs = graph(dict(graph.fresh(), **encode_keys(data, 1, b"-1\n0\n2\n10\n")))
    assert obs["count"].item() == 1 and obs["score"].item() == 12
    assert graph(state)[1]["prediction"].tolist() == [3, 4, 2, 1]
    selector = probe_selector(3)
    assert selector(dict(scores=np.array([1, 2, 2])))[1]["choice"].item() == 1


@pytest.mark.parametrize("data", [b"1", b"1.2\n", b"1\t2\n", b"12345678901\n", b"1\n"*129])
def test_bounds(data):
    with pytest.raises(ValueError):
        encode_keys(data, 1)
