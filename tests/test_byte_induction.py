import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.induce_filters import evaluate
from tfs.byte_induction import apply, discovery, infer
from tfs.tensor_recurrence import Graph


def test_context_expansion_deletion_binary_reload(tmp_path):
    def transform(data):
        out = bytearray()
        for i, symbol in enumerate(data):
            if symbol == 0:
                out.extend(b"\x00\xff")
            elif symbol == 255 and (not i or data[i-1] != 255):
                out.append(255)
        return bytes(out)

    graph = infer(b"\x00\xffX", transform)
    graph.save(tmp_path / "filter")
    loaded = Graph.load(tmp_path / "filter")
    for data in (b"", b"X", b"\xff\xff\xffX\xff\x00", b"\x00\xff"*200):
        assert apply(loaded, data) == transform(data)
    with pytest.raises(ValueError, match="unseen"):
        apply(loaded, b"XY")


def test_discovery_serialization(tmp_path):
    discovery(1, 3).save(tmp_path / "derive")
    graph = Graph.load(tmp_path / "derive")
    state = graph.fresh()
    state["replies"][:] = [[0, 0, 0], [4, 0, 0], [4, 2, 6]]
    obs = graph(state)[1]
    assert not obs["invalid"].item()
    np.testing.assert_array_equal(obs["emissions"], [[4, 0, 0], [2, 6, 0]])


def test_refuse_unsupported_and_insufficient_context():
    with pytest.raises(ValueError, match="prior prefix"):
        infer(b"ab", lambda x: x[::-1])
    with pytest.raises(ValueError, match="too wide"):
        infer(b"a", lambda x: x*5)
    with pytest.raises(ValueError, match="empty initial"):
        infer(b"a", lambda x: b"start"+x)
    with pytest.raises(ValueError, match="longer input"):
        infer(b"ab", lambda x: x.replace(b"aaa", b"a"), [b"aaaa"])


@pytest.mark.parametrize("alphabet", [b"", b"aa", "a"])
def test_validate_before_probe(alphabet):
    with pytest.raises(ValueError):
        infer(alphabet, lambda x: pytest.fail("unexpected probe"))


def test_real_filter_planning():
    if not all(shutil.which(cmd) for cmd in ("tr", "sed")):
        pytest.skip("requires GNU filters")
    report = evaluate(trials=4)
    assert report["individual"] == [4]*5
    assert report["pipeline_exact"] == 4
    assert len(report["search"]["ids"]) == 4
