import shutil

import pytest

from scripts.research.field_cpu.byte_programs import bp, identify, run
from scripts.research.field_cpu.byte_recovery import evaluate
from tfs.tensor_recurrence import Graph


def test_reloaded_graph_learns_unseen_function_and_preserves_constraints(tmp_path):
    decoder = bp.decoder(3)
    old = bytes.maketrans(b"abc", b"cab")
    new = bytes.maketrans(b"abc", b"bca")
    rules = [identify(decoder, lambda x: x.translate(old))]
    pairs = [(b"000", b"000"), (b"abc", b"cab")]
    graph = bp.compile_refinement(rules, pairs, capacity=4, repairs=1)
    graph.save(tmp_path / "graph")
    repairs = []
    calls = []

    def read(data):
        calls.append(data)
        return data.translate(new)

    history, selected = run(Graph.load(tmp_path / "graph"), [read], repairs=repairs)
    assert history == [[], [0], [0, 0]]
    assert selected == [1]
    assert repairs == [0]
    assert calls[2:-4] == list(map(bytes, decoder.meta["probes"]))


def test_budget_exhaustion_and_no_unsolicited_probes():
    readers = [bytes.upper, lambda x: x[::-1]]
    rules = [identify(bp.decoder(3), f) for f in readers]
    graph = bp.compile_refinement(rules, [(b"abc", b"ABC")], capacity=8, repairs=1)
    repairs = []
    assert run(graph, readers, repairs=repairs) == ([[0]], [])
    assert repairs == []
    with pytest.raises(ValueError, match="repair budget"):
        run(graph, readers[::-1], repairs=repairs)
    assert repairs == [0]
    with pytest.raises(ValueError, match="nonnegative"):
        bp.compile_refinement(rules, [(b"abc", b"ABC")], repairs=-1)


def test_disappearing_capability_terminates():
    rules = [identify(bp.decoder(2), bytes.upper)]
    graph = bp.compile_refinement(rules, [(b"ab", b"AB")], capacity=4, repairs=2)
    with pytest.raises(ValueError, match="no matching"):
        run(graph, [lambda x: bytes(len(x))])


@pytest.mark.skipif(not all(shutil.which(x, path="/usr/bin:/bin") for x in ("magick", "tr")),
                    reason="requires ImageMagick 7 and coreutils")
def test_live_swap_during_replay():
    result = evaluate()
    assert result["history"] == [[0, 1, 2, 3], [1, 0, 2, 3]]
    assert result["repairs"] == [1, 0]
    assert result["calls"] == [268, 268, 3, 3]
    assert result["correct"] == result["total"] == 4
