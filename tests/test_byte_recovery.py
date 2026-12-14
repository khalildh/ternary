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
@pytest.mark.parametrize("recall, probes", [(False, 528), (True, 4)])
def test_live_swap_during_replay(recall, probes):
    result = evaluate(recall=recall)
    assert result["history"] == [[0, 1, 2, 3], [1, 0, 2, 3]]
    assert result["repairs"] == [1, 0]
    assert result["repair_probes"] == probes
    assert result["calls"] == [4+probes//2, 4+probes//2, 3, 3]
    assert result["correct"] == result["total"] == 4


def test_recall_after_reload(tmp_path):
    readers = [bytes.upper, lambda x: x[::-1]]
    rules = [identify(bp.decoder(8), f) for f in readers]
    pairs = [(b"abcdefgh", b"ABCDEFGH")]
    graph = bp.compile_refinement(rules, pairs, capacity=8, repairs=2, recall=True)
    graph.save(tmp_path / "recall")
    stats = {"probes": 0}
    assert run(Graph.load(tmp_path / "recall"), readers[::-1], stats=stats) == ([[0], [1]], [])
    assert stats["probes"] == 4


def test_recall_checks_failed_call_before_accepting_signature():
    # Neither mixed check at width three contains a, b or c. The checks
    # alone would incorrectly select the old rule for this unseen mapping.
    decoder = bp.decoder(3)
    old = bytes.maketrans(b"abc", b"cab")
    new = bytes.maketrans(b"abc", b"bca")
    rules = [identify(decoder, lambda x: x.translate(old))]
    graph = bp.compile_refinement(rules, [(b"abc", b"cab")], capacity=4, repairs=1, recall=True)
    calls = []

    def read(data):
        calls.append(data)
        return data.translate(new)

    assert run(graph, [read]) == ([[0], [0, 0]], [])
    probes = list(map(bytes, decoder.meta["probes"]))
    assert calls[1:-2] == probes[-2:]+probes[:-2]


def test_ambiguous_cache_completes_full_sweep():
    decoder = bp.decoder(4)
    def reverse(x):
        return x[::-1]

    readers = [bytes.upper, reverse, reverse, bytes.upper]
    rules = [identify(decoder, f) for f in readers]
    graph = bp.compile_refinement(rules, [(b"abcd", b"ABCD")], capacity=4, repairs=1, recall=True)
    # Two cached rules match the failed call and both mixed probes.
    stats = {"probes": 0}
    readers[0] = reverse
    assert run(graph, readers, stats=stats) == ([[0], [3]], [])
    assert stats["probes"] == len(decoder.meta["probes"])


def test_disjoint_swaps_prioritize_unchecked_slots():
    from scripts.research.field_cpu.byte_recovery import trial
    from scripts.research.field_cpu.byte_programs import target
    from scripts.research.field_cpu.channel_programs import reference

    shift = bytes.maketrans(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ", b"NOPQRSTUVWXYZABCDEFGHIJKLM")
    readers = [bytes.upper, lambda x: x.translate(shift),
               lambda x: reference((1, False, ()), x),
               lambda x: reference((0, False, (0,)), x)]
    decoder = bp.decoder(48)
    rules = [identify(decoder, f) for f in readers]
    sample = b"Abc_Xyz0"*6
    pairs = [(sample, target("mixed", sample))]
    graph = bp.compile_refinement(rules, pairs, capacity=128, repairs=4, recall=True)
    result = trial(graph, readers, [bytes(range(48))], (1, 0, 3, 2))
    assert result["repairs"] == [1, 0, 2, 3]
    assert result["repair_probes"] == 8
    assert result["correct"] == 1
