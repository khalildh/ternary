import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.byte_calibration import calibrate, measure
from tfs import byte_program as bp
from tfs.channel_program import identify
from tfs.tensor_recurrence import Graph


@pytest.mark.parametrize("width", [1, 7, 48, 256])
def test_packed_reconstructs_shared_function(width, tmp_path):
    rng = np.random.default_rng(width)
    source = rng.permutation(width)
    flips = rng.integers(2, size=width, dtype=np.uint8)*255
    flips[0] = 255
    lut = rng.integers(256, size=256, dtype=np.uint8)
    lut[[0, 255]] = [23, 31]

    def reader(data):
        return (lut[np.frombuffer(data, np.uint8)[source]] ^ flips).tobytes()

    bp.decoder(width, packed=True).save(tmp_path / "decoder")
    rule = identify(Graph.load(tmp_path / "decoder"), reader)
    assert rule["valid"] and not rule["need_full"]
    np.testing.assert_array_equal(rule["source"], source)
    np.testing.assert_array_equal(rule["lut"], lut ^ flips[:, None])


def test_position_specific_lookup_requests_remaining_probes():
    calls = []

    def reader(data):
        calls.append(data)
        return data[:1].upper()+data[1:]

    rules, counts, fallback = calibrate([reader], 48, True)
    assert fallback == [0]
    assert counts == [276]
    assert len(calls) == len(set(calls)) == counts[0]
    assert rules[0]["valid"]
    assert rules[0]["lut"][0, 97] == 65
    assert rules[0]["lut"][1, 97] == 97


def test_unsupported_tool_stays_invalid_after_fallback():
    rules, _, fallback = calibrate([lambda x: x[:1]*len(x)], 48, True)
    assert fallback == [0]
    assert not rules[0]["valid"]


@pytest.mark.skipif(not all(shutil.which(x, path="/usr/bin:/bin") for x in ("magick", "tr")),
                    reason="requires ImageMagick 7 and coreutils")
def test_packed_live_mixed_program():
    row, _ = measure(True)
    assert row["calibration_calls"] == [22]*4 and row["fallback"] == []
    assert row["repair_probes"] == 4
    assert row["correct"] == row["total"] == 4


def test_replay_repairs_a_missed_position_specific_exception():
    from scripts.research.field_cpu.byte_programs import run

    # None of the packed rows put a lowercase "a" at position zero.
    # Every other position uppercases all bytes normally.
    def exceptional(data):
        return data[:1].replace(b"a", b"b").upper()+data[1:].upper()

    rules, _, fallback = calibrate([exceptional, bytes.upper], 48, True)
    assert fallback == []
    graph = bp.compile_refinement(rules, [(b"a"*48, b"A"*48)], capacity=4,
                                  repairs=1, recall=True)
    stats = {"probes": 0}
    assert run(graph, [exceptional, bytes.upper], stats=stats) == ([[0], [1]], [])
    assert stats["probes"] == 264
