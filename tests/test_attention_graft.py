"""Structural checks for the exact read router; full GPU evidence is a separate run."""
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph


@pytest.fixture(scope="module")
def route(tmp_path_factory):
    directory = tmp_path_factory.mktemp("attention_route")
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/attention_route_export.tern"),
                             str(directory), "32"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    for file in ("op_l", "op_g"):
        assert np.isin(np.load(directory / (file + ".npy")).reshape(-1, 3)[:, 2], [-1, 1]).all()
    return WireGraph(directory)


def test_compiled_routing_selects_initial_query_then_previous_read_pointer(route):
    for address in range(32):
        for phase in (0, 1, 4):
            initial, pointer = (address, 31 - address) if phase == 0 else (31 - address, address)
            out = route.step([phase, initial, pointer, 2472, 1])
            assert out[:7].tolist() == [phase + 1, initial, pointer, 2472, 1, address, 1]
            expected = [1 if address & (1 << bit) else -1 for bit in range(6)]
            assert out[7:].tolist() == expected


def test_invalid_or_disabled_query_has_no_attention_query(route):
    for address, enabled in ((-1, 1), (32, 1), (0, 0), (31, 0)):
        out = route.step([0, address, 5, 2472, enabled])
        assert out[6] == 0 and not out[7:].any()
        assert out[4] == 0
        # Invalidity is a compiled recurrent latch, so a zero read/default
        # pointer cannot accidentally reactivate the following attention hop.
        again = route.step([out[0], out[1], 0, 0, out[4]])
        assert again[6] == 0 and not again[7:].any()


def test_exact_attention_margin_and_counterfactual_address(route):
    keys = np.asarray([[1 if row & (1 << bit) else -1 for bit in range(6)] for row in range(32)])
    for address in range(32):
        query = route.step([0, address, 0, 0, 1])[7:]
        scores = keys @ query * 64
        assert np.argmax(scores) == address
        assert scores[address] - np.max(np.delete(scores, address)) == 128
        # 128 Q16 score units are beyond the native integer exp underflow.
        assert 128 * 65536 > 1862466
