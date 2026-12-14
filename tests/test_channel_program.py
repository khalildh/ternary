import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.channel_programs import evaluate, execute, revalidate
from tfs import channel_program as cp
from tfs.tensor_recurrence import Graph


@pytest.mark.skipif(not shutil.which("magick", path="/usr/bin:/bin"), reason="requires ImageMagick 7")
def test_live_shuffled_rgb_pipelines():
    rows = evaluate()
    assert len(rows) == 12
    assert all(r["correct"] == 4 and r["retries"] == 1 and r["rejected"] == 1 for r in rows)
    assert {len(r["program"]) for r in rows} == {3, 4, 5}


def test_reload_and_simulate_without_callbacks(tmp_path):
    cp.decoder(8).save(tmp_path / "decoder")
    decoder = Graph.load(tmp_path / "decoder")
    readers = [lambda x: x[1:]+x[:1], lambda x: bytes(255-b for b in x)]
    rules = [cp.identify(decoder, read) for read in readers]
    target = lambda x: execute(readers, [0, 1, 0, 0], x)
    goal = cp.identify(decoder, target)
    cp.compile_program(rules, goal).save(tmp_path / "program")
    ids = cp.solve(Graph.load(tmp_path / "program"))
    assert len(ids) == 4
    data = bytes([0, 255, 99, 204, 4, 44, 86, 17])
    assert execute(readers, ids, data) == target(data)
    assert cp.solve(cp.compile_program(rules, cp.identify(decoder, lambda x: x))) == []


def test_degenerate_and_unsupported_tools():
    decoder = cp.decoder(8)
    duplicate = cp.identify(decoder, lambda x: x[:1]*8)
    corrupt = cp.identify(decoder, lambda x: x if x[0] == 0 else bytes(8))
    assert not duplicate["valid"] and not corrupt["valid"]
    goal = cp.identify(decoder, lambda x: x[::-1])
    with pytest.raises(ValueError, match="no matching"):
        cp.solve(cp.compile_program([duplicate, corrupt], goal))
    with pytest.raises(ValueError, match="unsupported goal"):
        cp.compile_program([goal], duplicate)
    with pytest.raises(ValueError, match="reply size"):
        cp.identify(decoder, lambda x: x[:-1])
    with pytest.raises(ValueError, match="calibration widths"):
        cp.compile_program([cp.identify(cp.decoder(7), lambda x: x)], goal)


def test_verification_refuses_stale_program_and_false_identity():
    decoder = cp.decoder(8)
    goal = cp.identify(decoder, lambda x: x[::-1])
    with pytest.raises(ValueError, match="verification failed"):
        revalidate(decoder, [goal], goal, [lambda x: x], attempts=1)
    identity = cp.identify(decoder, lambda x: x)
    verifier = cp.decoder(8, goal=identity)
    assert not cp.identify(verifier, lambda x: bytes(8))["verified"]


def test_signed_maps_at_width_limit():
    rng = np.random.default_rng(566)
    index = rng.permutation(128)
    invert = rng.integers(0, 2, 128)
    rule = cp.identify(cp.decoder(128), lambda x: np.where(
        invert, 255-np.frombuffer(x, np.uint8)[index], np.frombuffer(x, np.uint8)[index]).tobytes())
    np.testing.assert_array_equal(rule["source"], index)
    np.testing.assert_array_equal(rule["invert"], invert)
    with pytest.raises(ValueError):
        cp.decoder(129)
