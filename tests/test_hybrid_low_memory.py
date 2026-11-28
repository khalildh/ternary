"""Gathered-head buffer reuse must preserve complete updates, including stale
copies, untouched rows, the first CPU trit update and subsequent GPU updates."""
import pytest
from test_hybrid_int import exe, needs_metal  # noqa: F401
import test_hybrid_e_rows as rows


@needs_metal
@pytest.mark.parametrize("clip,elazy", [(1, 0), (0, 0), (1, 1)])
def test_integer_rule(monkeypatch, tmp_path, exe, clip, elazy):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_compiled(tmp_path, exe, "gpu", clip, elazy)


@needs_metal
@pytest.mark.parametrize("device", ["gpu", "gpu-cpustep"])
@pytest.mark.parametrize("clip", [1, 0])
def test_trit_rule(monkeypatch, tmp_path, exe, device, clip):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_compiled(tmp_path, exe, device, clip)


def test_simulated_inplace_gradient(monkeypatch, tmp_path):
    # The kernel simulator also checks races and uninitialized reads.
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_interpreter(tmp_path, "gpu", 1)
