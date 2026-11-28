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


@needs_metal
@pytest.mark.parametrize("clip,elazy", [(1, 0), (0, 0), (1, 1)])
def test_portable_integer_rule(monkeypatch, tmp_path, exe, clip, elazy):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_compiled(tmp_path, exe, "cpu", clip, elazy)


@needs_metal
@pytest.mark.parametrize("clip", [1, 0])
def test_portable_trit_rule(monkeypatch, tmp_path, exe, clip):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_compiled(tmp_path, exe, "cpu", clip)


def test_portable_interpreter(monkeypatch, tmp_path):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    rows.test_trit_interpreter(tmp_path, "cpu", 1)


@needs_metal
def test_scaled_int32_update(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    source = (ROOT / "tests/trit_update_scaled32.tern").read_text()
    expected = ("scaled int32 update exact\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
def test_chunked_momentum_boundaries(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    source = (ROOT / "tests/int_params_low_memory.tern").read_text()
    monkeypatch.delenv("TERN_H2_LOW_MEMORY", raising=False)
    expected = interpret(source)
    assert expected[1] == 0
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
def test_loaded_momentum(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_GC_STRESS", "1")
    source = (ROOT / "tests/hybrid_loaded_momentum.tern").read_text()
    expected = ("loaded momentum matches resumed state\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
def test_indexed_int32_update(monkeypatch, tmp_path):
    from test_ptrit import compiled, interpret, ROOT
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_GC_STRESS", "1")
    source = (ROOT / "tests/trit_update_indexed32.tern").read_text()
    expected = ("indexed int32 update exact\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected


@needs_metal
@pytest.mark.parametrize("clip", [0, 1])
def test_compact_gradient_updates(monkeypatch, tmp_path, exe, clip):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    rows.test_trit_compiled(tmp_path, exe, "cpu", clip)


def test_compact_gradient_interpreter(monkeypatch, tmp_path):
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    rows.test_trit_interpreter(tmp_path, "cpu", 1)


@needs_metal
def test_compact_gradient_all_masked(monkeypatch, tmp_path, exe):
    import numpy as np
    monkeypatch.setenv("TERN_H2_LOW_MEMORY", "1")
    monkeypatch.setenv("TERN_H2_COMPACT_GRAD", "1")
    make = rows.make_dir
    def masked(*args, **kwargs):
        d = make(*args, **kwargs)
        target = np.load(d / "tgt.npy")
        np.save(d / "tgt.npy", np.full_like(target, -1))
        return d
    monkeypatch.setattr(rows, "make_dir", masked)
    rows.test_trit_compiled(tmp_path, exe, "cpu", 1)
