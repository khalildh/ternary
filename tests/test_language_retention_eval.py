"""Independent checkpoint reference checks framing and the retained query/RoPE profile."""
import os
import subprocess
import sys

import numpy as np
import pytest

from grow import core as G
from tern import target
from tern.compiler import build
from ternary.paths import ROOT
from test_tfs_checkpoint import source


@pytest.mark.parametrize("compiled", [False, True], ids=["interpreter", "native"])
@pytest.mark.parametrize("masked", [False, True], ids=["all-targets", "assistant-mask"])
def test_retention_losses_match_independent_grouped_reference(source, tmp_path, compiled, masked):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    np.save(source / "qlevels.npy", np.array([4], dtype=np.int64))
    np.save(source / "rope.npy", np.array([4, 16], dtype=np.int64))
    np.save(source / "window.npy", np.array([1, 2, 0], dtype=np.int64))
    windows = np.array([[1, 8, 3, 2, 4], [7, 2, 9, 5, 1],
                        [2, 1, 4, 6, 0], [3, 9, 8, 1, 7]], dtype=np.int64)
    np.save(tmp_path / "windows.npy", windows)
    mask = np.ones(windows.shape, dtype=np.int64)
    if masked:
        mask[0] = 0
        mask[1, 2] = 0
        mask[2, 3:] = 0
        np.save(tmp_path / "mask.npy", mask)
    tr = G.load_trainer(str(source), B=2, T=4, opt=False)
    expected = np.concatenate([
        tr.forward(windows[i:i+2, :-1].ravel(),
                   np.where(mask[i:i+2, 1:], windows[i:i+2, 1:], -1).ravel())["loss"].reshape(2, 4)
        for i in (0, 2)])
    program = ROOT / "examples/language_retention_eval.tern"
    command = [sys.executable, "-m", "tern", str(program)]
    if compiled:
        binary = tmp_path / "evaluate"
        build(program.read_text(), binary, program)
        command = [str(binary)]
    output = tmp_path / "losses.npy"
    arguments = [*command, "retention-eval", str(source), str(tmp_path / "windows.npy"), str(output), "2"]
    if masked:
        arguments.append(str(tmp_path / "mask.npy"))
    result = subprocess.run(arguments, capture_output=True, text=True, timeout=45,
                            cwd=ROOT, env={**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu",
                                           "TERN_PATH": str(ROOT / "examples"), "TERN_GC_MAX_MB": "128"})
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(output), expected)
