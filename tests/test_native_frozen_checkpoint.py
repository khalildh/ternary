"""The opt-in lean loader preserves grouped decoder behavior and omits buffers."""
import os
import subprocess
import sys

import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

from test_tfs_checkpoint import source


@pytest.mark.parametrize("compiled", [False, True], ids=["interpreter", "native"])
def test_frozen_grouped_trit_checkpoint_matches_trainable(source, tmp_path, monkeypatch, compiled):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    program = ROOT / "tests/hybrid_frozen_checkpoint.tern"
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_NO_GPU", "1")
    command = [sys.executable, "-m", "tern", str(program)]
    if compiled:
        binary = tmp_path / "frozen"
        build(program.read_text(), binary, program)
        command = [str(binary)]
    result = subprocess.run([*command, str(source)], capture_output=True, text=True,
                            timeout=45, env={**os.environ, "TERN_DEVICE": "cpu"}, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "frozen weights/logits exact" in result.stdout


def test_frozen_rows_match_original_rounding_across_chunks(tmp_path):
    import numpy as np

    edges = np.array([-32768, -32767, -32512, -385, -384, -383, -129, -128, -127,
                      -1, 0, 1, 127, 128, 129, 383, 384, 385, 32512, 32767], dtype="<i2")
    matrix = np.resize(edges, (2051,64))
    paths = [tmp_path / name for name in ("v1.npy", "v2.npy", "legacy.npy")]
    np.save(paths[0], matrix)
    with paths[1].open("wb") as stream:
        np.lib.format.write_array(stream, matrix, version=(2,0))
    np.save(paths[2], matrix.astype("<i4"))
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT/"tests/hybrid_frozen_rows.tern"), *map(str,paths)],
        capture_output=True,text=True,timeout=30,cwd=ROOT,
        env={**os.environ,"TERN_PATH":str(ROOT/"examples"),"TERN_DEVICE":"cpu","TERN_NO_GPU":"1"})
    assert result.returncode==0, result.stdout+result.stderr
    assert "frozen row boundaries and fallback exact" in result.stdout
