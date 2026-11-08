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
