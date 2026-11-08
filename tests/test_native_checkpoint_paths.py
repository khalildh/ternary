"""Decoder entry points accept both prepared and trainer-saved checkpoints."""
import os
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT


@pytest.mark.parametrize("compiled", [False, True], ids=["interpreter", "native"])
def test_decoder_configuration_location_and_local_priority(tmp_path, monkeypatch, compiled):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    source = ROOT / "tests/hybrid_checkpoint_config.tern"
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    monkeypatch.setenv("TERN_NO_GPU", "1")
    command = [sys.executable, "-m", "tern", str(source)]
    if compiled:
        binary = tmp_path / "config"
        build(source.read_text(), binary, source)
        command = [str(binary)]
    run, step = tmp_path / "run", tmp_path / "run/step_1"
    step.mkdir(parents=True)
    vector = np.array([70, 32, 2, 2, 6, 1, 1, 16], np.int64)
    np.save(run / "cfg.npy", vector)
    for path in (run, step):
        result = subprocess.run([*command, str(path)], capture_output=True, text=True,
                                timeout=30, env=os.environ)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "V=70 D=32 NG=0"
    vector[0] = 71
    np.save(step / "cfg.npy", vector)
    result = subprocess.run([*command, str(step)], capture_output=True, text=True,
                            timeout=30, env=os.environ)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "V=71 D=32 NG=0"
    (step / "cfg.npy").unlink()
    (run / "cfg.npy").unlink()
    result = subprocess.run([*command, str(step)], capture_output=True, text=True,
                            timeout=30, env=os.environ)
    assert result.returncode != 0
    assert "no cfg.npy in checkpoint or parent run" in result.stderr + result.stdout
