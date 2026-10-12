"""triadic/train_memory.py checkpoints: a run stopped part way and continued with --resume (weights, AdamW
state, the data sampler) ends with the same val loss and the same curve as the run without a stop."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")
ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "data" / "train.bin").exists() or not (ROOT / "data" / "valid.bin").exists():
    pytest.skip("needs data/train.bin and data/valid.bin (phase0/data.py)", allow_module_level=True)

ARGS = ["--mixer", "attn", "--ffn", "tri", "--kv-bits", "2", "--tokens", "2e4", "--dim", "32", "--heads", "2",
        "--layers", "2", "--ffn-dk", "6", "--lr", "1e-3", "--eval-tokens", "4096"]


def train(save, *extra):
    r = subprocess.run([sys.executable, "-m", "triadic.train_memory", *ARGS, "--save", str(save), *extra],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_resume_continues_the_run(tmp_path):
    train(tmp_path / "a")
    out = train(tmp_path / "b", "--stop-after", "4")
    assert "stopped at step 4" in out
    out = train(tmp_path / "b", "--resume")
    assert "resumed" in out
    a, b = (json.loads((tmp_path / d / "curve.json").read_text()) for d in "ab")
    assert a["val_loss"] == b["val_loss"]
    assert [v[:3] for v in a["val"]] == [v[:3] for v in b["val"]] and a["train"] == b["train"]
    steps = sorted(p.name for p in (tmp_path / "b").glob("step_*"))
    assert len(steps) == 10 and (tmp_path / "b" / "model.safetensors").exists()
