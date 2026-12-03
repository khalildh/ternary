"""Scratch capacities must match the files written by the paged trainer."""
import io
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/webgpu_train"))
from serve import paging_files
from tern.intref_hybrid import Cfg, mat_names


def test_scratch_layout(tmp_path):
    cfg = Cfg(72, 32, 2, 2, 6, 1, 1, 19, 127, 32, 32, 24)
    np.save(tmp_path / "cfg.npy", cfg.vec())
    expected = []
    for i, (name, rows, cols) in enumerate(mat_names(cfg)):
        if i == 0: continue
        for suffix, dtype in ((".npy", "<i2"), (".m.npy", "<i2"), (".grad.npy", "<i4")):
            a = np.zeros((rows, cols), dtype=dtype)
            f = io.BytesIO()
            np.save(f, a)
            expected.append([f"/run/pages/{i}{suffix}", len(f.getvalue())])
            if suffix != ".grad.npy": np.save(tmp_path / (name + suffix), a)
    assert paging_files(tmp_path) == expected
    np.save(tmp_path / "0.C.m.npy", np.zeros((1, 1), dtype=np.int16))
    with pytest.raises(ValueError, match="shape/dtype"):
        paging_files(tmp_path)
