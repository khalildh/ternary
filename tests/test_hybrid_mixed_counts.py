"""Light interpreter-only rejection checks; mixed profile remains unconnected."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
VALID = [4, 4, 2, 0, 8589935, 2, 123, 1, 1, 2]


@pytest.mark.parametrize('header,class_id,before,after,why', [
    ([3, 4, 2, 0, 8589935, 2, 123], 0, 4, 4, 'version4'),
    ([4, 5, 2, 0, 8589935, 2, 123, 1, 1, 2], 0, 4, 4, 'global/class'),
    (VALID, 3, 4, 4, 'class/position'),
    (VALID, 0, 4, 5, 'ordinary/actor'),
    (VALID, 1, 4, 5, 'ordinary/actor'),
    (VALID, 2, 4, 4, 'ordinary/actor'),
    (VALID, 0, 3, 3, 'pre-visit'),
    ([4, 4, 2, 0, 8589935, 2, 123, -1, 3, 2], 0, 4, 4, 'counter range'),
])
def test_mixed_header_refuses_invalid_continuation(tmp_path, header, class_id, before, after, why):
    path = tmp_path / 'header.npy'; np.save(path, np.array(header, np.int64))
    raw = path.read_bytes()
    p = subprocess.run([sys.executable, '-m', 'tern', str(ROOT / 'tests/latent_mixed_counts_probe.tern'),
                        str(path), str(class_id), str(before), str(after)], cwd=ROOT, text=True,
                       capture_output=True, timeout=10,
                       env={**os.environ, 'TERN_PATH': str(ROOT / 'examples')})
    assert p.returncode != 0 and why in p.stdout + p.stderr, p.stdout + p.stderr
    assert path.read_bytes() == raw
