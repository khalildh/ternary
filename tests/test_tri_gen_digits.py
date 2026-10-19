"""The triadic memory as a generator (examples/tri_gen_digits.tern, triadic/gen_digits.py, README section 60)."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from tern import target
from triadic.gen_digits import triples

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "tri_gen_digits.tern"


def test_one_digit_per_label_is_replayed(tmp_path):
    """With one training digit per label, every context (label, position, neighbourhood) has one value, so greedy
    generation in chunk mode replays each digit exactly: the memory stores the conditional counts and the chain reads
    them back."""
    rng = np.random.default_rng(0)
    q = rng.integers(0, 3, (10, 64))
    y = np.arange(10)
    np.save(tmp_path / "table.npy", triples(q, y))
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(tmp_path), "full", "2", "1"], capture_output=True,
                       text=True, cwd=ROOT, timeout=900 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    g, gl = np.load(tmp_path / "gen.npy"), np.load(tmp_path / "gen_labels.npy")
    assert list(gl) == [lab for lab in range(10) for _ in range(2)]
    assert (g == q[gl]).all()
