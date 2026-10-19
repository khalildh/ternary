"""The triadic memory as a generator (examples/tri_gen_digits.tern, triadic/gen_digits.py, README section 60)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import target
from triadic.gen_digits import triples

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "tri_gen_digits.tern"


@pytest.mark.parametrize("lam", ["0", "1"])
def test_one_digit_per_label_is_replayed(tmp_path, lam):
    """With one training digit per label, every context (label, position, neighbourhood) has one value, so greedy
    generation in chunk mode replays each digit exactly: the memory stores the conditional counts and the chain reads
    them back; so does the product of experts with the (label, position) memory (lam 1), which agrees with it."""
    rng = np.random.default_rng(0)
    q = rng.integers(0, 3, (10, 64))
    y = np.arange(10)
    np.save(tmp_path / "table.npy", triples(q, y))
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(tmp_path), "full", "2", "1", "1", "1", "0", lam], capture_output=True,
                       text=True, cwd=ROOT, timeout=900 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    g, gl = np.load(tmp_path / "gen.npy"), np.load(tmp_path / "gen_labels.npy")
    assert list(gl) == [lab for lab in range(10) for _ in range(2)]
    assert (g == q[gl]).all()


def test_guidance_at_zero_is_the_plain_sampler(tmp_path):
    """Label guidance (README section 61) adds w (log P_c - log P_u): at w = 0 the samples are the lam sampler's,
    draw for draw (the unlabelled memories are written and read but weigh nothing). (Not tested: replay at w > 0. It
    fails by design: with add-alpha smoothing a value neither context saw gets the bracket log((N_u + 3 alpha) /
    (N_c + 3 alpha)) > 0 when the labelled context is the rarer one, section 61.)"""
    rng = np.random.default_rng(1)
    q = rng.integers(0, 3, (10, 64))
    np.save(tmp_path / "table.npy", triples(q, np.arange(10)))

    def gen(*args):
        r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(tmp_path), "full", "3", *args],
                           capture_output=True, text=True, cwd=ROOT, timeout=900 * target.TIME_SCALE)
        assert r.returncode == 0, r.stderr
        return np.load(tmp_path / "gen.npy"), np.load(tmp_path / "gen_labels.npy")

    plain, _ = gen("0", "2", "1", "0", "1")
    guided, _ = gen("0", "2", "1", "0", "1", "0")
    assert (plain == guided).all()


def test_pmi_target_is_the_counts_pmi():
    """gen_learn's PMI target on a toy set equals log p(lp, nb) - log p(lp) - log p(nb) computed directly from the
    add-k smoothed counts."""
    from triadic.gen_learn import NB, contexts, lp_index, nb_index, pmi_target

    rng = np.random.default_rng(0)
    q, y = rng.integers(0, 3, (5, 64)), rng.integers(0, 10, 5)
    Fr, _ = contexts(q, y, NB[3])
    ks = 0.5
    T, cnt = pmi_target(Fr, 3, ks)
    assert cnt.sum() == 5 * 64 and cnt.shape == (640, 64)
    li, ni = lp_index(Fr), nb_index(Fr, 3)
    tot = len(li) + ks * 640 * 64
    for a, b in [(li[0], ni[0]), (li[17], ni[17]), (3, 5)]:
        joint = ((li == a) & (ni == b)).sum() + ks
        pa = ((li == a).sum() + ks * 64) / tot
        pb = ((ni == b).sum() + ks * 640) / tot
        assert np.isclose(T[a, b], np.log(joint / tot) - np.log(pa) - np.log(pb))
