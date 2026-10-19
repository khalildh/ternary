"""The Self-Assembling Motif (examples/sam.tern, docs/sam.md): the tern program against its numpy reference
(sam/ref.py) bit for bit in every mode, compiled against interpreted, and the properties the paper proves or
reports: interstream alignment decays by the decay alone, bp mode's drive is the gradient, and SAM learns; the same
with trit weights trained by the latent-free trit update."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sam import ref
from tern import target
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "sam.tern"
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def blobs(seed=0, n_train=320, n_test=96, dim=20):
    """ten Gaussian clusters in [0, 1]^dim, a small stand-in for the digits (no scikit-learn needed)."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.0, 1.0, (10, dim))
    def make(n):
        y = rng.integers(0, 10, n)
        return np.clip(centers[y] + rng.normal(0.0, 0.25, (n, dim)), 0.0, 1.0), y.astype(np.int64)
    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    return xtr, ytr, xte, yte


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("sam")
    arrays = blobs()
    paths = [str(d / f) for f in ("xtr.npy", "ytr.npy", "xte.npy", "yte.npy")]
    for p, a in zip(paths, arrays):
        np.save(p, a)
    return paths, arrays


def run_tern(paths, *args, exe=None):
    cmd = [exe] if exe else [sys.executable, "-m", "tern", str(PROG)]
    r = subprocess.run(cmd + paths + [str(a) for a in args], capture_output=True, text=True, cwd=ROOT,
                       timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def parse(lines):
    """[(loss, train correct, test correct)] per epoch, the cosines, the mismatches."""
    epochs, cos, mis = [], None, None
    for line in lines:
        w = line.split()
        if w[0] == "epoch":
            epochs.append((float(w[3]), int(w[5]), int(w[7])))
        elif line.startswith("bp cosines"):
            cos = [float(v) for v in line.split("[")[1].rstrip("]").split(",")]
        elif line.startswith("interstream mismatch"):
            mis = [float(v) for v in line.split("[")[1].rstrip("]").split(",")]
    return epochs, cos, mis


def reference(arrays, mode, epochs, hidden, widen, lr, seed, trits=False):
    xtr, ytr, xte, yte = arrays
    cfg = ref.Config(mode=mode, hidden=hidden, widen=widen, lr=lr, seed=seed, trits=trits)
    net, hist = ref.train(cfg, xtr, ytr, xte, yte, epochs, log=lambda s: None)
    nb = len(xtr) // cfg.batch
    rows = [(loss, round(tr * nb * cfg.batch), round(te * len(xte))) for loss, tr, te in hist]
    return net, rows


@pytest.mark.parametrize("mode,widen,trits", [("sam", 1, 0), ("sam", 2, 0), ("bp", 1, 0), ("fa", 1, 0), ("kp", 1, 0),
                                             ("sam", 2, 1), ("bp", 1, 1), ("fa", 1, 1), ("kp", 1, 1)])
def test_matches_reference(data, mode, widen, trits):
    paths, arrays = data
    got, cos, mis = parse(run_tern(paths, mode, 3, "24,16", widen, 0.01, 3, trits))
    net, want = reference(arrays, mode, 3, [24, 16], widen, 0.01, 3, trits == 1)
    assert got == want                       # losses bit for bit: every float op in the same order
    xte, yte = arrays[2], arrays[3]
    assert np.allclose(cos, net.bp_cosines(xte[:96], yte[:96]), rtol=0, atol=1e-12)
    if mode == "sam":
        assert np.allclose(mis, net.mismatch(), rtol=0, atol=1e-12)
    else:
        assert mis is None


@native
def test_compiled_matches_interpreter(data, tmp_path):
    paths, _ = data
    exe = str(tmp_path / "sam")
    build(PROG.read_text(), exe, str(PROG))
    for mode, trits in (("sam", 0), ("kp", 0), ("sam", 1)):
        args = (mode, 2, "24,16", 2, 0.01, 5, trits)
        assert run_tern(paths, *args, exe=exe) == run_tern(paths, *args)


@pytest.mark.parametrize("trits", [0, 1])
def test_bp_mode_drive_is_the_gradient(data, trits):
    paths, _ = data
    _, cos, _ = parse(run_tern(paths, "bp", 1, "24,16", 1, 0.01, 1, trits))
    assert all(abs(c - 1.0) < 1e-12 for c in cos)


def test_interstream_alignment_decays_by_the_decay_alone(data):
    """Lemma 1: with equal rates on V_{l+1} and Vb_l the shared Hebbian drive cancels in E = V_{l+1} - Vb_l^T,
    so E follows the data-free recurrence of momentum SGD on the decay alone: b <- b MU + E WD, E <- E - b LR."""
    xtr, ytr, _, _ = data[1]
    cfg = ref.Config(mode="sam", hidden=[24, 16], widen=2, lr=0.01, seed=2)
    net = ref.SAM(cfg, xtr.shape[1], 10)
    L = net.L
    E = [net.V[l + 1] - net.Vb[l].T for l in range(L - 1)]
    b = [np.zeros_like(e) for e in E]
    wd = cfg.wd_v
    for t in range(40):
        idx = np.arange(t * 32, t * 32 + 32) % len(xtr)
        net.step(xtr[idx], ytr[idx])
        for l in range(L - 1):
            b[l] = b[l] * cfg.mu + E[l] * wd
            E[l] = E[l] - b[l] * cfg.lr
            assert np.allclose(net.V[l + 1] - net.Vb[l].T, E[l], rtol=0, atol=1e-12)


def test_sam_learns(data):
    paths, arrays = data
    epochs, cos, mis = parse(run_tern(paths, "sam", 12, "32,32", 1, 0.01, 1))
    n_test = len(arrays[3])
    assert epochs[-1][0] < epochs[0][0] / 3
    assert epochs[-1][2] >= 0.8 * n_test
    assert min(cos[:-1]) > 0.2               # the drives on the hidden weights point along the gradient


def test_sam_learns_with_trits(data):
    paths, arrays = data
    epochs, _, _ = parse(run_tern(paths, "sam", 12, "32,32", 1, 0.01, 1, 1, 6000))
    assert epochs[-1][0] < epochs[0][0] * 0.6
    assert epochs[-1][2] >= 0.5 * len(arrays[3])     # chance: 10%
