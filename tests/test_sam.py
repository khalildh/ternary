"""The Self-Assembling Motif (examples/sam.tern, docs/sam.md): the tern program against its numpy reference
(sam/ref.py) bit for bit in every mode, compiled against interpreted, and the properties the paper proves or
reports: interstream alignment decays by the decay alone, bp mode's drive is the gradient, and SAM learns; the same
with trit weights trained by the latent-free trit update. The integer-only program (examples/sam_int.tern) against
its spec (sam/intref.py), and the HTM benchmark's SAM autoencoder (htm/sam_ae.py)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sam import intref, ref
from tern import target
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "sam.tern"
PROG_INT = ROOT / "examples" / "sam_int.tern"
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


def run_tern(paths, *args, exe=None, prog=PROG):
    cmd = [exe] if exe else [sys.executable, "-m", "tern", str(prog)]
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


# ---------------------------------------------------------------- integer-only SAM


@pytest.fixture(scope="module")
def int_data(tmp_path_factory):
    """the clusters as int8 pixels 0..16, like the digits'."""
    d = tmp_path_factory.mktemp("sam_int")
    xtr, ytr, xte, yte = blobs(1)
    arrays = (np.round(xtr * 16).astype(np.int64), ytr, np.round(xte * 16).astype(np.int64), yte)
    paths = [str(d / f) for f in ("xtr.npy", "ytr.npy", "xte.npy", "yte.npy")]
    for p, a in zip(paths, arrays):
        np.save(p, a.astype(np.int8) if a.ndim == 2 else a)
    return paths, arrays


def parse_int(lines):
    """[(train correct, test correct, corr)] per epoch."""
    out = []
    for line in lines:
        w = line.split()
        if w[0] == "epoch":
            corr = [int(v) for v in line.split("[")[1].rstrip("]").split(",")] if "corr" in line else None
            out.append((int(w[3]), int(w[5]), corr))
    return out


# mode, epochs, hidden, seed, eta, gamma, step, decay, zshift
INT_ARGS = {"sam": ("sam", 3, "24,16", 2, 3000, 100, 4, 10, 12), "bp": ("bp", 3, "24,16", 2, 3000, 100, 4, 10, 12),
            "fa": ("fa", 3, "24,16", 2, 1500, 100, 4, 10, 10)}


@pytest.mark.parametrize("mode", ["sam", "bp", "fa"])
def test_int_matches_spec(int_data, mode):
    paths, (xtr, ytr, xte, yte) = int_data
    a = INT_ARGS[mode]
    got = parse_int(run_tern(paths, *a, prog=PROG_INT))
    cfg = intref.Config(mode=mode, hidden=[24, 16], seed=a[3], eta=a[4], gamma=a[5], step=a[6], decay=a[7], zshift=a[8])
    rows = []
    intref.train(cfg, xtr, ytr, xte, yte, a[1], log=rows.append)
    assert [f"{mode} " + "epoch {}: train {} test {}".format(e, tr, te) + (f" corr {c}" if c is not None else "")
            for e, (tr, te, c) in enumerate(got)] == rows


@native
def test_int_compiled_matches_interpreter(int_data, tmp_path):
    paths, _ = int_data
    exe = str(tmp_path / "sam_int")
    build(PROG_INT.read_text(), exe, str(PROG_INT))
    for mode in ("sam", "bp"):
        assert run_tern(paths, *INT_ARGS[mode], exe=exe) == run_tern(paths, *INT_ARGS[mode], prog=PROG_INT)


def test_int_sam_learns_and_aligns(int_data):
    """the integer circuit self-assembles: V_{l+1} and Vb_l^T start uncorrelated and become aligned."""
    paths, (_, _, _, yte) = int_data
    rows = parse_int(run_tern(paths, "sam", 15, "32,32", 1, 3000, 100, 6, 10, 12, prog=PROG_INT))
    assert max(abs(c) for c in rows[0][2]) < 100     # random at the start: correlation about 0
    assert min(rows[-1][2]) > 300                     # 1000 = V_{l+1} = Vb_l^T
    assert rows[-1][1] >= 0.25 * len(yte)             # chance: 10% (150 steps only)


# ---------------------------------------------------------------- the HTM benchmark's SAM autoencoder


def test_sam_ae_bp_drive_is_the_gradient():
    """htm/sam_ae.py in bp mode: the drive on every W is minus the gradient of the mean squared error (finite
    differences), so the bp detector is the backprop autoencoder of anomaly/model.py's shape."""
    from htm.sam_ae import Net

    net = Net("bp", seed=3, dims=(6, 5, 3, 5, 6))
    x = np.random.default_rng(0).normal(0, 1, (4, 6))
    loss = lambda: float(np.mean((net.forward(x)[1][-1] - x) ** 2))
    dr = net.drives(x)
    for l in range(net.L):
        g = np.zeros_like(net.W[l])
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                w0 = net.W[l][i, j]
                net.W[l][i, j] = w0 + 1e-6
                up = loss()
                net.W[l][i, j] = w0 - 1e-6
                g[i, j] = (up - loss()) / 2e-6
                net.W[l][i, j] = w0
        assert np.allclose(dr[("W", l)], -g, atol=1e-6)


def test_sam_ae_detects():
    """a short series: every rule's scores are finite and the spikes stand out."""
    from htm.sam_ae import ae_scores
    from htm.series import make_series

    s = make_series(0, n=3000, burn_in=600, change_at=2500, noise=0.02, kinds=("spike",))
    for rule in ("sam", "bp"):
        sc = ae_scores(s.x, 0, rule=rule)
        assert np.isfinite(sc).all()
        spikes = [sc[a : a + 48].max() for a, _, k in s.events]
        assert np.median(spikes) > np.quantile(sc[1000:], 0.9)


# ---------------------------------------------------------------- SAM on a triadic memory (triadic/sam_mqar.py)


def test_triadic_bp_drives_are_the_gradient_and_reverse_reads():
    """bp mode: every drive is minus the gradient (finite differences); the error for a query's code is the memory
    cube read along its other two axes (no weight transport through the cube)."""
    from triadic.sam_mqar import Model

    m = Model("bp", 0, D=8, dk=3, dh=4, hidden=5, keys=10, values=6)
    rng = np.random.default_rng(0)
    hp, hq, y = m.batch(rng, 2, 4, 3)
    d, _, _ = m.drives(hp, hq, y)

    def loss():
        f = m.forward(hp, hq)
        z = f["z"] - f["z"].max(-1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
        return -np.log(np.take_along_axis(p, y[..., None], -1)).mean()

    for k in ("Wx", "Wy", "Wv", "Wqx", "Wqy", "W1", "Wo"):
        W, g = m.P[k], np.zeros_like(m.P[k])
        for idx in np.ndindex(W.shape):
            w0 = W[idx]
            W[idx] = w0 + 1e-6
            a = loss()
            W[idx] = w0 - 1e-6
            g[idx] = (a - loss()) / 2e-6
            W[idx] = w0
        assert np.allclose(d[k], -g, atol=1e-7), k
    f = m.forward(hp, hq)
    N = hp.shape[1]
    C = np.einsum("si,sj,sk->ijk", f["X"][0], f["Y"][0], f["V"][0]) / N
    e = rng.normal(0, 1, (3, 4))
    eS = e @ f["V"][0].T / N
    assert np.allclose((eS * f["GY"][0]) @ f["X"][0], np.einsum("ijk,tj,tk->ti", C, f["QY"][0], e))


def test_triadic_sam_learns_where_fa_does_not():
    from triadic.sam_mqar import run

    kw = dict(lr=3e-3, xscale=1.0, wd=0.0)
    sam, fa = run(("sam", 16, 0, 1500, kw)), run(("fa", 16, 0, 1500, kw))
    assert sam["recall"] > 0.3 and sam["recall"] > fa["recall"] + 0.2      # chance: 1/64


# ---------------------------------------------------------------- learned codes for the triadic memory (triadic/sam_codes.py)


def test_codes_objective_gradient():
    """the training objective's -dL/dX (through the memory's reverse reads) against finite differences."""
    from triadic import sam_codes as M

    task = M.Task(0.5, 0)
    rng = np.random.default_rng(3)
    X = rng.normal(0, 0.3, (200, M.n))
    L = lambda X: M.objective(task, X, np.random.default_rng(9), Q=8)[0]
    _, eX = M.objective(task, X, np.random.default_rng(9), Q=8)
    for _ in range(10):
        i, j = task.stored[rng.integers(150)], rng.integers(M.n)
        X[i, j] += 1e-5
        a = L(X)
        X[i, j] -= 2e-5
        b = L(X)
        X[i, j] += 1e-5
        assert abs(-eX[i, j] - (a - b) / 2e-5) <= 1e-6 + 1e-4 * abs((a - b) / 2e-5)


def test_codes_hand_built_generalize():
    """section 3: hand-built codes with 4 shared bits in the delta-rule memory answer held-out cities and keep own facts."""
    from triadic import sam_codes as M

    task = M.Task(0.5, 0)
    r = M.evaluate(task, task.hand_codes(4, 0), 0, passes=2, nq=60)
    assert r["heldout_country"] > 0.9 and r["stored_own"] > 0.75    # 2 delta passes (4 give 1.00)
    r = M.evaluate(task, M.topp(np.random.default_rng(0).normal(0, 1, (200, M.n))), 0, passes=2, nq=60)
    assert r["heldout_country"] < 0.2                 # random codes: no country structure, no generalization
