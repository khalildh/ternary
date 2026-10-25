"""Gradient-free ternary training (docs/neuroevolution.md).

- evo/ternary_evo.py: the backward pass the gradient baselines use matches finite differences, the sparse
  incremental evaluation used by trit-ES and the GA equals the dense product, and a perturbed trit
  network stays ternary.
- examples/evo_trit_es.tern (integer-only trit-ES) gives the same trace and the same trits as its numpy
  reference evo/int_es.py on synthetic data, interpreted and compiled; examples/evo_rl_hybrid.tern (integer RL,
  ES and the ES + policy-gradient hybrid) the same trace and trits as evo/int_rl.py.
- examples/evo_shard.tern (sharded ES vs backprop, tern only): the fast member evaluation equals the naive one,
  its backprop with one expert is evo_boost_deep.tern's at L = 1, and compiled output equals interpreted.
"""

import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "evo_trit_es.tern"
from evo import int_es, ternary_evo as te  # noqa: E402

needs_arm64 = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)
# gens hidden pop batch a tau decay seed: small, with steps frequent enough that trits move
SETTINGS = dict(gens=12, hidden=16, pop=8, batch=24, a=1 << 28, tau=6, decay=2, seed=3)


def test_backward_matches_finite_differences():
    assert te.gradcheck() == 0


def test_sparse_update_equals_dense():
    rng = np.random.default_rng(1)
    x = rng.random((5, 784)).astype(np.float32)
    T = te.init_trits(rng, (784, 32))
    idx, _, ch = te.sparse_steps(rng, T, 3000)
    p = np.zeros((5, 32), np.float32)
    te.add_sparse(p, x, idx, ch, 32)
    D = np.zeros(784 * 32)
    D[idx] += ch
    assert np.abs(p - x @ D.reshape(784, 32)).max() < 1e-4
    assert set(np.unique(T.reshape(-1)[idx] + ch)) <= {-1, 0, 1}   # children stay ternary


def test_shard_experts_are_small_monoliths_and_losses_are_separate():
    """es-shard: expert e is the monolith head on its H / N units; with --loss indep an expert's ranks (and so
    its votes) do not depend on the other experts' perturbations, with --loss sum they do."""
    import argparse
    rng = np.random.default_rng(2)
    x = rng.random((6, 784)).astype(np.float32)
    y = rng.integers(0, 10, 6)
    W1, W2 = te.init_trits(rng, (784, 32)).astype(np.float32), te.init_trits(rng, (32, 10)).astype(np.float32)
    args = lambda loss: argparse.Namespace(seed=0, hidden=32, experts=4, units=1, pop=8, q=0.3, loss=loss)
    run = te.ESShard(args("indep"), ((x, y), (x, y), (x, y)))
    z = run.expert_logits(x @ W1, W2)
    for e in range(4):
        assert np.abs(z[:, e] - te.head(x @ W1[:, 8 * e:8 * e + 8], W2[8 * e:8 * e + 8])).max() < 1e-4
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    assert np.abs(np.exp(run.predict(x, W1, W2)) - np.exp(lp).mean(1)).max() < 1e-5
    zp = np.repeat(z[None], 3, 0)
    zp[1, :, 1] += rng.normal(0, 1, (6, 10))             # member 1 differs from member 0 only in expert 1
    f = run.fitnesses(zp, y)
    assert f[1, 0] == f[0, 0] and f[1, 1] != f[0, 1]     # indep: expert 0's fitness ignores expert 1
    run.args.loss = "sum"
    f = run.fitnesses(zp, y)
    assert f[1, 0] != f[0, 0] and np.all(f[:, 0] == f[:, 3])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng = np.random.default_rng(7)
    out = tmp_path_factory.mktemp("evo")
    proto = rng.integers(0, 128, (10, 784))
    for name, n in (("tr", 120), ("te", 40)):
        y = rng.integers(0, 10, n)
        x = np.clip(proto[y] + rng.integers(-30, 30, (n, 784)), 0, 127)
        np.save(out / f"x{name}.npy", x.astype(np.int8))
        np.save(out / f"y{name}.npy", y.astype(np.int64))
    return out


@pytest.fixture(scope="module", params=[(0, 1, 0), (4, 1, 0), (2, 4, 0), (2, 4, 1), (2, 4, 2)],
                ids=["dense", "block", "shard-indep", "shard-sum", "shard-ens"])
def units(request):
    """(units, experts, loss). 0: every trit probed each generation; 4: block mode, 4 hidden units per generation
    (16 / 4 = 4 blocks); shard: 4 experts of 4 units, 2 units of each probed per generation, ranked by each
    expert's own fitness (0), the sum of the experts' (1) or the summed logits' (2)."""
    return request.param


def argv(out, prefix, units):
    s = SETTINGS
    return [str(s[k]) for k in ("gens", "hidden", "pop", "batch", "a", "tau", "decay", "seed")] + \
        [str(prefix), str(out)] + [str(v) for v in units]


@pytest.fixture(scope="module")
def reference(data, units):
    s = SETTINGS
    x, y = np.load(data / "xtr.npy"), np.load(data / "ytr.npy")
    es = int_es.IntES(x, y, H=s["hidden"], P=s["pop"], B=s["batch"], A=s["a"], TAU=s["tau"], D=s["decay"],
                      seed=s["seed"], U=units[0], E=units[1], LOSS=units[2])
    lines, total = [], 0
    for g in range(s["gens"]):
        best, flips = es.step()
        total += flips
        lines.append(f"gen {g} best {best} flips {flips}")
    xt, yt = np.load(data / "xte.npy"), np.load(data / "yte.npy")
    lines.append(f"test {es.correct(xt, yt)} / {len(yt)}")
    assert total > 0, "the settings should move some trits"
    return "\n".join(lines) + "\n", es


def check(text, files, reference):
    want, es = reference
    assert text == want
    assert np.array_equal(np.load(files + "_w1.npy"), es.W1.astype(np.int8))
    assert np.array_equal(np.load(files + "_w2.npy"), es.W2.astype(np.int8))


def test_interpreted_matches_numpy(data, units, reference, tmp_path):
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), *argv(data, tmp_path / "i", units)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    check(r.stdout, str(tmp_path / "i"), reference)


@needs_arm64
def test_compiled_matches_numpy(data, units, reference, tmp_path):
    exe = tmp_path / "evo_trit_es"
    build(PROG.read_text(), exe, PROG)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *argv(data, tmp_path / "c", units)],
                       capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    check(r.stdout, str(tmp_path / "c"), reference)


def test_fast_reference_is_exact(data):
    """IntES.step(fast=True) (base product once, sparse child updates) gives the same trits as the
    dense spec."""
    s = SETTINGS
    x, y = np.load(data / "xtr.npy"), np.load(data / "ytr.npy")
    kw = dict(H=s["hidden"], P=s["pop"], B=s["batch"], A=s["a"], TAU=s["tau"], D=s["decay"], seed=s["seed"])
    a, b = int_es.IntES(x, y, **kw), int_es.IntES(x, y, **kw)
    for _ in range(s["gens"]):
        assert a.step() == b.step(fast=True)
    assert np.array_equal(a.W1, b.W1) and np.array_equal(a.W2, b.W2)
    assert np.array_equal(a.a1, b.a1) and np.array_equal(a.a2, b.a2)


def test_fitness_kinds_agree_with_the_integer_es():
    """fitness(z, y, "wins") per member equals IntES.fitness on the same logits; "acc" is batch accuracy;
    "ce" is minus the mean cross-entropy."""
    rng = np.random.default_rng(4)
    z = rng.integers(-3, 4, (5, 32, 10)).astype(np.float64)    # small integers: plenty of ties
    y = rng.integers(0, 10, 32)
    es = int_es.IntES(np.zeros((1, 784), np.int8), np.zeros(1, np.int64), H=4)
    assert list(te.fitness(z, y, "wins")) == [es.fitness(z[p].astype(np.int64), y) for p in range(5)]
    assert np.allclose(te.fitness(z, y, "acc"), (z.argmax(-1) == y).mean(-1))
    m = z.max(-1, keepdims=True)
    ce = (np.log(np.exp(z - m).sum(-1)) + m[..., 0] - np.take_along_axis(z, y[None, :, None].repeat(5, 0), -1)[..., 0])
    assert np.allclose(te.fitness(z, y, "ce"), -ce.mean(-1))


def test_deep_backward_and_block_es_members():
    """evo/deep.py: the L-layer backward pass matches finite differences, and every block-ES member's logits
    (shared prefix, the block's columns recomputed, the rest of the net per member) equal a full forward pass
    of that member's trits, which stay ternary; relu and trit activations, 1-3 hidden layers."""
    import argparse
    from evo import deep
    assert deep.gradcheck() == 0
    for L in (1, 2, 3):
        for kind in ("relu", "trit"):
            a = argparse.Namespace(method="es-block", layers=L, hidden=24, act=kind, pop=6, q=0.3, units=5,
                                   gamma_es=0.3, tau_es=0.25)
            rng = np.random.default_rng(1)
            m = deep.Model(a, rng)
            x, y = rng.random((9, 784)).astype(np.float32), rng.integers(0, 10, 9)
            for _ in range(2 * L):
                T0 = [t.copy() for t in m.T]
                m.es_step(x, y, 0.5)
                layer, cols, _, d_in, d_out, z = m.last
                for j in (0, 3, 5):
                    Tj = [t.astype(np.float32) for t in T0]
                    Tj[layer][:, cols] += d_in[j]
                    if d_out is not None:
                        Tj[layer + 1][cols, :] += d_out[j]
                    assert set(np.unique(Tj[layer])) <= {-1, 0, 1}
                    assert np.abs(deep.forward(x, Tj, kind) - z[j]).max() < 1e-4


def test_rl_policy_gradient_and_envs():
    """evo/rl.py: the REINFORCE gradient matches finite differences of its surrogate loss, MountainCar is
    unsolved by a random policy and solved by pumping energy, and CartPole / Acrobot run and terminate."""
    from evo import rl
    rng = np.random.default_rng(0)
    env = rl.CartPole()
    W1, W2 = rng.normal(0, 1, (4, 8)), rng.normal(0, 1, (8, 2))
    _, _, trace = rl.rollout(env, rng, W1[None], W2[None], 5, greedy=False)
    g1, g2 = rl.pg_gradient(trace, W1, W2)
    rew = np.stack([t[3] for t in trace])
    rtg = np.cumsum(rew[::-1], 0)[::-1]
    mask = np.stack([t[2] for t in trace]).astype(float)
    m = mask.sum()
    mu = (rtg * mask).sum() / m
    sd = np.sqrt((((rtg - mu) * mask) ** 2).sum() / m) + 1e-8
    adv = ((rtg - mu) / sd * mask).reshape(-1)
    obs, act = np.concatenate([t[0] for t in trace]), np.concatenate([t[1] for t in trace])

    def loss(W1, W2):
        z = rl.policy_logits(obs, W1, W2)
        lp = z - z.max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        return -(adv * lp[np.arange(len(act)), act]).sum() / m

    for W, g in ((W1, g1), (W2, g2)):
        for _ in range(8):
            i = tuple(rng.integers(0, s) for s in W.shape)
            old = W[i]
            W[i] = old + 1e-6; lp = loss(W1, W2)
            W[i] = old - 1e-6; lm = loss(W1, W2)
            W[i] = old
            num = (lp - lm) / 2e-6
            assert abs(num - g[i]) <= 1e-5 * max(1e-9, abs(num) + abs(g[i])) + 1e-9
    mc = rl.MountainCar()
    r, _, _ = rl.rollout(mc, rng, np.zeros((1, 2, 8)), np.zeros((1, 8, 3)), 50, greedy=False)
    assert (r == -200).all()
    mc.reset(rng, 50)
    ret, alive = np.zeros(50), np.ones(50, bool)
    for _ in range(200):
        _, rr, d = mc.step(np.where(mc.s[:, 1] >= 0, 2, 0))
        ret += rr * alive
        alive &= ~d
    assert ret.mean() > -150
    for E in (rl.CartPole(), rl.Acrobot()):
        r, n, _ = rl.rollout(E, rng, rng.normal(0, 1, (2, E.obs_dim, 8)), rng.normal(0, 1, (2, 8, E.n_actions)), 3)
        assert r.shape == (2, 3) and n > 0


# ---------------------------------------------------------------- readout credit (examples/evo_boost.tern)

BOOST = ROOT / "examples" / "evo_boost.tern"
# steps hidden batch eta gamma mshift seed: small, with a gain high enough that trits move
BOOST_SETTINGS = dict(steps=10, hidden=16, batch=24, eta=40000, gamma=100, mshift=3, seed=3)


def boost_argv(data, prefix):
    s = BOOST_SETTINGS
    return [str(s[k]) for k in ("steps", "hidden", "batch", "eta", "gamma", "mshift", "seed")] + \
        [str(prefix), str(data)]


@pytest.fixture(scope="module")
def boost_reference(data):
    from evo import boost
    s = BOOST_SETTINGS
    x, y = np.load(data / "xtr.npy"), np.load(data / "ytr.npy")
    bo = boost.Boost(x, y, H=s["hidden"], B=s["batch"], ETA=s["eta"], GAMMA=s["gamma"], MSHIFT=s["mshift"],
                     seed=s["seed"])
    lines, total = [], 0
    for t in range(s["steps"]):
        loss, flips = bo.step()
        total += flips
        lines.append(f"step {t} loss {loss} flips {flips}")
    xt, yt = np.load(data / "xte.npy"), np.load(data / "yte.npy")
    lines.append(f"test {bo.correct(xt, yt)} / {len(yt)}")
    assert total > 0, "the settings should move some trits"
    return "\n".join(lines) + "\n", bo


def test_boost_interpreted_matches_numpy(data, boost_reference, tmp_path):
    r = subprocess.run([sys.executable, "-m", "tern", str(BOOST), *boost_argv(data, tmp_path / "i")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    check(r.stdout, str(tmp_path / "i"), boost_reference)


@needs_arm64
def test_boost_compiled_matches_numpy(data, boost_reference, tmp_path):
    exe = tmp_path / "evo_boost"
    build(BOOST.read_text(), exe, BOOST)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *boost_argv(data, tmp_path / "c")],
                       capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    check(r.stdout, str(tmp_path / "c"), boost_reference)


def test_boost_credit_is_the_subgradient():
    """The measured credits (moves of +-1, central differences) equal the hinge loss's subgradient from a
    backward pass, except where a move crosses a kink of the loss."""
    from evo import boost
    rng = np.random.default_rng(2)
    x, y = rng.integers(0, 128, (64, 784)), rng.integers(0, 10, 64)
    bo = boost.Boost(x, y, H=32, B=64, MSHIFT=3)
    pre, h, z = bo.forward(bo.x)
    (gz, gp), (bz, bp) = bo.credits(pre, h, z, bo.y), bo.backprop(pre, h, z, bo.y)
    assert np.array_equal(gz, bz)
    assert (gp != bp).mean() < 0.01 and np.abs(gp).max() > 0


def test_deep_boost_credits_and_step():
    """evo/deep.py --method boost: with ReLU and a tiny move, a unit's measured credit equals the derivative of
    its head's readout loss, and a head's measured credit equals the loss's derivative at its raw outputs; a
    step (trit activations, own and shared heads, 1-3 layers) keeps every weight and head ternary."""
    import argparse
    from evo import deep
    from evo.ternary_evo import TEMP, standardize, std_backward
    rng = np.random.default_rng(0)
    x, y = rng.random((16, 784)), rng.integers(0, 10, 16)
    W, R = rng.normal(0, 1, (784, 32)), rng.normal(0, 1, (32, 10))
    pre, _ = standardize(x @ W)
    h = deep.act(pre, "relu")
    g, zr = deep.unit_credit(pre, h, R, y, "relu", 1e-5)
    zs, sdz = standardize(zr)
    p = np.exp(TEMP * zs - (TEMP * zs).max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    p[np.arange(16), y] -= 1
    dzr = std_backward(TEMP * p, zs, sdz)
    assert np.abs(g - (dzr @ R.T) * (pre > 0)).max() < 1e-6 * np.abs(dzr @ R.T).max()
    assert np.abs(deep.head_credit(zr, y, 1e-5) - dzr).max() < 1e-6 * np.abs(dzr).max()
    # a move scored further up: the exact loss change of the moved network, by brute force for one unit
    W2 = rng.normal(0, 1, (32, 32))
    pre, _ = standardize(x @ W)
    h = deep.act(pre, "trit")
    g = deep.reach_credit(pre, h, [W2], R, y, "trit", 0.5, chunk=7)
    b, j = np.argwhere(g != 0)[0]
    top = lambda hh: deep.readout_loss(deep.act(standardize(hh @ W2)[0], "trit") @ R, y)[b]
    hp, hm = h.copy(), h.copy()
    hp[b, j], hm[b, j] = deep.act(pre[b, j] + 0.5, "trit"), deep.act(pre[b, j] - 0.5, "trit")
    assert np.isclose(g[b, j], top(hp) - top(hm))
    assert np.allclose(deep.reach_credit(pre, h, [], R, y, "trit", 0.5), deep.unit_credit(pre, h, R, y, "trit", 0.5)[0])
    for L, reach in ((1, 0), (2, 0), (3, 0), (3, -1)):
        for heads in ("own", "shared"):
            a = argparse.Namespace(method="boost", layers=L, hidden=24, act="trit", heads=heads, delta=0.5,
                                   std="project", gamma=0.5, tau=0.01, reach=reach)
            m = deep.Model(a, np.random.default_rng(1))
            xb, yb = rng.random((9, 784)).astype(np.float32), rng.integers(0, 10, 9)
            m.step(xb, yb, 0.0)
            assert m.flips > 0
            for t in m.T + getattr(m, "R", []):
                assert set(np.unique(t)) <= {-1, 0, 1}


# ---------------------------------------------------------------- all-trit stagewise readout credit (examples/evo_boost_deep.tern)

BOOST_DEEP = ROOT / "examples" / "evo_boost_deep.tern"
# steps hidden batch eta gamma mshift seed (layers from the parameter): small, with a gain that moves trits
BOOST_DEEP_SETTINGS = dict(steps=8, hidden=16, batch=24, eta=40000, gamma=100, mshift=2, seed=3)


@pytest.fixture(scope="module", params=[(1, "boost", 0, 0, 0, 0), (3, "boost", 0, 0, 0, 0), (3, "bp", 0, 0, 0, 0),
                                        (3, "boost", 30, 1, 0, 0), (3, "bp", 30, 1, 0, 0), (3, "boost", 30, 0, 5, 0),
                                        (3, "bp", 30, 0, 5, 0), (1, "bp", 30, 0, 5, 1), (3, "bp", 30, 0, 5, 1),
                                        (3, "bp", 30, 0, 5, 3)],
                ids=["L1", "L3", "L3-bp", "L3-wd-sq", "L3-bp-wd-sq", "L3-q5", "L3-bp-q5", "L1-bp-scale",
                     "L3-bp-scale", "L3-bp-scale-sd"])
def deep_layers(request):
    """(layers, method, warmdown %, squared hinge, accumulator bits, bpv): readout credit, or the straight-through
    backprop baseline (bpv: + the standardization's scale term 1, + the per-example 1 / sd 2)."""
    return request.param


def boost_deep_argv(data, prefix, layers):
    s, (L, method, wd, sq, acc, bpv) = BOOST_DEEP_SETTINGS, layers
    return [str(s["steps"]), str(L)] + [str(s[k]) for k in ("hidden", "batch", "eta", "gamma", "mshift", "seed")] + \
        [str(prefix), str(data), method, "0", "0", str(wd), str(sq), str(acc), str(bpv)]


@pytest.fixture(scope="module")
def boost_deep_reference(data, deep_layers):
    from evo import boost_deep
    s = BOOST_DEEP_SETTINGS
    x, y = np.load(data / "xtr.npy"), np.load(data / "ytr.npy")
    L, method, wd, sq, acc, bpv = deep_layers
    bo = boost_deep.BoostDeep(x, y, L=L, H=s["hidden"], B=s["batch"], ETA=s["eta"], GAMMA=s["gamma"],
                              MSHIFT=s["mshift"], seed=s["seed"], method=method, WD=wd, SQ=sq, ACC=acc, BPV=bpv)
    lines, total = [], 0
    for t in range(s["steps"]):
        loss, flips = bo.step(t * 65536 // s["steps"])
        total += flips
        lines.append(f"step {t} loss {loss} flips {flips}")
    xt, yt = np.load(data / "xte.npy"), np.load(data / "yte.npy")
    lines.append(f"test {bo.correct(xt, yt)} / {len(yt)}")
    assert total > 0, "the settings should move some trits"
    return "\n".join(lines) + "\n", bo


def check_deep(text, prefix, reference):
    want, bo = reference
    assert text == want
    for k, W in enumerate(bo.M):
        assert np.array_equal(np.load(f"{prefix}_m{k}.npy"), W), f"matrix {k}"


def test_boost_deep_interpreted_matches_numpy(data, deep_layers, boost_deep_reference, tmp_path):
    r = subprocess.run([sys.executable, "-m", "tern", str(BOOST_DEEP),
                        *boost_deep_argv(data, tmp_path / "i", deep_layers)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    check_deep(r.stdout, str(tmp_path / "i"), boost_deep_reference)


@needs_arm64
def test_boost_deep_compiled_matches_numpy(data, deep_layers, boost_deep_reference, tmp_path):
    exe = tmp_path / "evo_boost_deep"
    build(BOOST_DEEP.read_text(), exe, BOOST_DEEP)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe),
                        *boost_deep_argv(data, tmp_path / "c", deep_layers)],
                       capture_output=True, text=True, timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    check_deep(r.stdout, str(tmp_path / "c"), boost_deep_reference)


def test_boost_deep_moves_are_the_float_thresholds():
    """The integer moved trits equal the float model's act(y +- 1/2) on the standardized pre-activation, and the
    trit activation equals act(y) (deep.py's threshold 1/2), away from exact ties."""
    from evo import boost_deep, deep
    rng = np.random.default_rng(5)
    h, W = rng.integers(0, 128, (40, 784)), rng.integers(-1, 2, (784, 32)).astype(np.int8)
    c, S, t = boost_deep.Layer.forward(h, W)
    y = c / np.sqrt(S / 32)
    H = 32
    far = H * c * c > S
    up = (c > 0).astype(np.int64) - (far & (c < 0))
    dn = (far & (c > 0)).astype(np.int64) - (c < 0)
    assert np.array_equal(t, deep.act(y, "trit"))
    assert np.array_equal(up, deep.act(y + 0.5, "trit")) and np.array_equal(dn, deep.act(y - 0.5, "trit"))


def test_rl_population_policy_gradient():
    """evo/rl.py hybrid: the population REINFORCE gradient (each member at its own weights, summed) matches
    finite differences of its surrogate under a change shared by all members, and it is zero when every
    episode of the population fares the same."""
    from evo import rl
    rng = np.random.default_rng(1)
    M, E = 3, 2
    W1s, W2s = rng.normal(0, 1, (M, 6, 8)), rng.normal(0, 1, (M, 8, 3))
    _, _, trace = rl.rollout(rl.Acrobot(), rng, W1s, W2s, E, greedy=False, record="all")
    g1, g2 = rl.pop_pg_gradient(trace, W1s, W2s)
    rew = np.stack([t[3] for t in trace])
    rtg = np.cumsum(rew[::-1], 0)[::-1]
    mask = np.stack([t[2] for t in trace])
    adv = (rtg - rtg.mean((1, 2), keepdims=True)) * mask
    m = mask.sum()
    adv /= np.sqrt((adv ** 2).sum() / m)

    def loss(d1, d2):
        tot = 0.0
        for t, (obs, act, _, _) in enumerate(trace):
            z = rl.policy_logits(obs, W1s + d1, W2s + d2)
            lp = z - z.max(-1, keepdims=True)
            lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
            tot -= (adv[t] * np.take_along_axis(lp, act[..., None], -1)[..., 0]).sum() / m
        return tot

    for j, g in ((0, g1), (1, g2)):
        for _ in range(6):
            i = tuple(rng.integers(0, s) for s in g.shape)
            d = [np.zeros(g1.shape), np.zeros(g2.shape)]
            d[j][i] = 1e-6
            lp = loss(*d)
            d[j][i] = -1e-6
            num = (lp - loss(*d)) / 2e-6
            assert abs(num - g[i]) <= 1e-5 * max(1e-9, abs(num) + abs(g[i])) + 1e-9
    _, _, trace = rl.rollout(rl.MountainCar(), rng, np.zeros((2, 2, 8)), np.zeros((2, 8, 3)), 4, greedy=False,
                             record="all")
    z1, z2 = rl.pop_pg_gradient(trace, np.zeros((2, 2, 8)), np.zeros((2, 8, 3)))
    assert not z1.any() and not z2.any()


# examples/evo_rl_hybrid.tern (integer-only RL: block ES and the ES + population policy-gradient hybrid on
# an integer MountainCar) against its numpy reference evo/int_rl.py. A strong engine and short episodes, so
# that members reach the goal in every generation and the policy-gradient path runs.
RL_PROG = ROOT / "examples" / "evo_rl_hybrid.tern"
RL = dict(gens=8, hidden=16, pop=16, a=1 << 28, lam=128, g0=77, tau=64, steps=80, power=5000, seed=1)


@pytest.fixture(scope="module", params=[("es", 4), ("hybrid", 0), ("hybrid", 4)],
                ids=["es-block", "hybrid", "hybrid-block"])
def rl_case(request):
    from evo import int_rl
    method, units = request.param
    s = RL
    rl = int_rl.IntRL(H=s["hidden"], P=s["pop"], A=s["a"], U=units, method=method, L=s["lam"], G0=s["g0"],
                      TAU=s["tau"], T=s["steps"], power=s["power"], gens=s["gens"], seed=s["seed"])
    lines, solved = [], 0
    for g in range(s["gens"]):
        best, total, flips = rl.step()
        solved += best > -s["steps"]
        lines.append(f"gen {g} best {best} total {total} flips {flips}")
    lines.append(f"eval {rl.evaluate()} / 100 episodes")
    assert solved == s["gens"], "some member should reach the goal in every generation"
    argv = [str(s[k]) for k in ("gens",)] + [str(int(method == "hybrid"))] + \
        [str(s[k]) for k in ("hidden", "pop", "a")] + [str(units)] + \
        [str(s[k]) for k in ("lam", "g0", "tau", "steps", "power", "seed")]
    return argv, "\n".join(lines) + "\n", rl


def rl_check(r, files, rl_case):
    _, want, rl = rl_case
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
    assert np.array_equal(np.load(files + "_w1.npy"), rl.W1.astype(np.int8))
    assert np.array_equal(np.load(files + "_w2.npy"), rl.W2.astype(np.int8))


def test_rl_interpreted_matches_numpy(rl_case, tmp_path):
    r = subprocess.run([sys.executable, "-m", "tern", str(RL_PROG), *rl_case[0], str(tmp_path / "i")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    rl_check(r, str(tmp_path / "i"), rl_case)


@needs_arm64
def test_rl_compiled_matches_numpy(rl_case, tmp_path):
    exe = tmp_path / "evo_rl_hybrid"
    build(RL_PROG.read_text(), exe, RL_PROG)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *rl_case[0], str(tmp_path / "c")],
                       capture_output=True, text=True, timeout=180, cwd=ROOT)
    rl_check(r, str(tmp_path / "c"), rl_case)


def test_boost_lm_windows_and_credit_with_many_classes():
    """evo/boost_lm.py: the one-hot windows encode the previous K characters, and with V != 10 classes the
    unit and head credits of evo/boost_deep.py are still the hinge's exact change under each move."""
    from evo import boost_deep, boost_lm
    ids, V = boost_lm.encode("the cat sat on the mat. " * 20)
    K = 3
    x, y = boost_lm.windows(ids, K, V)
    rows = np.array([0, 5, 17])
    xb = x[rows]
    assert xb.shape == (3, K * V) and np.array_equal(xb.sum(-1), [K] * 3)
    for r, b in zip(rows, xb):
        assert [int(np.flatnonzero(b[k * V:(k + 1) * V])[0]) for k in range(K)] == list(ids[r:r + K])
    assert np.array_equal(y[rows], ids[rows + K])
    bo = boost_deep.BoostDeep(x, y, L=2, H=12, B=16, seed=4, C=V)
    assert bo.M[bo.L].shape == (12, V) and bo.M[bo.L + 1].shape == (12, V)
    xb, yb = x[np.arange(16)], y[:16]
    c, S, t = boost_deep.Layer.forward(xb, bo.M[0])
    R = bo.head(0).astype(np.int64)
    z, m = t @ R, bo.margin(t)
    rws = np.arange(16)
    g = bo.unit_credit(c, S, t, R, yb, m, z)
    H = 12
    far = H * c * c > S
    up = (c > 0).astype(np.int64) - (far & (c < 0))
    dn = (far & (c > 0)).astype(np.int64) - (c < 0)
    for j in range(H):
        Ls = []
        for mv in (up, dn):
            tt = t.copy()
            tt[:, j] = mv[:, j]
            zz = tt @ R
            Ls.append(boost_deep.hinge(zz, zz[rws, yb][:, None], m))   # the margin stays the unmoved one
        assert np.array_equal(g[:, j], Ls[0] - Ls[1]), j
    gz = bo.head_credit(z, yb, m)
    for k in range(V):
        zp, zm = z.copy(), z.copy()
        zp[:, k] += 1
        zm[:, k] -= 1
        want = boost_deep.hinge(zp, zp[rws, yb][:, None], m) - boost_deep.hinge(zm, zm[rws, yb][:, None], m)
        assert np.array_equal(gz[:, k], want), k
    for method in ("boost", "bp"):
        b2 = boost_deep.BoostDeep(x, y, L=2, H=12, B=16, ETA=40000, GAMMA=100, seed=4, method=method, ACC=5, C=V)
        assert sum(b2.step()[1] for _ in range(4)) > 0


# ---------------------------------------------------------------- sharded ES vs backprop in tern (examples/evo_shard.tern)

SHARD = ROOT / "examples" / "evo_shard.tern"
# method steps hidden experts units pop batch eta gamma mshift seed data seconds eval loss a naive out wd acc
SHARD_SETTINGS = dict(steps=6, hidden=16, experts=4, units=2, pop=8, batch=24, eta=20000, gamma=10, mshift=2, seed=3)


def shard_argv(data, prefix, method, loss=0, naive=0, experts=None, a=1 << 30, wd=0, acc=0, eta=None, mshift=None):
    s = dict(SHARD_SETTINGS, experts=experts or SHARD_SETTINGS["experts"], eta=eta or SHARD_SETTINGS["eta"],
             mshift=SHARD_SETTINGS["mshift"] if mshift is None else mshift)
    return [method] + [str(s[k]) for k in ("steps", "hidden", "experts", "units", "pop", "batch", "eta", "gamma",
                                           "mshift", "seed")] + \
        [str(data), "0", "0", str(loss), str(a), str(naive), str(prefix), str(wd), str(acc)]


def run_tern(prog, argv):
    r = subprocess.run([sys.executable, "-m", "tern", str(prog), *argv], capture_output=True, text=True, timeout=600,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize("loss", [0, 1, 2], ids=["indep", "sum", "ens"])
def test_shard_fast_path_is_the_naive_evaluation(data, loss, tmp_path):
    """Each member's x @ W1 with only its probed columns recomputed gives the same trace and trits as evaluating
    the member's whole W1 from scratch."""
    fast = run_tern(SHARD, shard_argv(data, tmp_path / "f", "es", loss))
    naive = run_tern(SHARD, shard_argv(data, tmp_path / "n", "es", loss, naive=1))
    assert fast == naive
    assert "flips 0" not in fast.splitlines()[-2], "the settings should move some trits"
    for k in ("w1", "w2"):
        assert np.array_equal(np.load(f"{tmp_path}/f_{k}.npy"), np.load(f"{tmp_path}/n_{k}.npy"))


@pytest.mark.parametrize("opts", [(0, 0), (30, 5)], ids=["plain", "wd-acc5"])
def test_shard_bp_with_one_expert_is_round_9s_bp(data, opts, tmp_path):
    """experts = 1: method bp is evo_boost_deep.tern's straight-through backprop at L = 1, trace and trits."""
    wd, acc = opts
    s = SHARD_SETTINGS
    mine = run_tern(SHARD, shard_argv(data, tmp_path / "s", "bp", experts=1, wd=wd, acc=acc, eta=10000, mshift=3))
    argv = [str(v) for v in (s["steps"], 1, s["hidden"], s["batch"], 10000, s["gamma"], 3, s["seed"])] + \
        [str(tmp_path / "d"), str(data), "bp", "0", "0", str(wd), "0", str(acc)]
    theirs = run_tern(BOOST_DEEP, argv)
    assert mine == theirs
    assert np.array_equal(np.load(f"{tmp_path}/s_w1.npy"), np.load(f"{tmp_path}/d_m0.npy"))
    assert np.array_equal(np.load(f"{tmp_path}/s_w2.npy"), np.load(f"{tmp_path}/d_m1.npy"))


@needs_arm64
@pytest.mark.parametrize("method", ["es", "bp"])
def test_shard_compiled_matches_interpreted(data, method, tmp_path):
    exe = tmp_path / "evo_shard"
    build(SHARD.read_text(), exe, SHARD)
    argv = shard_argv(data, tmp_path / "c", method)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                       timeout=180, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout == run_tern(SHARD, shard_argv(data, tmp_path / "i", method))
