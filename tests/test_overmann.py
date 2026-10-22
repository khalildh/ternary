"""The Overmann experiments (overmann/, docs/overmann_experiments.md): the hetero-associative TAM port (exact recall
below capacity, an empty read for unknown keys and for ties, his default threshold), FlyHash, the unique gate, and the
LM's sliding-window log-probs."""

import numpy as np
import pytest

from overmann.tam import TAM, FlyHash, default_threshold, random_sets


def test_threshold_matches_his_table():
    # "Creating Intelligence" p. 52: N 1000, P 10 -> T 7 (auto-associative); our hetero default for the same sizes
    assert default_threshold(1000, 10, 1000, 10) == 7
    assert default_threshold(1000, 7, 1000, 7) == 6


def test_recall_noise_and_unknown():
    rng = np.random.default_rng(0)
    m = TAM(300, 12, 200, 8)
    A, B = random_sets(2000, 300, 12, rng), random_sets(2000, 200, 8, rng)
    for a, b in zip(A, B):
        m.write(a, b)
    for a, b in zip(A[:50], B[:50]):
        assert np.array_equal(m.read(a), b)                       # exact recall
        x = a.copy()
        x[:2] = rng.choice(np.setdiff1d(np.arange(300), a), 2, replace=False)
        assert np.array_equal(m.read(x), b)                       # two of twelve elements replaced
    unknown = random_sets(50, 300, 12, rng)
    assert sum(len(m.read(u)) for u in unknown) == 0              # unknown keys read empty


def test_tie_reads_empty_and_subsampling_breaks_it():
    rng = np.random.default_rng(1)
    m = TAM(500, 10, 500, 10)
    (a1, a2), (b1, b2) = random_sets(2, 500, 10, rng), random_sets(2, 500, 10, rng)
    m.write(a1, b1)
    m.write(a2, b2)
    both = np.union1d(a1, a2)
    assert len(m.read(both)) == 0                                  # p. 29: a union of two equal patterns ties
    assert np.array_equal(m.read(both[both != a1[0]]), b2)         # one element less: a unique best match


def test_flyhash():
    rng = np.random.default_rng(2)
    H = rng.normal(size=(200, 16)).astype(np.float32)
    f = FlyHash(16, 400, 12, seed=3).fit(H)
    k = f(H[:5])
    assert k.shape == (5, 12) and np.array_equal(k, f(H[:5])) and (np.diff(k, axis=1) > 0).all()
    assert len(np.intersect1d(f(H[0])[0], f(H[0] + 1e-4)[0])) == 12     # nearby inputs: the same code
    assert len(np.intersect1d(k[0], k[1])) < 8                            # unrelated inputs: little overlap


def test_unique_gate():
    pytest.importorskip("torch")
    from trimem.context import Prediction
    from overmann.gate import Unique
    g = Unique(0.5, 3)
    lp = np.log(np.full(4, 0.25))
    assert g(Prediction(3, [1], [2]), lp) == 0.5
    assert g(Prediction(3, [1, 2], [2, 1]), lp) == 0.0            # ambiguous: no answer
    assert g(Prediction(2, [1], [1]), lp) == 0.0                  # below min_order
    assert g(Prediction(), lp) == 0.0


def _tam_case(tmp_path, NA, PA, NB, PB, m, seed):
    """Random associations and queries (clean, 1-2 elements replaced, unknown, and a union of two keys: a tie)."""
    rng = np.random.default_rng(seed)
    A, B = random_sets(m, NA, PA, rng), random_sets(m, NB, PB, rng)
    qs = []
    for q in range(80):
        x = A[q % m].copy()
        k = q % 5
        if k in (1, 2):
            x[:k] = rng.choice(np.setdiff1d(np.arange(NA), x), k, replace=False)
        elif k == 3:
            x = random_sets(1, NA, PA, rng)[0]
        elif k == 4:
            x = np.union1d(A[q % m], A[(q + 1) % m])
        qs.append(np.sort(x))
    Q = np.full((len(qs), max(map(len, qs))), -1, np.int64)
    for i, x in enumerate(qs):
        Q[i, :len(x)] = x
    for name, arr in (("A", A), ("B", B), ("Q", Q)):
        np.save(tmp_path / f"{name}.npy", arr.astype(np.int64))
    ref = TAM(NA, PA, NB, PB)
    for a, b in zip(A, B):
        ref.write(a, b)
    return [ref.read(x[x >= 0]).tolist() for x in Q], ref


def _tam_out(path):
    return [[int(v) for v in row if v >= 0] for row in np.load(path)]


@pytest.mark.parametrize("NA,PA,NB,PB,m", [(200, 10, 120, 6, 3000), (2048, 24, 256, 8, 300)])
def test_tern_tam_equals_python(tmp_path, NA, PA, NB, PB, m):
    import subprocess
    import sys
    from tern import target
    from tern.compiler import build
    from ternary.paths import ROOT
    want, ref = _tam_case(tmp_path, NA, PA, NB, PB, m, seed=NA)
    prog = ROOT / "examples" / "tam_check.tern"
    argv = [str(tmp_path), str(NA), str(PA), str(NB), str(PB)]
    r = subprocess.run([sys.executable, "-m", "tern", str(prog), *argv], capture_output=True, text=True,
                       timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"T {ref.T} bits {ref.bits()}"
    assert _tam_out(tmp_path / "out.npy") == want
    assert sum(map(bool, want)) >= len(want) // 2                  # the known queries recall
    if target.RUNS_COMPILED:
        exe = tmp_path / "tam_check"
        build(prog.read_text(), exe, prog)
        (tmp_path / "out.npy").unlink()
        c = subprocess.run([str(exe), *argv], capture_output=True, text=True, timeout=300)
        assert c.returncode == 0, c.stderr
        assert c.stdout == r.stdout and _tam_out(tmp_path / "out.npy") == want


def _phrases(T, seed):
    """A token sequence with repeated phrases (an n-gram memory has something to recall) and Zipf noise."""
    rng = np.random.default_rng(seed)
    phrases = [rng.integers(0, 500, rng.integers(3, 8)) for _ in range(30)]
    out = []
    while len(out) < T:
        out.extend(phrases[rng.integers(0, 30)] if rng.random() < 0.6 else [min(int(rng.zipf(1.5)), 499)])
    return np.array(out[:T], np.int64)


def test_tern_ctxmem_agrees_with_exact_dict(tmp_path):
    import subprocess
    import sys
    from tern import target
    from tern.compiler import build
    from ternary.paths import ROOT
    from trimem.context import ExactContext
    ids = _phrases(500, 0)
    np.save(tmp_path / "ids.npy", ids)
    ex = ExactContext((2, 3, 4)).run(ids)
    prog = ROOT / "examples" / "ctxmem_check.tern"
    argv = [str(tmp_path / "ids.npy"), str(tmp_path / "out.npy"), "chunk=200"]   # 3 chunks: their counts add
    r = subprocess.run([sys.executable, "-m", "tern", str(prog), *argv], capture_output=True, text=True,
                       timeout=1200, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    out = np.load(tmp_path / "out.npy")
    same = np.mean([o == p.order and (i, c) == p.top() for (o, i, c), p in zip(out.tolist(), ex)])
    answered = np.mean([p.order > 0 for p in ex])
    assert answered > 0.4 and same >= 0.99, (answered, same)
    if target.RUNS_COMPILED:
        exe = tmp_path / "ctxmem_check"
        build(prog.read_text(), exe, prog)
        c = subprocess.run([str(exe), argv[0], str(tmp_path / "out2.npy"), argv[2]], capture_output=True,
                           text=True, timeout=600)
        assert c.returncode == 0, c.stderr
        assert c.stdout == r.stdout and np.array_equal(np.load(tmp_path / "out2.npy"), out)


def test_sliding_window_logprobs():
    torch = pytest.importorskip("torch")
    from overmann import lm
    torch.manual_seed(0)
    m = lm.LM(V=50, D=32, L=2, H=2, dk=4, T=16).eval()
    ids = np.random.default_rng(0).integers(0, 50, 40)
    lp = lm.logprobs(m, ids, window=16, stride=8)
    with torch.no_grad():
        full = torch.log_softmax(m(torch.as_tensor(ids[:16])[None])[0], -1).numpy()
        tail = torch.log_softmax(m(torch.as_tensor(ids[24:40])[None])[0], -1).numpy()
    assert np.allclose(lp[:16], full, atol=1e-5)                   # inside the window: the plain forward
    assert np.allclose(lp[32:40], tail[8:], atol=1e-5)             # past it: positions see the last 8-16 tokens
