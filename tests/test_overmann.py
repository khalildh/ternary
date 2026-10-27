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


@pytest.mark.parametrize("dele", [0, 150, 300])
def test_tern_counter_tam_deletes_exactly(tmp_path, dele):
    """The counter memory reads as the OR memory; deleting K associations leaves exactly the memory of the others
    (all of them: an empty memory, every read empty)."""
    import subprocess
    import sys
    from ternary.paths import ROOT
    NA, PA, NB, PB, m = 2048, 24, 256, 8, 300
    _tam_case(tmp_path, NA, PA, NB, PB, m, seed=7)
    A, B, Q = (np.load(tmp_path / f"{n}.npy") for n in "ABQ")
    ref = TAM(NA, PA, NB, PB)
    for a, b in zip(A[dele:], B[dele:]):
        ref.write(a, b)
    want = [ref.read(x[x >= 0]).tolist() for x in Q]
    prog = ROOT / "examples" / "tam_check.tern"
    r = subprocess.run([sys.executable, "-m", "tern", str(prog), str(tmp_path), str(NA), str(PA), str(NB), str(PB),
                        str(TAM(NA, PA, NB, PB).T), "counters=1", f"del={dele}"],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"T {ref.T} bits {ref.bits()}"
    assert _tam_out(tmp_path / "out.npy") == want
    if dele == m:
        assert ref.bits() == 0 and not any(want)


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


@pytest.fixture(scope="module")
def tiny_hybrid(tmp_path_factory):
    """A random tiny integer hybrid (V 300, d32, 2 layers, window 64) and a data dir: a BPE of 300 tokens, valid.npy."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from test_modelbench_hybrid import make_ckpt
    root = tmp_path_factory.mktemp("overmann")
    ck = make_ckpt(root / "run", V=300, cfg_rest=(32, 2, 2, 6, 4, 1, 64, 45))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    rng = np.random.default_rng(0)
    words = "the a ship sailed over sea to island where old captain kept gold and map of house river".split()
    text = [" ".join(rng.choice(words, 12)) + "." for _ in range(400)]
    tok.train_from_iterator(text + ["The capital of Zorbania is Quellport. The passkey is 12345. The code for apple is"],
                            trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    data = root / "data"
    data.mkdir()
    tok.save(str(data / "tokenizer.json"))
    np.save(data / "valid.npy", np.array(tok.encode(" ".join(text)).ids, np.int64))
    return ck, data


def _both(prog, argv, tmp_path):
    """stdout of prog interpreted and compiled (the last line of the gate's, a timing, dropped)."""
    import subprocess
    import sys
    from tern import target
    from tern.compiler import build
    from ternary.paths import ROOT
    env = {**__import__("os").environ, "TERN_PATH": str(ROOT / "examples"), "TERN_DEVICE": "cpu"}
    src = ROOT / "examples" / prog
    r = subprocess.run([sys.executable, "-m", "tern", str(src), *argv], capture_output=True, text=True, timeout=1800,
                       cwd=ROOT, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    out = [l for l in r.stdout.splitlines() if not l.startswith("done in")]
    if target.RUNS_COMPILED:
        exe = tmp_path / prog.replace(".tern", "")
        old = __import__("os").environ.get("TERN_PATH")
        __import__("os").environ["TERN_PATH"] = env["TERN_PATH"]
        try:
            build(src.read_text(), exe, src)
        finally:
            if old is None:
                del __import__("os").environ["TERN_PATH"]
            else:
                __import__("os").environ["TERN_PATH"] = old
        c = subprocess.run([str(exe), *argv], capture_output=True, text=True, timeout=900, cwd=ROOT, env=env)
        assert c.returncode == 0, c.stderr[-3000:]
        assert [l for l in c.stdout.splitlines() if not l.startswith("done in")] == out
    return out


def test_tern_gate_driver(tiny_hybrid, tmp_path):
    import json
    ck, data = tiny_hybrid
    out = _both("overmann_gate.tern", [str(ck), str(data), "lengths=128,256", "seeds=1", "fit=1", "nll=1", "T0=128",
                                       "K=2", "Q=1", "n=40", "p=3", "stride=32"], tmp_path)
    rows = [json.loads(l) for l in out]
    assert rows[0]["T"] == 64 and "bookfit" in rows[0]["gates"]
    nll = rows[1]["book_nll"]
    assert nll["fixed0.5"] >= nll["model"] - 1.0                        # a probability mixture, not a free lunch
    recall = rows[2:]
    assert len(recall) == 4 and all(r["memory_em"] == 1.0 for r in recall)   # the exact memory holds every answer
    assert all(r["em_logprob"]["unique0.9"][0] >= r["em_logprob"]["model"][0] for r in recall)


def test_tern_facts_driver(tiny_hybrid, tmp_path):
    import json
    ck, data = tiny_hybrid
    out = _both("overmann_facts.tern", ["eval", str(ck), str(data), str(tmp_path / "out"), "n=2", "layer=1",
                                        "book=2", "tam_T=0", "bag_T=0", "stop=20", "undo=0"], tmp_path)
    rows = {r["method"]: r for r in map(json.loads, out) if "method" in r}
    undo = {r["undo"]: r for r in map(json.loads, out) if "undo" in r}
    c = undo["counter"]
    assert c["kept_exact_before"] == c["kept_exact"] == 1.0                 # deleting a fact keeps the others
    assert c["bits_after_all"] == 0 and c["book_answers_after_all"] == 0
    assert c["book_max_abs_diff"] == 0.0                                    # all deleted: exactly the unedited model
    assert rows["none"]["nbr_kl"] == 0.0 and rows["none"]["book_dnll"] == 0.0
    tam_rows = [r for k, r in rows.items() if k.startswith("tam T=default")]
    assert len(tam_rows) == 1 and tam_rows[0]["exact"] == 1.0              # written facts read back exactly
    bag_rows = [r for k, r in rows.items() if k.startswith("shr+sdr")]
    assert len(bag_rows) == 2 and all(r["exact"] == 1.0 for r in bag_rows)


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


def test_gate_forward_feeds_trimem_the_model_distribution():
    """trimem's log_softmax divides Q16 logits by 2^16: the adapter's output must come back as the model's log-probs
    (a plain log-prob array would be flattened to near uniform)."""
    torch = pytest.importorskip("torch")
    from overmann import lm
    from overmann.gate import Forward
    from trimem.longctx import log_softmax
    torch.manual_seed(0)
    m = lm.LM(V=50, D=32, L=2, H=2, dk=4, T=16).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(20)                                   # a peaked distribution, far from uniform
    ids = np.random.default_rng(1).integers(0, 50, 30)
    assert np.allclose(log_softmax(Forward(m, 16, 8).forward(ids)), lm.logprobs(m, ids, 16, 8), atol=1e-4)
