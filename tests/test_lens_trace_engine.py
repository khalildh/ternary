"""The inspector's trace on the tern forward (lens/inspector.py trace / trace_ref; docs/lens_tern.md "The trace"):
the Trace built from the tern forward's recordings (the record-only sites L.probs, L.lens, scores and the residual
sites) equals the numpy reference's in every field, on the integer hybrid (the small checkpoints, every checkpoint
feature: KVQ levels, CQ, quantized queries, local windows with sinks, YaRN, a base width D0 < D, the two-level head,
per-head output gates with rope_glob; the CPU path compiled, and the GPU path in the interpreter's simulation, stored
and recomputed attention, by several chunks) and on the integer transformer. Then each tool that reads the trace
(DLA, attribution and neuron graphs, neuron dashboards, the tuned lens's data, sinks, numerics, the head survey) gives
the same result under LENS_ENGINE=numpy and =tern."""

import json

import numpy as np
import pytest
from test_hybrid_decode import ckpt, make_ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)
from test_int_forward import random_float_model
from test_lens_tern_forward import featured, lfm3, two_level  # noqa: F401 - checkpoints (fixtures)

from chat.engine import HybridRefBackend, RefBackend
from lens import attribution as A
from lens import dla as DLA
from lens import head_survey as HS
from lens import inspector as I
from lens import neuron_graph as NG
from lens import neurons as N
from lens import numerics as NU
from lens import patching as P
from lens import sinks as SK
from lens import tern_forward as TF
from lens import tuned_lens as TL
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

IDS = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]


@pytest.fixture(scope="module", autouse=True)
def stop_servers():
    yield
    TF._close_all()


def pieces(ids):
    return [f"<{i}>" for i in ids]


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k not in ("ms", "t_linearize", "seconds", "forward_seconds",
                                                                "peak_rss_mb")}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def same_json(a, b):
    assert json.dumps(plain(a), sort_keys=True) == json.dumps(plain(b), sort_keys=True)


def same_trace(a, t):
    """Two Traces equal in every field (dtypes and shapes too), and in every view the inspector serves."""
    for f in ("ids", "ffn_name", "kv", "head", "qlevels", "n_layers"):
        assert getattr(a, f) == getattr(t, f), f
    for f in ("x", "mid", "attn", "ffn", "lens"):
        u, v = getattr(a, f), getattr(t, f)
        assert len(u) == len(v), f
        for i, (p, q) in enumerate(zip(u, v)):
            p, q = np.asarray(p), np.asarray(q)
            assert p.dtype == q.dtype and p.shape == q.shape and np.array_equal(p, q), (f, i)
    for f in ("logits", "scores"):
        p, q = getattr(a, f), getattr(t, f)
        assert p.dtype == q.dtype and p.shape == q.shape and np.array_equal(p, q), f
    same_json(a.summary(pieces), t.summary(pieces))
    for l in range(a.n_layers):
        assert a.attention(l) == t.attention(l)
    for p in range(len(a.ids)):
        assert a.position(p, pieces) == t.position(p, pieces)


def both(b, ids):
    """The trace of ids under numpy and under tern (the tern forward's: the engine checked), equal."""
    assert I.trace_engine(b, "tern") == "tern" and I.trace_engine(b, "numpy") == "numpy"
    a = I.trace(b, ids, engine="numpy")
    t = I.trace(b, ids, engine="tern")
    same_trace(a, t)
    return a, t


# ------------------------------------------------------------------ the trace

def test_trace_small(ckpt):  # noqa: F811
    b = HybridRefBackend(ckpt)
    V = b.cfg.V
    both(b, [t % V for t in IDS])
    both(b, [3])                                           # one token
    both(b, [int(t) for t in np.random.default_rng(1).integers(0, V, int(b.info["max_len"]))])   # the whole context


@pytest.mark.parametrize("which", ["featured", "two_level", "lfm3"])
def test_trace_features(which, request):
    ck = request.getfixturevalue(which)
    b = HybridRefBackend(ck)
    a, t = both(b, [i % b.cfg.V for i in IDS] + [1, 2, 3, 4])
    if which == "featured":
        assert t.qlevels == 4 and t.kv == "9-level" and b.cfg.window is not None and b.cfg.yarn == (16, 8)
    elif which == "two_level":
        assert t.head == "two-level" and not np.array_equal(t.scores, t.logits)
    else:
        assert "0.g" in b.par


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("trace_int") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37, layers=3)))
    return RefBackend(path)


def test_trace_int(int_backend):
    both(int_backend, [t % 37 for t in IDS])
    both(int_backend, [5])
    both(int_backend, [int(t) for t in np.random.default_rng(2).integers(0, 37, 40)])


def test_engine_choice(ckpt, monkeypatch):  # noqa: F811
    """trace follows lens/patching.py's choice: LENS_ENGINE, the backend's lens_engine, the argument; auto is tern."""
    b = HybridRefBackend(ckpt)
    calls = []
    real = I.trace_ref
    monkeypatch.setattr(I, "trace_ref", lambda ref, ids: calls.append(ref.engine) or real(ref, ids))
    monkeypatch.delenv("LENS_ENGINE", raising=False)
    I.trace(b, [1, 2, 3])
    monkeypatch.setenv("LENS_ENGINE", "numpy")
    I.trace(b, [1, 2, 3])
    b.lens_engine = "auto"
    I.trace(b, [1, 2, 3])
    I.trace(b, [1, 2, 3], engine="numpy")
    assert calls == ["tern", "tern"]
    assert I.trace_engine(b) == "tern" and I.trace_engine(b, "numpy") == "numpy"


# ------------------------------------------------------------------ the sites

def test_record_only_sites(ckpt, int_backend):  # noqa: F811
    """L.probs, L.lens, scores: the integers of the numpy forward (a batch of 2, want=); edits there are refused."""
    ref = P.reference(HybridRefBackend(ckpt), "tern")
    cfg, par = HD.load_params(str(ckpt))
    rows = np.array([IDS, IDS[::-1]]) % cfg.V
    lg, rec = ref.forward(rows, keep=["0.probs", "1.probs", "0.lens", "scores"], want=[-1, 2])
    assert rec["0.probs"].shape == (2, cfg.H, 12, 12) and rec["0.lens"].shape == (2, 12, cfg.V)
    assert rec["scores"].shape == (2, 2, cfg.V) and np.array_equal(rec["scores"], lg)      # a flat head: the logits
    for r in range(2):
        tr = I.trace_hybrid(cfg, par, list(rows[r]))
        assert np.array_equal(rec["0.probs"][r] / 2.0 ** 15, tr.attn[0])
        assert np.array_equal(rec["1.probs"][r] / 2.0 ** 15, tr.attn[1])
        assert np.array_equal(rec["0.lens"][r] / 65536.0, tr.lens[0])
    for site in ("0.probs", "1.lens", "scores"):
        with pytest.raises(RuntimeError, match="record-only"):
            ref.forward(rows, [{"site": site, "op": "set", "values": 0}])
    with pytest.raises(RuntimeError, match="no site 2.probs"):
        ref.forward(rows, keep=["2.probs"])
    iref = P.reference(int_backend, "tern")
    _, rec = iref.forward(rows % 37, keep=["2.probs", "2.lens"])
    assert rec["2.probs"].shape == (2, 4, 12, 12) and rec["2.lens"].shape == (2, 12, 37)
    with pytest.raises(RuntimeError, match="record-only"):
        iref.forward(rows % 37, [{"site": "1.probs", "op": "set", "values": 0}])


# ------------------------------------------------------------------ the GPU path (the interpreter's simulation)

@pytest.fixture(scope="module")
def kvq1(tmp_path_factory):
    """tests/test_hybrid_decode.py's small checkpoint with ternary K / V."""
    return make_ckpt(tmp_path_factory.mktemp("kvq1"), [70, 32, 2, 2, 6, 1, 1, 16])


@pytest.fixture(scope="module")
def long_featured(tmp_path_factory):
    """featured's features with a context of 80 (YaRN 40 -> 80): several chunks of 32 query rows."""
    d = make_ckpt(tmp_path_factory.mktemp("feat80"), [70, 32, 2, 2, 6, 4, 1, 80, 45, 0, 24])
    np.save(d.parent / "qlevels.npy", np.array([4], np.int64))
    np.save(d / "window.npy", np.array([1, 3, 0, 0, 4], np.int64))
    np.save(d.parent / "rope.npy", np.array([40, 80], np.int64))
    return d


@pytest.mark.parametrize("attn", ["stored", "recompute"])
@pytest.mark.parametrize("which", ["kvq1", "featured", "two_level", "lfm3", "long_featured"])
def test_trace_gpu_sim(which, attn, request):
    ck = request.getfixturevalue(which)
    b = HybridRefBackend(ck)
    T = 70 if which == "long_featured" else 16
    ids = [int(t) for t in np.random.default_rng(3).integers(0, b.cfg.V, T)]
    gpu = TF.TernHybridRef(ck, compiled=False, device="gpu", gpu_attn=attn, gpu_chunk=32 if attn == "recompute" else 0)
    t = I.trace_ref(gpu, ids)
    assert gpu.ran_on == "gpu"
    same_trace(I.trace(b, ids, engine="numpy"), t)
    gpu.close()


# ------------------------------------------------------------------ the tools on both engines

def under(monkeypatch, fn):
    """fn() under LENS_ENGINE=numpy and =tern (with numpy's traces out of reach): the two results, equal."""
    out = {}
    for e in ("numpy", "tern"):
        monkeypatch.setenv("LENS_ENGINE", e)
        with monkeypatch.context() as m:
            if e == "tern":
                def no(*a, **k):
                    raise AssertionError("a numpy trace under the tern engine")
                for f in ("trace_hybrid", "trace_int"):
                    m.setattr(I, f, no)
            out[e] = fn()
    same_json(out["numpy"], out["tern"])
    return out["tern"]


@pytest.fixture(scope="module", params=["kvq4", "featured", "two_level", "int"])
def backend(request, int_backend, tmp_path_factory):
    if request.param == "int":
        return int_backend
    if request.param == "kvq4":
        return HybridRefBackend(make_ckpt(tmp_path_factory.mktemp("hyb"), [70, 32, 2, 2, 6, 4, 1, 16]))
    return HybridRefBackend(request.getfixturevalue(request.param))


def ids_of(b, n=14, seed=0):
    return [int(t) for t in np.random.default_rng(seed).integers(0, int(b.info["vocab"]), n)]


def test_tools(backend, monkeypatch):
    b = backend
    ids = ids_of(b)
    under(monkeypatch, lambda: I.trace(b, ids).summary(pieces))
    under(monkeypatch, lambda: [DLA.dla(b, I.trace(b, ids), p, pieces=pieces) for p in (0, 6, len(ids) - 1)])
    under(monkeypatch, lambda: DLA.dla(b, I.trace(b, ids), 5, target=ids[6], pieces=pieces))
    under(monkeypatch, lambda: A.graph(b, ids, None, pieces=pieces, max_nodes=40))
    under(monkeypatch, lambda: A.graph(b, ids, None, pos=7, target=ids[8], node_threshold=0.5, edge_threshold=0.7))
    under(monkeypatch, lambda: NG.neuron_graph(b, ids, pieces=pieces, max_nodes=40))
    under(monkeypatch, lambda: NG.neuron_graph(b, ids, pos=6, group="unit", max_nodes=30))
    under(monkeypatch, lambda: SK.sinks(I.trace(b, ids)))
    under(monkeypatch, lambda: NU.of_trace(I.trace(b, ids), b))
    ws = [ids_of(b, 16, s) for s in range(3)]
    under(monkeypatch, lambda: TL.collect(b, ws))
    for site in N.sites(b)[:2]:
        under(monkeypatch, lambda: N.build_site(b, ws, site, top_k=4))


def test_head_survey(backend, monkeypatch):
    b = backend
    ids = ids_of(b, 16, 5)
    path = P._path(b)
    for e in ("numpy", "tern"):
        m = HS.open_model(path, e)
        a = m.attention(ids)
        if e == "numpy":
            ref = a
        else:
            assert len(a) == len(ref) and all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, ref))
            assert m.ref is not None if isinstance(m, HS.HybridModel) else m.engine == "tern"


def test_head_survey_report(two_level, tmp_path, monkeypatch):  # noqa: F811
    np.random.default_rng(1).integers(0, 256, 3000).astype(np.uint16).tofile(tmp_path / "t.bin")
    under(monkeypatch, lambda: HS.survey(str(two_level), tmp_path / "t.bin", seqs=4, cal=2))
