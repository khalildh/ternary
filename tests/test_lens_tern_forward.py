"""The hookable forward of the integer hybrid in tern (lens/tern/hybrid_forward.tern, lens/tern_forward.py
TernHybridRef; docs/lens_tern.md) against its oracle lens/patching.py HybridRef, bit for bit: logits and every hook
site with no edits, want= subsets, start / x0, each edit op (set, add with saturation, scale with np.rint's rounding)
at several sites, batches, checkpoints with every feature HybridRef handles (KVQ levels, CQ, quantized queries, local
/ global windows, YaRN, the two-level head, per-head output gates with rope_glob's tables), compiled and interpreted."""

import threading

import numpy as np
import pytest

from lens import patching as P
from lens import tern_forward as TF
from tern import intref_head2 as H2
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.target import METAL
from test_hybrid_decode import ckpt, make_ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)

ROWS = np.array([[0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18],
                 [1, 9, 9, 30, 2, 64, 5, 5, 17, 0, 44, 8]])


@pytest.fixture(scope="module")
def compiled_ok():
    try:
        TF.build_binary()
    except (RuntimeError, OSError) as e:
        pytest.skip(f"cannot compile here: {e}")
    return True


def tern_ref(ck, how, request):
    if how == "compiled":
        request.getfixturevalue("compiled_ok")
    return TF.TernHybridRef(ck, compiled=how == "compiled", device="cpu")


def oracle(ck):
    cfg, par = HD.load_params(str(ck))
    return P.HybridRef(cfg, par)


def same(tr, ref, toks, edits=None, keep=(), record=False, **kw):
    """TernHybridRef == HybridRef on one forward: the logits and every recorded site."""
    pe = TF.to_patching(edits, *np.shape(toks), ref.dim, 2 * ref.cfg.F)
    lt, rt = tr.forward(toks, edits=edits, keep=keep, record=record, **kw)
    lr, rr = ref.forward(toks, edits=pe, keep=keep, record=record, **kw)
    assert lt.dtype == np.int64 and lt.shape == lr.shape
    assert np.array_equal(lt, lr)
    assert set(rt) == set(rr)
    for k in rr:
        assert rt[k].dtype == np.int64 and np.array_equal(rt[k], rr[k]), k
    return lt, rt


def hidden(ref):
    return tuple(f"{l}.hidden" for l in range(ref.n_layers))


EDITS = [
    {"site": "embed", "rows": [1], "pos": [2, 3], "op": "set", "values": [[7] * 32, [-5] * 32]},
    {"site": "0.heads", "pos": None, "cols": list(range(16, 32)), "op": "set", "values": 0},       # head 1 off
    {"site": "0.hidden", "cols": [1, 4, 7], "op": "scale", "alpha": 2.5, "clip": 127},              # rint: halves even
    {"site": "0.attn", "rows": [0], "pos": [-1], "op": "add", "values": np.arange(32) * 1000},
    {"site": "1.mid", "pos": [5], "cols": [3], "op": "scale", "alpha": -0.5},
    {"site": "1.hidden", "rows": None, "pos": list(range(4, 12)), "op": "set",
     "values": np.arange(12, dtype=np.int64) - 6},
    {"site": "0.resid", "pos": [6, 7], "cols": [0, 1, 2], "op": "add",                                # saturates
     "values": [2 ** 40, -(2 ** 40), 9]},
    {"site": "1.ffn", "op": "scale", "alpha": 0.75},
    {"site": "1.resid", "pos": [0], "op": "add", "values": 123},
]


@pytest.mark.parametrize("how", ["compiled", "interp"])
def test_no_edits_every_site(ckpt, how, request):  # noqa: F811
    if how == "interp" and request.node.callspec.id != "kvq4-interp":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    ref = oracle(ckpt)
    tr = tern_ref(ckpt, how, request)
    lg, rec = same(tr, ref, ROWS, record=True, keep=hidden(ref))
    assert len(rec) == 1 + 6 * ref.n_layers and rec["0.hidden"].shape == (2, 12, 2 * ref.cfg.F)
    cfg, par = HD.load_params(str(ckpt))
    assert np.array_equal(lg[0], HD.train_logits(cfg, par, ROWS[0]))     # (the training forward's logits)


@pytest.mark.parametrize("how", ["compiled", "interp"])
def test_edits(ckpt, how, request):  # noqa: F811
    if how == "interp" and request.node.callspec.id != "kvq4-interp":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    ref = oracle(ckpt)
    tr = tern_ref(ckpt, how, request)
    lg, rec = same(tr, ref, ROWS, EDITS, keep=hidden(ref) + ("0.resid", "1.mid"))
    base, _ = tr.forward(ROWS)
    assert not np.array_equal(lg, base)
    assert rec["0.resid"][0, 6, 0] == 2 ** 31 - 1 and rec["0.resid"][0, 6, 1] == -(2 ** 31 - 1)   # saturated


def test_ops_one_at_a_time(ckpt, compiled_ok):  # noqa: F811
    ref = oracle(ckpt)
    tr = TF.TernHybridRef(ckpt, compiled=True, device="cpu")
    for e in EDITS:
        same(tr, ref, ROWS, [e], keep=(e["site"],))


def test_want(ckpt, compiled_ok):  # noqa: F811
    ref = oracle(ckpt)
    tr = TF.TernHybridRef(ckpt, compiled=True, device="cpu")
    for want in ([11], [3, -1, 0, 3], list(range(12))):
        lg, _ = same(tr, ref, ROWS, EDITS[:4], want=want)
        assert lg.shape == (2, len(want), ref.vocab)


def test_start_x0(ckpt, compiled_ok):  # noqa: F811
    ref = oracle(ckpt)
    tr = TF.TernHybridRef(ckpt, compiled=True, device="cpu")
    full, rec = tr.forward(ROWS, record=True)
    for start in (1, ref.n_layers):
        x0 = rec[f"{start - 1}.resid"]
        lg, rt = same(tr, ref, ROWS, [e for e in EDITS if e["site"].startswith("1.")], start=start, x0=x0,
                      record=True, want=[-1])
        assert "embed" not in rt
    lg, _ = tr.forward(ROWS, start=1, x0=rec["0.resid"])
    assert np.array_equal(lg, full)                       # (the residual entering layer 1, unedited)


def test_head_none(ckpt, compiled_ok):  # noqa: F811
    tr = TF.TernHybridRef(ckpt, compiled=True, device="cpu")
    lg, rec = tr.forward(ROWS[:1], keep=("1.resid",), head=False)
    assert lg is None and rec["1.resid"].shape == (1, 12, tr.dim)


def test_from_patching(ckpt, compiled_ok):  # noqa: F811
    """lens/patching.py's tuple form (as ablate / patch_sweep make it) through from_patching."""
    ref = oracle(ckpt)
    tr = TF.TernHybridRef(ckpt, compiled=True, device="cpu")
    hd = ref.head_dim
    _, rec = ref.forward(ROWS, record=True)
    pe = {"0.heads": [(0, np.array([2, 5]), slice(hd, 2 * hd), np.zeros((2, hd), np.int64))],
          "1.resid": [(1, np.array([4]), slice(None), rec["1.resid"][0, 4:5])]}
    lt, _ = tr.forward(ROWS, edits=pe)
    lr, _ = ref.forward(ROWS, edits=pe)
    assert np.array_equal(lt, lr)
    with pytest.raises(ValueError):
        TF.from_patching({"0.ffn": [(0, slice(None), slice(None), lambda v: v)]})
    # an open-ended slice selects to the axis' end; a broadcast view of more than INLINE_MAX values (an .npy file)
    T, D = ROWS.shape[1], ref.dim
    pe = {"1.resid": [(slice(None), slice(3, None), slice(None),
                       np.broadcast_to(rec["1.resid"][0, 2], (T - 3, D)))]}
    assert (T - 3) * D > TF.INLINE_MAX
    lt, _ = tr.forward(ROWS, edits=pe)
    lr, _ = ref.forward(ROWS, edits=pe)
    assert np.array_equal(lt, lr)
    assert TF.from_patching(pe, *ROWS.shape, D, 2 * ref.cfg.F)[0]["pos"] == list(range(3, T))
    with pytest.raises(ValueError):                       # a slice with no size to resolve it against
        TF.from_patching(pe)


# ------------------------------------------------------------------ checkpoint features

@pytest.fixture(scope="module")
def featured(tmp_path_factory):
    """KVQ 4, CQ 45, quantized queries (qlevels.npy 4), local heads with a sink (window.npy) and YaRN (rope.npy: a
    model trained on 8 positions run at 16), a base width D0 = 24 (a grown model's norms and cube)."""
    d = make_ckpt(tmp_path_factory.mktemp("feat"), [70, 32, 2, 2, 6, 4, 1, 16, 45, 0, 24])
    np.save(d.parent / "qlevels.npy", np.array([4], np.int64))
    np.save(d / "window.npy", np.array([1, 3, 0, 0, 4], np.int64))
    np.save(d.parent / "rope.npy", np.array([8, 16], np.int64))
    return d


@pytest.fixture(scope="module")
def lfm3(tmp_path_factory):
    """Per-head output gates (cfg.npy's 14th entry, random gates), local heads with a sink and global heads whose
    RoPE is rope_glob=partial over base 10^6 (rope_glob.npy), as docs/integer_hybrid.md's LFM3 options."""
    cfgv = [70, 32, 2, 2, 6, 4, 1, 16, 127, 0, 32, 0, 0, 1]
    d = make_ckpt(tmp_path_factory.mktemp("lfm3"), cfgv)
    rng = np.random.default_rng(5)
    for l in range(2):
        np.save(d / f"{l}.g.npy", rng.integers(-32512, 32513, (2, 32)).astype(np.int16))
    np.save(d / "window.npy", np.array([1, 3, 0, 0, 4], np.int64))
    np.save(d.parent / "rope_glob.npy", np.array([1, 1000000], np.int64))
    return d


@pytest.fixture(scope="module")
def two_level(tmp_path_factory):
    """A two-level head (tests/test_head2_decode.py's v256g16 checkpoint): 16 groups of 16 tokens."""
    run = tmp_path_factory.mktemp("h2")
    V, NG, D, NL, F = 256, 16, 32, 2, 6
    cfgv = [V, D, NL, 2, F, 1, 1, 16, 127, 0, D, NG]
    rng = np.random.default_rng(V + NG)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    par["grp"] = rng.integers(-32512, 32513, (NG, D))
    par["grp.e"] = par["E.e"][:NG] * 2
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    np.save(d / "groups.npy", groups)
    return d


@pytest.mark.parametrize("how", ["compiled", "interp"])
@pytest.mark.parametrize("which", ["featured", "two_level", "lfm3"])
def test_features(which, how, request):
    ck = request.getfixturevalue(which)
    ref = oracle(ck)
    if which == "featured":
        assert ref.qlevels == 4 and ref.cfg.window is not None and ref.cfg.yarn == (16, 8) and ref.cfg.CQ == 45 and ref.cfg.D0 == 24
    elif which == "lfm3":
        assert ref.cfg.GATE == 1 and ref.cfg.rope_glob == (1, 1000000) and ref.cfg.window is not None
    else:
        assert ref.cfg.NG == 16
    tr = tern_ref(ck, how, request)
    toks = ROWS % ref.vocab
    same(tr, ref, toks, record=True, keep=hidden(ref))
    same(tr, ref, toks, EDITS, keep=("1.hidden",), want=[0, -1])
    if which == "two_level":                              # log p(v): a distribution
        lg, _ = tr.forward(toks[:1], want=[-1])
        assert abs(np.exp(lg[0, 0] / 65536.0).sum() - 1) < 1e-3


def test_one_shot_and_errors(ckpt, compiled_ok):  # noqa: F811
    """The command line (a process per forward) gives the server's integers; a bad request stops the server with the
    program's error, and the next forward starts another."""
    tr = TF.TernHybridRef(ckpt, compiled=True, device="cpu")
    one = TF.TernHybridRef(ckpt, compiled=True, persistent=False, device="cpu")
    a, ra = tr.forward(ROWS, EDITS, keep=("1.hidden",))
    b, rb = one.forward(ROWS, EDITS, keep=("1.hidden",))
    assert np.array_equal(a, b) and np.array_equal(ra["1.hidden"], rb["1.hidden"])
    with pytest.raises(RuntimeError, match="out of"):
        tr.forward(ROWS, [{"site": "0.attn", "pos": [12], "op": "set", "values": 0}])
    with pytest.raises(RuntimeError, match="no site 2.resid"):
        tr.forward(ROWS, keep=("2.resid",))
    c, _ = tr.forward(ROWS, EDITS)
    assert np.array_equal(a, c)
    tr.close()
    th = threading.Thread(target=tr.forward, args=(ROWS,))   # a server started by a thread that then ends
    th.start()
    th.join()
    c, _ = tr.forward(ROWS, EDITS)
    assert np.array_equal(a, c)
    tr.close()


# ------------------------------------------------------------------ the GPU path (device=gpu)
#
# The trainer's gpu kernels layer by layer, the hooks between GPU batches. Here in the interpreter's simulation of the
# kernels (it checks races, divergent barriers and inexact matrix sums); on the Mac also compiled, on Metal. Every
# forward is compared with HybridRef and with the CPU path, bit for bit.

def gpu_edits(ref):
    """EDITS with the codes kept inside the GPU's formats (|c8| <= 45 where the cube reads the pair code in one pass,
    CQ <= 45), so that they run on the GPU."""
    lim = 45 if ref.cfg.CQ <= 45 else 127
    return [dict(e, clip=lim) if e["site"].endswith(".hidden") and e["op"] == "scale" else e for e in EDITS]


def gpu_vs_cpu(ck, compiled, gpu_attn="auto"):
    ref = oracle(ck)
    cpu = TF.TernHybridRef(ck, device="cpu")                  # (compiled where it builds, else interpreted)
    gpu = TF.TernHybridRef(ck, compiled=compiled, device="gpu", gpu_attn=gpu_attn)
    toks = ROWS % ref.vocab
    ed = gpu_edits(ref)
    x0 = ref.forward(toks, record=True)[1]["0.resid"]
    runs = [dict(record=True, keep=hidden(ref)),                                   # every site, no edits
            dict(edits=ed, keep=hidden(ref) + ("0.heads", "0.attn", "1.ffn", "1.resid")),   # each op, every kind of site
            dict(edits=ed[:4], want=[0, -1, 5]),
            dict(edits=[e for e in ed if e["site"].startswith("1.")], start=1, x0=x0, want=[-1], record=True)]
    for kw in runs:
        lg, rec = same(gpu, ref, toks, **kw)
        assert gpu.ran_on == "gpu", kw
        lc, rc = cpu.forward(toks, **kw)
        assert np.array_equal(lg, lc) and set(rec) == set(rc) and all(np.array_equal(rec[k], rc[k]) for k in rc)
    # an edit past the GPU's formats runs the request on the CPU path (the same integers as ever)
    for e in ({"site": "1.mid", "pos": [3], "cols": [0], "op": "set", "values": 2 ** 40},
              {"site": "0.hidden", "pos": [2], "cols": [0], "op": "set", "values": 200}):
        same(gpu, ref, toks, [e], keep=("1.resid",))
        assert gpu.ran_on == "cpu", e
    gpu.close()
    cpu.close()


def test_gpu_sim(ckpt):  # noqa: F811
    gpu_vs_cpu(ckpt, False)


@pytest.mark.parametrize("attn", ["stored", "recompute"])
@pytest.mark.parametrize("which", ["featured", "two_level", "lfm3"])
def test_gpu_sim_features(which, attn, request):
    gpu_vs_cpu(request.getfixturevalue(which), False, attn)


needs_metal = pytest.mark.skipif(not METAL, reason="needs Metal (Apple Silicon): compiled GPU kernels")


@needs_metal
@pytest.mark.parametrize("attn", ["stored", "recompute"])
def test_gpu_metal(ckpt, attn, compiled_ok):  # noqa: F811
    gpu_vs_cpu(ckpt, True, attn)


@needs_metal
@pytest.mark.parametrize("attn", ["stored", "recompute"])
@pytest.mark.parametrize("which", ["featured", "two_level"])
def test_gpu_metal_features(which, attn, request, compiled_ok):
    gpu_vs_cpu(request.getfixturevalue(which), True, attn)


