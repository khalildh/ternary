"""The hookable forward of the integer transformer in tern (lens/tern/int_forward.tern, lens/tern_forward.py
TernIntRef; docs/lens_tern.md "The integer transformer") against its oracle lens/patching.py IntRef, bit for bit:
logits and every hook site with no edits, want= subsets, start / x0, each edit op (set, add saturating to the model's
-2^31 .. 2^31 - 1, scale with np.rint's rounding) at several sites, values past int32 flowing on, batches, the
constructors (a path, a backend, a model in memory), the command line, compiled and interpreted."""

import numpy as np
import pytest

from chat.engine import RefBackend
from lens import patching as P
from lens import tern_forward as TF
from tern import intref as R
from test_int_forward import random_float_model

ROWS = np.array([[0, 5, 9, 3, 7, 7, 1, 30, 12, 4, 36, 2],
                 [1, 9, 9, 30, 2, 33, 5, 5, 17, 0, 14, 8]])
HOWS = ["compiled", "interpreted"]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("lens_tern_int") / "m.npz"
    z = R.quantize_model(random_float_model(4, vocab=37, layers=3))
    np.savez(path, **z)
    return path, P.IntRef(R.IntModel(z), 1024)


@pytest.fixture(scope="module")
def compiled_ok():
    try:
        TF.build_binary(TF.INT_PROGRAM, TF.INT_SOURCES)
    except (RuntimeError, OSError) as e:
        pytest.skip(f"cannot compile here: {e}")
    return True


_REFS = {}


@pytest.fixture(params=HOWS)
def pair(request, model):
    """(TernIntRef, IntRef): one server per way of running, kept for the module."""
    if request.param == "compiled":
        request.getfixturevalue("compiled_ok")
    key = (str(model[0]), request.param)
    if key not in _REFS:
        _REFS[key] = TF.TernIntRef(model[0], compiled=request.param == "compiled")
    yield _REFS[key], model[1]


def teardown_module():
    for r in _REFS.values():
        r.close()


def same(tr, ref, toks, edits=None, keep=(), record=False, **kw):
    """TernIntRef == IntRef on one forward: the logits and every recorded site."""
    pe = TF.to_patching(edits, *np.shape(toks), ref.dim, tr.ffn, add_lo=TF.I32MIN)
    lt, rt = tr.forward(toks, edits=edits, keep=keep, record=record, **kw)
    lr, rr = ref.forward(toks, edits=pe, keep=keep, record=record, **kw)
    assert lt.dtype == np.int64 and lt.shape == lr.shape
    assert np.array_equal(lt, lr)
    assert set(rt) == set(rr)
    for k in rr:
        assert rt[k].dtype == np.int64 and np.array_equal(rt[k], rr[k]), k
    return lt, rt


def test_attributes(model):
    tr = TF.TernIntRef(model[0], compiled=False)
    ref = model[1]
    for a in ("kind", "n_layers", "n_heads", "dim", "head_dim", "vocab", "max_len"):
        assert getattr(tr, a) == getattr(ref, a), a
    assert tr.ffn == 96 and tr.hidden_width == 96
    assert tr.M.n_layers == ref.M.n_layers and np.array_equal(tr.M["layers.0.down.codes"], ref.M["layers.0.down.codes"])


def test_every_site_no_edits(pair):
    tr, ref = pair
    keep = tuple(f"{l}.hidden" for l in range(ref.n_layers))
    _, rec = same(tr, ref, ROWS, record=True, keep=keep)
    assert len(rec) == 1 + 6 * ref.n_layers and rec["0.hidden"].shape == (2, ROWS.shape[1], 96)
    same(tr, ref, ROWS[:1])                                    # B = 1, no record


def test_want_start_x0(pair):
    tr, ref = pair
    same(tr, ref, ROWS, want=[-1])
    same(tr, ref, ROWS, want=[0, 3, -2, 3])
    _, rec = ref.forward(ROWS, record=True)
    for l in (1, 2, 3):
        x0 = rec["embed"] if l == 0 else rec[f"{l - 1}.resid"]
        same(tr, ref, ROWS, start=l, x0=x0, want=[2, -1], record=True)
    lt, rt = tr.forward(ROWS, head=False, keep=("1.mid",))
    assert lt is None and set(rt) == {"1.mid"}


EDITS = [
    # one head zeroed at every position (set), a scale of hidden units that saturates (clip 127) and rounds half to
    # even (alpha 0.5), a residual add past both int32 bounds (the model's iadd: -2^31 .. 2^31 - 1)
    [{"site": "1.heads", "rows": None, "pos": None, "cols": list(range(16, 32)), "op": "set", "values": 0}],
    [{"site": "0.hidden", "rows": [1], "pos": [2, 3, -1], "cols": [0, 5, 17], "op": "scale", "alpha": 2.0,
      "clip": 127},
     {"site": "2.hidden", "op": "scale", "alpha": 0.5}],
    [{"site": "1.resid", "rows": [0], "pos": [4, 5], "cols": [0, 1, 2], "op": "add",
      "values": [[1 << 33, -(1 << 33), 7], [3, -(1 << 40), 1 << 40]]},
     {"site": "0.mid", "pos": [-3], "op": "add", "values": -(1 << 31) + 5}],
    # set / add / scale on embed, attn, ffn; a residual set past int32 (the next norm reads it as it is), from a
    # values_file (more than 64 values)
    [{"site": "embed", "pos": [0], "op": "scale", "alpha": -1.5},
     {"site": "0.attn", "rows": [0, 1], "pos": [1, 2], "cols": [3], "op": "add", "values": [[[100000]], [[-7]]]},
     {"site": "2.ffn", "op": "set", "values": 0},
     {"site": "0.resid", "rows": [0], "op": "set",
      "values": np.arange(ROWS.shape[1] * 64).reshape(1, ROWS.shape[1], 64) * 9_000_001 - (1 << 31)}],
    [{"site": "2.mid", "pos": [6], "cols": [9], "op": "set", "values": 1 << 45}],
]


@pytest.mark.parametrize("k", range(len(EDITS)))
def test_edits(pair, k):
    tr, ref = pair
    keep = tuple(f"{l}.hidden" for l in range(ref.n_layers))
    lt, _ = same(tr, ref, ROWS, edits=EDITS[k], record=True, keep=keep)
    clean, _ = ref.forward(ROWS)
    assert not np.array_equal(lt, clean)


def test_add_saturates_to_the_models_bounds(pair):
    tr, ref = pair
    e = [{"site": "0.resid", "rows": [0], "pos": [0], "cols": [0, 1], "op": "add", "values": [1 << 40, -(1 << 40)]}]
    _, rec = same(tr, ref, ROWS, edits=e, keep=("0.resid",))
    assert rec["0.resid"][0, 0, :2].tolist() == [(1 << 31) - 1, -(1 << 31)]


def test_backend_memory_and_command_line(model):
    path, ref = model
    b = RefBackend(path)
    tb = TF.TernIntRef(b, compiled=False, persistent=False)        # a backend; a process per forward
    assert tb.max_len == b.info["max_len"]
    same(tb, ref, ROWS[:1], edits=EDITS[0], want=[-1])
    tm = TF.TernIntRef(R.IntModel(dict(np.load(path))), compiled=False, persistent=False)   # in memory
    same(tm, ref, ROWS[1:], record=True)
    with pytest.raises(RuntimeError, match="no site"):
        tb.forward(ROWS[:1], edits=[{"site": "9.resid", "op": "set", "values": 0}])


def test_bad_request_restarts_the_server(model):
    tr = TF.TernIntRef(model[0], compiled=False)
    try:
        with pytest.raises(RuntimeError, match="out of"):
            tr.forward(ROWS, edits=[{"site": "0.ffn", "pos": [99], "op": "set", "values": 0}])
        same(tr, model[1], ROWS[:1], want=[0])
    finally:
        tr.close()
