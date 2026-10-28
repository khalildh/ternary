"""The lens's tools on either engine (lens/patching.py reference: LENS_ENGINE=numpy|tern, docs/lens_tern.md "Engines in
the tools"): each tool's result under the tern forward equals its result under the numpy reference exactly, on tiny
checkpoints: patching (ablate, sweep, Patchscopes), steering extraction, explanation scores with ablations and scans,
weak ablation (numpy under both: its hook can't be a declarative edit), and the agentic-units experiment's forwards
(scripts/research_agentic/units.py: scale and add edits, starts mid-way, the two-level head's fast scores). Also the
engine's selection: the default, the environment, the backend's attribute, the argument, one cached reference (and one
tern server) per engine."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from test_chat import tiny_tokenizer
from test_explain import STORY, hybrid_ckpt
from test_hybrid_decode import SMALL, ckpt, make_ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)
from test_int_forward import random_float_model
from test_lens_tern_forward import featured, two_level  # noqa: F401 - checkpoints (fixtures)

from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat
from lens import explain as X
from lens import patching as P
from lens import steer as S
from lens import tern_forward as TF
from lens import weak as W
from tern import intref as R

ROOT = Path(__file__).resolve().parents[1]
CLEAN = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4]
CORRUPT = [0, 5, 9, 3, 7, 2, 1, 30, 18, 4]
INT_TERN = hasattr(TF, "TernIntRef")          # the integer transformer's tern forward (once it exists)


def plain(x):
    """A result as comparable data: timings dropped, arrays as lists (NaN compares equal through JSON)."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k != "ms"}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def same(a, b):
    assert json.dumps(plain(a), sort_keys=True) == json.dumps(plain(b), sort_keys=True)


def engine_expected(backend):
    import os
    e = os.environ["LENS_ENGINE"]
    return "numpy" if isinstance(backend, RefBackend) and not INT_TERN else e


def under(monkeypatch, fn):
    """fn() under LENS_ENGINE=numpy and =tern: the two results, equal."""
    out = {}
    for e in ("numpy", "tern"):
        monkeypatch.setenv("LENS_ENGINE", e)
        out[e] = fn()
    same(out["numpy"], out["tern"])
    return out["tern"]


@pytest.fixture(scope="module", autouse=True)
def stop_servers():
    """The tern servers the tests started, stopped at the end (not by a finalizer at the worker's exit)."""
    yield
    TF._close_all()


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("eng") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37, layers=3)))
    return RefBackend(path)


SMALLS = {"kvq1": (1, 70, 127), "kvq4": (4, 70, 127), "cq45_v9000": (4, 9000, 45)}     # tests/test_hybrid_decode.py's


@pytest.fixture(scope="module", params=list(SMALLS) + ["featured", "two_level", "int"])
def backend(request, int_backend, tmp_path_factory):
    if request.param == "int":
        return int_backend
    if request.param in ("featured", "two_level"):
        return HybridRefBackend(request.getfixturevalue(request.param))
    kvq, V, cq = SMALLS[request.param]
    cfgv = [V] + SMALL[1:5] + [kvq] + SMALL[6:] + ([cq] if cq != 127 else [])
    return HybridRefBackend(make_ckpt(tmp_path_factory.mktemp("hyb"), cfgv))


# ------------------------------------------------------------------ selection

def test_engine_selection(ckpt, int_backend, monkeypatch):  # noqa: F811
    monkeypatch.delenv("LENS_ENGINE", raising=False)
    b = HybridRefBackend(ckpt)
    t = P.reference(b)
    assert isinstance(t, TF.TernHybridRef) and t.engine == "tern"         # the default (auto): tern
    assert P.reference(b, "tern") is t and P.reference(b) is t             # one per engine, kept
    n = P.reference(b, "numpy")
    assert isinstance(n, P.HybridRef) and n.engine == "numpy" and P.reference(b, "numpy") is n
    monkeypatch.setenv("LENS_ENGINE", "numpy")
    assert P.reference(b) is n
    b.lens_engine = "tern"                                                 # the backend's choice over the env
    assert P.reference(b) is t
    assert P.reference(b, "numpy") is n                                    # the argument over both
    del b.lens_engine
    monkeypatch.setenv("LENS_ENGINE", "bogus")
    with pytest.raises(ValueError, match="engine"):
        P.reference(b)
    monkeypatch.setenv("LENS_ENGINE", "tern")
    i = P.reference(int_backend)
    assert i.engine == ("tern" if INT_TERN else "numpy")                   # numpy until TernIntRef exists
    assert isinstance(W.reference(b), W.HybridRefH)                        # weak ablation: numpy always
    # one server for every forward, stopped by close_references (a later forward starts another)
    t.forward(np.array([CLEAN]))
    proc = t._proc
    t.forward(np.array([CORRUPT]), want=[-1])
    assert t._proc is proc and proc.poll() is None
    P.close_references(b)
    assert t._proc is None and proc.poll() is not None
    lg, _ = t.forward(np.array([CLEAN]), want=[-1])
    assert np.array_equal(lg, n.forward(np.array([CLEAN]), want=[-1])[0])
    P.close_references(b)


# ------------------------------------------------------------------ patching

def test_patching(backend, monkeypatch):
    V = P.reference(backend, "numpy").vocab
    clean, corrupt = [t % V for t in CLEAN], [t % V for t in CORRUPT]
    nl = P.reference(backend, "numpy").n_layers

    def tools():
        assert P.reference(backend).engine == engine_expected(backend)
        return [P.ablate(backend, clean, f"{nl - 1}.ffn", positions=[4], pos=4),
                P.ablate(backend, clean, "0.head.1", mode="mean"),
                P.ablate(backend, clean, "1.attn", positions=[2, 5, 7]),
                P.ablate(backend, clean, "0.resid", mode="mean", pos=-2),
                P.patch_sweep(backend, clean, corrupt),
                P.patchscope(backend, clean, 0, -1, corrupt[:8], 6, target_layer=1, n=3),
                P.patchscope(backend, clean, -1, 2, corrupt[:8], 6, n=2)]
    out = under(monkeypatch, tools)
    assert out[4]["forwards"] > 2 and out[0]["changed"]


# ------------------------------------------------------------------ steering

@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    return tiny_tokenizer(tmp_path_factory.mktemp("tok") / "tok.json")


@pytest.fixture(scope="module")
def hyb_tok(tok, tmp_path_factory):
    """A hybrid checkpoint with the tokenizer's vocabulary (tests/test_explain.py's)."""
    return hybrid_ckpt(tmp_path_factory.mktemp("hybtok") / "run", tok.vocab)


def test_steering_extraction(backend, monkeypatch):
    V = P.reference(backend, "numpy").vocab
    a = [[t % V for t in CLEAN], [t % V for t in CLEAN[:6]]]
    b = [[t % V for t in CORRUPT], [t % V for t in CORRUPT[3:]]]

    def vectors():
        ref = P.reference(backend)
        return [S.contrast(ref, a, b, layer) + S.contrast(ref, a, b, layer, at="last")
                for layer in range(ref.n_layers)] + [S.residuals(ref, a[0], 0)]
    under(monkeypatch, vectors)


def test_steering_extract_files(hyb_tok, tok, monkeypatch):
    backend = HybridRefBackend(hyb_tok)
    tok256 = tok
    qs = ["the cat sat", "a little cat played"]

    def extract():
        v = S.extract(backend, tok256, "cats", ["the cat liked to play", "a little cat"], ["the sun", "time"])
        w = S.extract_last(backend, tok256, "kind", "Be kind.", "Be rude.", qs, layer=0)
        c = S.calibration_norm(P.reference(backend), tok256, 1)
        return [v.layer, v.unit, v.norm, w.layer, w.unit, w.norm, c]
    under(monkeypatch, extract)


# ------------------------------------------------------------------ explanations

@pytest.fixture(params=["hybrid", "int"])
def chat(request, tok, tmp_path):
    if request.param == "hybrid":
        b = HybridRefBackend(request.getfixturevalue("hyb_tok"))
    else:
        np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
        b = RefBackend(tmp_path / "m.npz")
    (tmp_path / "story.txt").write_text(STORY * 12)
    c = Chat(b, tok)
    c.story = str(tmp_path / "story.txt")
    return c, request.param


def test_explain(chat, monkeypatch):
    c, kind = chat
    unit, other, later = (("codes.1.x2", "codes.0.y1", "codes.1.y0") if kind == "hybrid" else
                          ("mlp.1.5", "mlp.0.3", "mlp.1.6"))
    texts = ["the cat sat in the sun", "a dog", "Once upon a time there was a little cat."]

    def explain():
        ex = X.configure(c, text=c.story, windows=10, length=24)      # a new explainer: its scan on this engine
        sc = ex.scan(None, X.parse_unit(unit)[0])
        return [ex.score(None, unit, "+", texts), ex.score(None, unit, "-", texts, ablate=[other, later]),
                ex.score(None, unit, "+", texts, ablate=[unit]), ex.scan_api(None, unit, "+", k=4),
                {f"{k}": v for k, v in sc.top_.items()}]
    under(monkeypatch, explain)


# ------------------------------------------------------------------ weak ablation (numpy under both)

def test_weak(backend, monkeypatch):
    V = P.reference(backend, "numpy").vocab

    def weak():
        assert isinstance(W.reference(backend), (W.HybridRefH, W.IntRefH))
        return W.weak_ablation(backend, [t % V for t in CLEAN], p=50, ps=(25, 75))
    under(monkeypatch, weak)


# ------------------------------------------------------------------ the agentic units experiment

def units_module():
    spec = importlib.util.spec_from_file_location("agentic_units", ROOT / "scripts" / "research_agentic" / "units.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("fast", [True, False], ids=["fast_head", "full_head"])
def test_agentic_units(two_level, fast):  # noqa: F811
    U = units_module()
    tiny_tokenizer(two_level.parent / "tokenizer.json", vocab=256)
    ms = {e: U.Model(str(two_level), fast=fast, engine=e) for e in ("numpy", "tern")}
    assert ms["tern"].tern and not ms["numpy"].tern and ms["tern"].fast == fast
    it = {"prompt": [3, 17, 200, 9, 41], "cands": [[5, 6], [77, 8], [120, 2]]}
    vec = S.make_vector("v", 1, np.linspace(-1, 1, 32), 3e5)
    big = S.make_vector("big", 0, np.ones(32), 1e12)             # saturates at +-(2^31 - 1)
    hid = tuple(f"{l}.hidden" for l in range(2))

    def run(m):
        out = [m.margin(it, keep=hid + ("embed", "0.resid"))]
        x0 = out[0][1]["0.resid"]
        for edits in (U.unit_edits([(0, 3), (1, 7), (1, 9)], 2.0), U.unit_edits([(1, 4)], 3.0),
                      U.steer_edits(vec, 15), U.steer_edits(big, 100)):
            out.append(m.margin(it, edits=edits))
            out.append(m.loss("the cat", edits))
        out.append(m.margin(it, edits=U.unit_edits([(1, 2)], 2.0), start=1, x0=x0))
        if fast:
            out.append(m.check_fast(it))
        return out
    same(run(ms["numpy"]), run(ms["tern"]))
