"""Activation steering (lens/steer.py, docs/steering.md): the reference decoders' steering is exactly an edit of the
residual after the layer from the start position on (the hookable forward of lens/patching.py), for the integer
transformer and the integer hybrid; Modulo's controller rules (decay, first turn, cooldown, limits, clamping, expiry),
tool-call parsing and the degeneration detector; extraction and the vector files; the chat server's API and steered
generation (the steering event, the degeneration fallback)."""

import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from chat.engine import HybridRefBackend, RefBackend, steering_backend
from chat.sampling import Params
from chat.server import Chat, serve
from lens import patching as P
from lens import steer as S
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build
from ternary.paths import ROOT
from test_chat import post, sse, tiny_tokenizer
from test_hybrid_decode import ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)
from test_int_forward import random_float_model

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4]


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("st") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37, layers=3)))
    return RefBackend(path)


def check_steer_is_an_edit(b, dec):
    """Decoder.steer on from position s at layer l = the forward with the residual after l replaced, at positions >= s,
    by the clean residual plus the vector (saturated): layers <= l don't see the steering, so their residual is the
    clean one."""
    ref = P.reference(b)
    T = len(IDS)
    _, rec = ref.forward(np.array([IDS]), record=True)
    rng = np.random.default_rng(1)
    for l, s in ((0, 0), (ref.n_layers // 2, 4), (ref.n_layers - 1, T - 1)):
        resid = rec[f"{l}.resid"][0]
        v = rng.integers(-3, 4, ref.dim) * int(np.abs(resid).mean() + 1)
        if ref.kind == "hybrid":
            want_r = IH.clampc(resid[s:] + v, IH.I32MAX)
        else:
            want_r = R.iadd(resid[s:], v)
        want, _ = ref.forward(np.array([IDS]), edits={f"{l}.resid": [(0, list(range(s, T)), slice(None), want_r)]})
        d = dec()
        got = []
        for i, t in enumerate(IDS):
            if i == s:
                d.steer = {l: v}
            got.append(np.asarray(d.step(int(t) if ref.kind == "int" else [t])).reshape(-1))
        assert np.array_equal(np.stack(got), want[0]), (l, s)
        assert not np.array_equal(want[0][s:], ref.forward(np.array([IDS]))[0][0][s:])


def test_steer_is_an_edit_int(int_backend):
    check_steer_is_an_edit(int_backend, lambda: R.Decoder(int_backend.M))


def test_steer_is_an_edit_hybrid(ckpt):  # noqa: F811
    b = HybridRefBackend(ckpt)
    check_steer_is_an_edit(b, lambda: HD.Decoder(b.cfg, b.par))


def test_backend_steering(int_backend, ckpt):  # noqa: F811
    for b in (int_backend, HybridRefBackend(ckpt)):
        assert steering_backend(b) is b
        p = Params(max_new=12, temp=0.0, stop=())
        ids = IDS[:6]
        plain = [e["id"] for e in b.generate(ids, p) if e["type"] == "token"]
        zero = {1: np.zeros(P.reference(b).dim, np.int64)}
        assert [e["id"] for e in b.generate(ids, p, steer=(zero, 5)) if e["type"] == "token"] == plain
        big = {0: np.full(P.reference(b).dim, 1 << 20, np.int64)}
        assert [e["id"] for e in b.generate(ids, p, steer=(big, 5)) if e["type"] == "token"] != plain


# ------------------------------------------------------------------ the tern hybrid decoder (steer= start=)
#
# examples/hybrid_int_gen.tern steer=FILE start=K (examples/hybrid_int_decode.tern set_steer) against HybridRefBackend
# (the numpy reference, the oracle): the same tokens, greedy and sampled, for several layers, starts and strengths, a
# prompt of 6 tokens (prefill positions before and after the start). Compiled on the CPU (any host that runs compiled
# code; on Metal also the GPU's matrix-vector step, batched prefill and GEMM step), and in the interpreter: the CPU's
# tensor code and the simulation of the GPU's kernels (steer_add in mv_step / pf_rows, and in gpu_step at 33 rows).

GEN = ROOT / "examples" / "hybrid_int_gen.tern"
INTERP = [sys.executable, "-m", "tern", str(GEN)]
SPROMPT = [0, 5, 69, 12, 12, 40]
# (layers, start, strength in units of the residual's mean |x|, temp, top_k, seed)
CASES = [((0,), 3, 3, "1.5", 10, 5), ((0, 1), 0, 2, "0", 0, 0), ((1,), 5, -4, "3.0", 0, 9)]


@pytest.fixture(scope="module")
def gen_exe(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("compiled programs don't run here")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(GEN.read_text(), str(out), str(GEN))
    return out


@pytest.fixture(scope="module", params=[(256, 16), (1024, 512)], ids=["v256g16", "g512"])
def ckpt2(tmp_path_factory, request):
    """A two-level head's checkpoint, as tests/test_head2_decode.py's fixture (groups of 16 tokens; 512 groups of 2)."""
    from tern import intref_head2 as H2
    run = tmp_path_factory.mktemp("h2")
    V, NG = request.param
    cfgv = [V, 32, 2, 2, 6, 1, 1, 16, 127, 0, 32, NG]
    D, NL, F = 32, 2, 6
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


def steer_of(b, layers, k, seed=0):
    """{layer: (D,) int64}: random directions of k times the residual's mean |x| at each layer."""
    ref = P.reference(b)
    _, rec = ref.forward(np.array([SPROMPT]), record=True)
    rng = np.random.default_rng(seed + 17 * len(layers))
    return {l: rng.integers(-2, 3, ref.dim) * int(k * (np.abs(rec[f"{l}.resid"][0]).mean() + 1)) for l in layers}


def steer_file(tmp_path, b, steer, tag):
    """The (NL, D) int64 file of hybrid_int_gen's steer= (zero rows: layers not steered)."""
    V = np.zeros((b.cfg.NL, b.cfg.D), np.int64)
    for l, v in steer.items():
        V[l] = v
    f = tmp_path / f"steer_{tag}.npy"
    np.save(f, V)
    return f


def ref_ids(b, steer, start, temp, top_k, seed, n=8, prompt=SPROMPT):
    p = Params(max_new=n, temp=float(temp), top_k=top_k, seed=seed, stop=())
    return [e["id"] for e in b.generate(prompt, p, steer=None if steer is None else (steer, start))
            if e["type"] == "token"]


def ref_ids_rows(b, steer, start, temp, top_k, seed, rows, n=8, prompt=SPROMPT):
    """Row 0's tokens of a rows-row decode by the reference: a two-level head draws row 0's group with the PRNG's
    element 0 and its token with element rows (tern/intref_head2.py sample), so these differ from the one-row
    reference's (ref_ids, element 1) when temp > 0; a flat head's are ref_ids'."""
    if getattr(b.cfg, "groups", None) is None:
        return ref_ids(b, steer, start, temp, top_k, seed, n, prompt)
    from chat.engine import steer_at
    from tern import intref_head2 as H2
    members = H2.check_groups(b.cfg.groups, b.cfg.V)[2]
    dec = HD.Decoder(b.cfg, b.par, thr=b.thr, qlevels=b.qlevels, window=b.window)
    tq = HD.q16(f"{float(temp):.6f}")
    st = None if steer is None else (steer, start)
    for i, t in enumerate(prompt):
        steer_at(dec, st, i)
        logits = dec.step([t])[0]
    out = []
    while len(out) < n:
        out.append(H2.sample(dec.gl[0], lambda g: logits[members[g]], members, tq, top_k, seed, dec.pos, 0, rows))
        if len(out) < n:
            logits = dec.step([out[-1]])[0]
    return out


def tern_ids(cmd, ck, f, start, temp, top_k, seed, dev, n=8, extra=()):
    """Row 0's new ids from hybrid_int_gen with steer=f start=start (f None: unsteered)."""
    st = [] if f is None else [f"steer={f}", f"start={start}"]
    r = subprocess.run([*cmd, str(ck), "ids=" + ",".join(map(str, SPROMPT)), f"n={n}", f"temp={temp}", f"topk={top_k}",
                        f"seed={seed}", "stop=-1", "out=ids", *st, *extra], capture_output=True, text=True,
                       timeout=900, cwd=ROOT, env=dict(os.environ, TERN_DEVICE=dev))
    assert r.returncode == 0, r.stderr[-3000:]
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("[0] "))
    return [int(t) for t in line[4:].split(",") if t]


def test_tern_decoder_steers_compiled(ckpt, gen_exe, tmp_path):  # noqa: F811
    check_compiled(ckpt, gen_exe, tmp_path)


def test_tern_decoder_steers_compiled_two_level(ckpt2, gen_exe, tmp_path):
    check_compiled(ckpt2, gen_exe, tmp_path)


def test_tern_decoder_steers_interpreted(ckpt, tmp_path):  # noqa: F811
    check_interpreted(ckpt, tmp_path)


def test_tern_decoder_steers_interpreted_two_level(ckpt2, tmp_path):
    check_interpreted(ckpt2, tmp_path)


def check_compiled(any_ckpt, gen_exe, tmp_path):
    """Compiled: the steered tokens are the reference's in every case (the CPU; with Metal also the GPU's paths: the
    matrix-vector step after the batched prefill or step by step, and the GEMM step at 33 rows), and steering changes
    them."""
    b = HybridRefBackend(any_ckpt)
    changed = 0
    devs = [("cpu", ())]
    if target.METAL:
        devs += [("gpu", ()), ("gpu", ("prefill=0",)), ("gpu", ("rows=33",))]
    for i, (layers, start, k, temp, top_k, seed) in enumerate(CASES):
        steer = steer_of(b, layers, k, i)
        f = steer_file(tmp_path, b, steer, i)
        want = ref_ids(b, steer, start, temp, top_k, seed)
        changed += want != ref_ids(b, None, 0, temp, top_k, seed)
        for dev, extra in devs:
            got = tern_ids([str(gen_exe)], any_ckpt, f, start, temp, top_k, seed, dev, extra=extra)
            w = ref_ids_rows(b, steer, start, temp, top_k, seed, 33) if extra == ("rows=33",) else want
            assert got == w, (i, dev, extra)
    assert changed >= 2


def check_interpreted(any_ckpt, tmp_path):
    """The interpreter: the CPU's tensor code, and the GPU's kernels simulated (the matrix-vector step after the
    batched prefill, steer_add in both): the reference's steered tokens."""
    b = HybridRefBackend(any_ckpt)
    for i in (0, 2):
        layers, start, k, temp, top_k, seed = CASES[i]
        steer = steer_of(b, layers, k, i)
        f = steer_file(tmp_path, b, steer, i)
        want = ref_ids(b, steer, start, temp, top_k, seed)
        assert tern_ids(INTERP, any_ckpt, f, start, temp, top_k, seed, "cpu") == want, (i, "cpu")
        assert tern_ids(INTERP, any_ckpt, f, start, temp, top_k, seed, "gpu", n=4) == want[:4], (i, "gpu")


def test_tern_decoder_steers_gemm_step_interpreted(ckpt, tmp_path):  # noqa: F811
    """33 rows on the GPU: gpu_step (the trainer's kernels, simulated) with steer_add after the cube: row 0 draws the
    one-row reference's tokens (a flat head samples row r with the PRNG's element r)."""
    b = HybridRefBackend(ckpt)
    if b.cfg.KVQ != 4:
        pytest.skip("on the kvq4 checkpoint only (~10 s)")
    layers, start, k, temp, top_k, seed = CASES[0]
    steer = steer_of(b, layers, k, 0)
    f = steer_file(tmp_path, b, steer, 0)
    got = tern_ids(INTERP, ckpt, f, start, temp, top_k, seed, "gpu", n=3, extra=("rows=33",))
    assert got == ref_ids(b, steer, start, temp, top_k, seed, n=3)


def test_tern_decoder_unsteered(ckpt, tmp_path):  # noqa: F811
    """Zero vectors change nothing, and without steer= the program is the reference's unsteered decoder."""
    b = HybridRefBackend(ckpt)
    want = ref_ids(b, None, 0, "1.5", 10, 5)
    zero = steer_file(tmp_path, b, {}, "zero")
    assert tern_ids(INTERP, ckpt, None, 0, "1.5", 10, 5, "cpu") == want
    assert tern_ids(INTERP, ckpt, zero, 2, "1.5", 10, 5, "cpu") == want


def test_tern_decoder_steer_errors(ckpt, tmp_path):  # noqa: F811
    """steer= refuses the block decoders and check=, and vectors of another shape."""
    b = HybridRefBackend(ckpt)
    if b.cfg.KVQ != 1:
        pytest.skip("on the kvq1 checkpoint only")
    f = steer_file(tmp_path, b, {}, "e")
    bad = tmp_path / "bad.npy"
    np.save(bad, np.zeros((b.cfg.NL + 1, b.cfg.D), np.int64))
    for extra, msg in (([f"steer={f}", "diffusion=1"], "steer=: the step-by-step decoder only"),
                       ([f"steer={f}", "spec=1"], "steer=: the step-by-step decoder only"),
                       ([f"steer={f}", f"check={tmp_path / 'c'}"], "steer=: not with check="),
                       ([f"steer={bad}"], "steering vectors of shape"),
                       (["start=2"], "start=: the steering's first position")):
        r = subprocess.run([*INTERP, str(ckpt), "ids=0,5", "n=2", *extra], capture_output=True, text=True,
                           timeout=300, cwd=ROOT, env=dict(os.environ, TERN_DEVICE="cpu"))
        assert r.returncode != 0 and msg in r.stderr, (extra, r.stderr[-2000:])


def test_hybrid_backend_steers(ckpt, gen_exe, monkeypatch):  # noqa: F811
    """chat/engine.py HybridBackend.generate(steer=) runs the tern decoder (steering_backend keeps it): the reference's
    tokens, also when the prompt is cut to the context (the start moves with it); unsteered turns unchanged."""
    from chat.engine import HybridBackend
    if not target.METAL:
        monkeypatch.setenv("TERN_DEVICE", "cpu")          # (the default, auto, is the GPU: Metal or CUDA)
    hb = HybridBackend(ckpt, compiled=True, binary=gen_exe)
    b = HybridRefBackend(ckpt)
    assert steering_backend(hb) is hb
    steer = steer_of(b, (0,), 3)
    long = [(i * 7 + 3) % 60 for i in range(18)]          # past the context (T = 16): the first 3 ids cut
    for prompt, start, n in ((SPROMPT, 4, 8), (long, 9, 4), (long, 1, 4)):
        p = Params(max_new=n, temp=1.5, top_k=10, seed=5, stop=())
        got = [e["id"] for e in hb.generate(prompt, p, steer=(steer, start)) if e["type"] == "token"]
        assert got == ref_ids(b, steer, start, "1.5", 10, 5, n=n, prompt=prompt), (len(prompt), start)
    p = Params(max_new=8, temp=1.5, top_k=10, seed=5, stop=())
    assert [e["id"] for e in hb.generate(SPROMPT, p) if e["type"] == "token"] == ref_ids(b, None, 0, "1.5", 10, 5)
    # the block decoders don't steer: their steered turns go to the reference
    monkeypatch.setenv("TERN_HYBRID_ARGS", "diffusion=1")
    hd = HybridBackend(ckpt, compiled=True, binary=gen_exe)
    assert not hd.steers and isinstance(steering_backend(hd), HybridRefBackend)


# ------------------------------------------------------------------ the controller

class FakeRegistry:
    def __init__(self, names=("a", "b", "c", "d", "e"), path=None):
        self.vectors = {n: S.make_vector(n, 0, np.eye(4)[i % 4], 100.0) for i, n in enumerate(names)}
        self.vectors["narrow"] = S.make_vector("narrow", 1, np.ones(4), 100.0, min=-3.0, max=2.0)
        self.path = path

    def names(self):
        return list(self.vectors)

    def get(self, n):
        return self.vectors.get(n)

    def reports_path(self):
        return self.path / "reports.jsonl"


def turn(st, tools_text=""):
    """A turn: generation, the model's tool calls, the decay; the strengths it generated with."""
    used = st.strengths()
    st.layer_vectors()
    st.generated()
    res = st.run_tools(tools_text)
    st.decay()
    return used, res


def test_decay_and_first_turn():
    st = S.Steering(FakeRegistry())
    ok, _ = st.apply("a", 10)                      # between turns: steers the coming turn at full strength
    assert ok
    assert turn(st)[0] == {"a": 10}
    assert turn(st)[0] == {"a": pytest.approx(10 * S.DECAY)}
    # the model's own call: from its next turn, at full strength, then decaying
    used, res = turn(st, 'ok {"name": "steer", "arguments": {"concept": "b", "strength": -4}} done')
    assert res[0]["ok"] and "b" not in used
    used, _ = turn(st)
    assert used["b"] == -4
    assert turn(st)[0]["b"] == pytest.approx(-4 * S.DECAY)
    # expiry below the floor, with no cooldown
    st.apply("c", 0.11)
    turn(st)
    turn(st)
    assert "c" not in st.active and "c" not in st.dropped
    assert st.apply("c", 1)[0]


def test_limits_cooldown_clamp():
    st = S.Steering(FakeRegistry())
    for n in "abcd":
        assert st.apply(n, 1)[0]
    ok, msg = st.apply("e", 1)
    assert not ok and "at most 4" in msg
    assert st.apply("a", 2)[0]                     # refreshing an active one is fine
    assert st.drop("a")[0]
    assert not st.apply("a", 1)[0]                 # cooldown: the next COOLDOWN turns (the coming one first)
    for _ in range(S.COOLDOWN - 1):
        turn(st)
        assert not st.apply("a", 1)[0]
    turn(st)
    assert st.apply("a", 1)[0]
    st.reset()
    st.apply("narrow", 50)
    assert st.strengths() == {"narrow": 2.0}
    st.apply("narrow", -50)
    assert st.strengths() == {"narrow": -3.0}
    st.apply("a", 99)                              # the vector's own range (default +-10) inside +-MAX_STRENGTH
    assert st.strengths()["a"] == S.DEFAULT_RANGE[1]
    st.registry.vectors["a"].max = 40.0
    st.apply("a", 99)
    assert st.strengths()["a"] == S.MAX_STRENGTH
    assert not st.apply("zzz", 1)[0] and not st.apply("a", "x")[0] and not st.apply("a", float("nan"))[0]
    assert not st.drop("zzz")[0]


def test_layer_vectors_sum():
    st = S.Steering(FakeRegistry())
    st.apply("a", 5)
    st.apply("b", 5)
    st.apply("narrow", 2)
    lv = st.layer_vectors()
    assert set(lv) == {0, 1}
    assert np.array_equal(lv[0], np.array([5, 5, 0, 0]))
    assert np.array_equal(lv[1], np.full(4, 1))


def test_tools_and_reports(tmp_path):
    st = S.Steering(FakeRegistry(path=tmp_path), model="m")
    text = ('<tool_call>{"name": "steer", "arguments": {"concept": "a", "strength": 3, "note": "{x}"}}</tool_call> '
            'and {"name": "drop", "arguments": {"concept": "zzz"}} {"name": "report", "arguments": {"concept": "a", '
            '"worked": "no", "notes": "meh"}} {"not": "a call"}')
    assert [c[2] for c in S.find_tool_calls(text)] == ["steer", "drop", "report"]
    assert S.strip_tool_calls(text) == 'and   {"not": "a call"}'
    res = st.run_tools(text)
    assert [r["ok"] for r in res] == [True, False, True]
    (r,) = S.read_reports(tmp_path / "reports.jsonl")
    assert r["vector"] == "a" and r["worked"] is False and r["strength"] is None and r["model"] == "m"
    assert st.execute("explode", {"concept": "a"})["ok"] is False


def test_degenerate():
    assert S.is_degenerate("the the the the the the end of it all")
    assert S.is_degenerate("x" * 30)
    assert S.is_degenerate(" ".join(["of the very whisper"] * 12))
    assert S.is_degenerate("It " + "was" * 20)
    assert not S.is_degenerate("He said: ha ha! Then she went home and the dog barked, woof woof, at the moon.")
    assert not S.is_degenerate("Once upon a time there was a little cat who liked to play in the warm sun.")
    assert not S.is_degenerate("short")


# ------------------------------------------------------------------ extraction and the server

@pytest.fixture
def chat(tmp_path):
    d = tmp_path
    tok = tiny_tokenizer(d / "tok.json")
    np.savez(d / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    return Chat(RefBackend(d / "m.npz"), tok)


def test_extract(chat):
    b, tok = chat.backend, chat.tok
    v = S.extract(b, tok, "cats", ["the cat liked to play", "a little cat"], ["the sun", "time"], layer=1,
                  description="d", min=-5, max=5)
    ref = P.reference(b)
    mean = lambda t: S.residuals(ref, S.text_ids(tok, t), 1)[1:].astype(float).mean(0)  # noqa: E731
    d = (mean("the cat liked to play") + mean("a little cat")) / 2 - (mean("the sun") + mean("time")) / 2
    assert np.allclose(v.unit, d / np.linalg.norm(d)) and v.norm > 0
    w = S.load(S.steer_dir(b.info["path"]) / "cats.npz")
    assert np.array_equal(w.unit, v.unit) and (w.layer, w.min, w.max, w.description) == (1, -5, 5, "d")
    assert np.array_equal(w.ints(10), np.rint(v.unit * 0.1 * v.norm).astype(np.int64))
    with pytest.raises(ValueError):
        S.extract(b, tok, "same", ["a cat"], ["a cat"])
    with pytest.raises(ValueError):
        S.extract(b, tok, "../x", ["a cat"], ["the sun"])


def test_server(chat, monkeypatch):
    monkeypatch.setattr(S, "is_degenerate", lambda text: False)   # a random model loops (test_degeneration_fallback)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        r = json.loads(post(base + "/api/steer", {"session": "s1"}))
        names = [v["name"] for v in r["vectors"]]
        assert {"joy", "formal", "story"} <= set(names) and r["active"] == [] and r["limits"]["decay"] == S.DECAY
        r = json.loads(post(base + "/api/steer", {"session": "s1", "op": "apply", "concept": "joy", "strength": 99}))
        assert r["ok"] and r["active"][0]["strength"] == S.STARTER_MAX
        body = {"messages": [{"role": "user", "content": "hi"}], "params": {"max_new": 8, "seed": 3},
                "steer": {"session": "s1"}}
        evs = sse(post(base + "/api/generate", body))
        assert evs[0]["steer_session"] == "s1" and evs[-1]["type"] == "done"
        st = next(e for e in evs if e["type"] == "steering")
        assert st["before"] == {"joy": S.STARTER_MAX} and st["after"] == {"joy": S.STARTER_MAX * S.DECAY} and st["turn"] == 1
        plain = sse(post(base + "/api/generate", {**body, "steer": None}))
        assert not any(e["type"] == "steering" for e in plain)
        r = json.loads(post(base + "/api/steer/extract", {"name": "x", "a": ["the cat"], "b": ["the sun"],
                                                          "layer": 0}))
        assert r["vector"]["layer"] == 0
        r = json.loads(post(base + "/api/steer", {"session": "s1", "op": "drop", "concept": "joy"}))
        assert r["ok"] and r["active"] == [] and r["cooldown"][0]["name"] == "joy"
        with pytest.raises(Exception):
            post(base + "/api/steer", {"session": "bad id!", "op": "apply"})
        # the MCP tools (lens/mcp_server.py)
        from lens import mcp_server as M
        c = M.Client(base)
        r = M.call(c, M.BY_NAME["steer"], {"session": "m1", "op": "apply", "concept": "story", "strength": 6})
        assert r["ok"] and r["active"][0]["name"] == "story"
        g = M.call(c, M.BY_NAME["generate"], {"prompt": "the cat", "steer_session": "m1",
                                               "params": {"max_new": 4, "seed": 1}})
        assert g["steering"]["before"] == {"story": 6.0} and isinstance(g["text"], str)
        assert "story" in [v["name"] for v in M.call(c, M.BY_NAME["steering"], {"session": "m1"})["vectors"]]
    finally:
        httpd.shutdown()


def test_degeneration_fallback(chat, monkeypatch):
    st = S.session(chat, None, "deg")
    st.apply("joy", 5)
    monkeypatch.setattr(S, "is_degenerate", lambda text: True)
    req = {"messages": [{"role": "user", "content": "hi"}], "params": {"max_new": 6, "seed": 1, "temp": 0},
           "steer": {"session": "deg"}}
    evs = list(chat.events(req))
    kinds = [e["type"] for e in evs]
    assert "reset" in kinds and kinds[-2:] == ["steering", "done"]
    s = evs[-2]
    assert s["degenerate"] is not None and s["after"] == {} and s["cooldown"][0]["name"] == "joy"
    # the regenerated reply is the unsteered one
    plain = chat.complete({**req, "steer": None})[0]
    st.reset()
    assert chat.complete(req)[0] == plain


def test_self_steering(chat, monkeypatch):
    """The model's own tool calls (steer: {self: true}) run after its reply; its system text describes the tools."""
    st = S.session(chat, None, "self")
    seen = {}
    real = chat._generate

    def fake(backend, ids, p, stream, max_len, steer=None):
        seen["prompt"] = chat.tok.decode(ids)
        for t in chat.tok.encode(' {"name": "steer", "arguments": {"concept": "joy", "strength": 3}}'):
            stream.push(t)
        yield {"type": "delta", "text": ' {"name": "steer", "arguments": {"concept": "joy", "strength": 3}}'}
        yield real.__self__._done("max", 1, 0.0)
    monkeypatch.setattr(chat, "_generate", fake)
    evs = list(chat.events({"messages": [{"role": "user", "content": "hi"}], "steer": {"session": "self",
                                                                                       "self": True}}))
    s = next(e for e in evs if e["type"] == "steering")
    assert s["results"][0]["ok"] and "steer your own activations" in seen["prompt"]
    assert st.strengths() == {"joy": 3.0} and st.active["joy"].turns_active == 1
