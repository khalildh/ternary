"""Function-preserving growth of the integer hybrid (grow/, docs/grow.md): a small model trained a few steps by the spec
(tern/intref_hybrid.py), grown in depth (interleaved, appended, prepended, an explicit plan; new layers copied or
shuffled) and in FFN width, has the source's logits bit for bit (integer equality) through the training forward and
the decoder's KV-cache path; the new parts are wired as claimed (zero outputs, nonzero inputs, positive row scales),
receive gradients and train; the optimizer state is kept / fresh as documented; the compiled trainer (CPU) evaluates
the grown checkpoint to the source's val loss and fine-tunes it (from= from_opt=1). Residual width (d_model) with more
heads at the head size: the cfg's base width D0 (the norms' divisor, the cube's sqrt) keeps the zero-padded model's
integers the source's through the spec, the decoder, the tern model (interpreted, the gpu kernels' simulation,
compiled); a model with D0 != D trains bit for bit as the spec in every path; the new dims and heads get gradients.
Tests with "metal" in their id run the GPU."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from grow import core as G
from grow.__main__ import main as grow_main
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target

ROOT = Path(__file__).resolve().parent.parent
SMALL = [70, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


def eval_fields(out):
    """The fields of the first loss line ("eval DIR DATA LOSS ...") of hybrid_int_train eval's output."""
    return next(ln.split() for ln in out.splitlines() if ln.startswith("eval "))


def float_params(cfg, rng):
    """Random float parameters in the float trainer's flat layout (tests/test_hybrid_int.py make_dir's)."""
    V, D, NL, H, F = cfg[:5]
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    return np.concatenate(parts).astype(np.float32)


def trained(d, cfg=SMALL, steps=3, seed=0):
    """A checkpoint d/run/step_0000S of a small model after S steps of the spec's trainer (momentum, normalizers, row
    renormalizations all in play)."""
    rng = np.random.default_rng(seed)
    c = IH.Cfg(*cfg)
    tr = IH.Trainer(c, IH.from_float(c, float_params(cfg, rng)), seed=seed, steps=20, warmup=2)
    for _ in range(steps):
        w = rng.integers(0, c.V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    step = d / "run" / f"step_{steps:05d}"
    G.save_trainer(tr, step)
    return step


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    return trained(tmp_path_factory.mktemp("src"))


def windows(V, k=4, T=20, seed=1):
    return np.random.default_rng(seed).integers(0, V, (k, T))


def same_logits(a, b, V=70, k=4, T=20, seed=1):
    tok = windows(V, k, T, seed)
    la, lb = G.logits(a, tok), G.logits(b, tok)
    assert la.shape == lb.shape and la.dtype == lb.dtype == np.int64
    assert np.array_equal(la, lb)
    assert np.abs(la).max() > 0
    return la


@pytest.mark.parametrize("kw", [dict(layers=5), dict(layers=4, where="append"), dict(layers=3, where="prepend"),
                                dict(plan="n,0,n,n1,1,n"), dict(layers=6, init="shuffle"), dict(ffn=9),
                                dict(layers=5, ffn=8, init="shuffle"), dict(layers=4, opt="reset")])
def test_grown_logits_equal(src, tmp_path, kw):
    out = tmp_path / "g" / "step_00003"
    c2 = G.grow(str(src), str(out), **kw)
    assert np.array_equal(np.load(out.parent / "cfg.npy"), c2.vec())
    same_logits(src, out, seed=1)
    same_logits(src, out, k=2, T=13, seed=2)        # other window lengths (the RoPE table, the causal mask)


@pytest.mark.parametrize("shape", [[70, 32, 2, 2, 6, 1, 2, 20], [70, 32, 3, 4, 5, 4, 2, 16, 45]])
def test_other_shapes(tmp_path, shape):
    """Ternary K / V (KVQ 1), and codes of 45 levels with 4 heads."""
    s = trained(tmp_path / "s", shape, steps=2, seed=3)
    out = tmp_path / "g" / "step_00002"
    G.grow(str(s), str(out), layers=shape[2] + 3, ffn=shape[4] + 2)
    same_logits(s, out, T=shape[7], seed=4)


def test_decoder_kv_cache(src, tmp_path):
    """The incremental decoder (tern/intref_hybrid_decode.py: the K / V cache, one token per step) on the grown model
    equals the source's training forward position by position."""
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), layers=5, ffn=8)
    tok = windows(70, 1, 20, seed=5)
    ref = G.logits(src, tok)
    cfg, par = HD.load_params(str(out))
    dec = HD.Decoder(cfg, par)
    got = np.stack([dec.step([t])[0] for t in tok[0]])
    assert np.array_equal(got, ref)


def test_structure(src, tmp_path):
    """New layers: W_o and C masters zero with positive row scales, the input side nonzero (copied from the layer
    before); widened layers: the new W_xy rows zero, the new C columns nonzero, the old entries in place."""
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), layers=4, ffn=8)          # interleave: 0 0+ 1 1+
    ld = lambda d, n: np.load(d / (n + ".npy"))          # noqa: E731
    F, F2 = 6, 8
    for l2, l in ((1, 0), (3, 1)):
        for k in ("o", "C"):
            assert not ld(out, f"{l2}.{k}").any() and (ld(out, f"{l2}.{k}.e") > 0).all()
        assert np.array_equal(ld(out, f"{l2}.qkv"), ld(src, f"{l}.qkv"))
        assert np.array_equal(ld(out, f"{l2}.ga"), ld(src, f"{l}.ga"))
        xy = ld(out, f"{l2}.xy")
        assert (np.abs(xy).max(axis=1) > 0).all()            # every code unit's row, the new ones too
        assert np.array_equal(xy[:F], ld(src, f"{l}.xy")[:F]) and np.array_equal(xy[F2:F2 + F], ld(src, f"{l}.xy")[F:])
    for l2, l in ((0, 0), (2, 1)):
        xy, sxy = ld(out, f"{l2}.xy"), ld(src, f"{l}.xy")
        assert not xy[F:F2].any() and not xy[F2 + F:].any()
        assert np.array_equal(xy[:F], sxy[:F]) and np.array_equal(xy[F2:F2 + F], sxy[F:])
        C, sC = ld(out, f"{l2}.C").reshape(32, F2, F2), ld(src, f"{l}.C").reshape(32, F, F)
        assert np.array_equal(C[:, :F, :F], sC) and np.array_equal(ld(out, f"{l2}.C.e"), ld(src, f"{l}.C.e"))
        new = np.concatenate([C[:, F:, :].reshape(-1), C[:, :F, F:].reshape(-1)])
        assert np.count_nonzero(np.abs(new) >= 128) > 0.9 * new.size      # int8 copies nonzero


def test_the_check_has_teeth(src, tmp_path):
    """The other wiring is not exact: a new layer's W_o off zero, or a widened layer's new W_xy rows nonzero (they move
    their half's absmax and l2 norm, so every old code), change the logits."""
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), layers=4, ffn=8)
    tok = windows(70)
    ref = G.logits(src, tok)
    for name, edit in (("1.o", lambda P: P.__setitem__((3, 5), 4096)),
                       ("0.xy", lambda P: P.__setitem__(slice(6, 8), np.load(src / "0.xy.npy")[:2]))):
        P = np.load(out / (name + ".npy"))
        keep = P.copy()
        edit(P)
        np.save(out / (name + ".npy"), P)
        assert not np.array_equal(G.logits(out, tok), ref), name
        np.save(out / (name + ".npy"), keep)
    assert np.array_equal(G.logits(out, tok), ref)


def test_optimizer_state(src, tmp_path):
    """keep: the source tensors' momentum and rule states under their new names, new layers fresh (as a new run),
    a widened W_xy's new rows momentum 0 and the mean r2 of their half; reset: every tensor fresh."""
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), layers=4, ffn=8)
    for l2, l in ((0, 0), (2, 1)):
        for k in ("ga", "qkv", "o", "gm"):
            a, b = G.read(str(out), f"{l2}.{k}", k in G.GAINS), G.read(str(src), f"{l}.{k}", k in G.GAINS)
            assert np.array_equal(a.m, b.m) and a.r2 == b.r2 and (a.c, a.t) == (b.c, b.t) == (b.c, 3)
        a, b = G.read(str(out), f"{l2}.xy", False), G.read(str(src), f"{l}.xy", False)
        assert a.r2[:6] == b.r2[:6] and a.r2[8:14] == b.r2[6:]
        assert a.r2[6] == a.r2[7] == sum(b.r2[:6]) // 6 > 0 and not a.m[6:8].any() and np.array_equal(a.m[:6], b.m[:6])
    for l2 in (1, 3):
        for k in G.KINDS:
            x = G.read(str(out), f"{l2}.{k}", k in G.GAINS)
            assert not x.m.any() and not any(x.r2) and (x.c, x.t) == (0, 0)
    out2 = tmp_path / "r" / "step_00003"
    G.grow(str(src), str(out2), layers=3, opt="reset")
    for n in ("E", "gf", "0.qkv", "1.C"):
        x = G.read(str(out2), n, n == "gf")
        assert not x.m.any() and not any(x.r2) and (x.c, x.t) == (0, 0)


def test_new_parts_train(src, tmp_path):
    """The grown model trains (the spec's trainer, its rule state kept): at the first step the new layers' W_o and C
    and the widened layers' new W_xy rows get nonzero gradients and their masters move; within a few steps the int8
    copies the products read are nonzero and the new layers' W_qkv / W_xy get gradients too."""
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), layers=4, ffn=8)
    tr = G.load_trainer(str(out), seed=5, steps=40, warmup=1)
    rng = np.random.default_rng(6)
    for s in range(12):
        w = rng.integers(0, 70, (tr.cfg.N + 1,))
        tr.step(w[:-1], w[1:])
        g = tr.last["G"]
        if s == 0:
            for l2 in (1, 3):
                assert g[f"{l2}.o"].any() and g[f"{l2}.C"].any()
                assert tr.st[f"{l2}.o"].P.any() and tr.st[f"{l2}.C"].P.any()
            for l2 in (0, 2):
                assert (np.abs(g[f"{l2}.xy"][6:8]).max(axis=1) > 0).all()
                assert (np.abs(g[f"{l2}.xy"][14:16]).max(axis=1) > 0).all()
                assert tr.st[f"{l2}.xy"].P[6:8].any()
    for l2 in (1, 3):
        assert tr.W8(f"{l2}.o").any() and tr.W8(f"{l2}.C").any()
        assert g[f"{l2}.qkv"].any() and g[f"{l2}.xy"].any()
    for l2 in (0, 2):
        assert tr.W8(f"{l2}.xy")[6:8].any()


def test_refused(src, tmp_path):
    with pytest.raises(ValueError, match="each once, in order"):
        G.grow(str(src), str(tmp_path / "a" / "s"), plan="1,0,n")
    with pytest.raises(ValueError, match="each once, in order"):
        G.grow(str(src), str(tmp_path / "a" / "s"), plan="0,n,0,1")
    with pytest.raises(AssertionError):
        G.grow(str(src), str(tmp_path / "b" / "s"), layers=32)       # the PRNG sites: NL <= 31
    with pytest.raises(AssertionError):
        G.grow(str(src), str(tmp_path / "c" / "s"), ffn=91)          # F <= 90
    with pytest.raises(ValueError):
        G.grow(str(src), str(tmp_path / "d" / "s"), ffn=5)
    G.grow(str(src), str(tmp_path / "e" / "s"), layers=3)
    with pytest.raises(FileExistsError):
        G.grow(str(src), str(tmp_path / "e" / "t"), layers=4)        # the run dir holds another shape


def test_cli(src, tmp_path, capsys):
    out = tmp_path / "g" / "step_00003"
    grow_main([str(src), str(out), "--layers", "4", "--ffn", "7", "--check", "2", "--check-len", "20"])
    assert "equal bit for bit" in capsys.readouterr().out


# ---------------------------------------------------------------- the compiled trainer (CPU tensor code)

@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang on Apple Silicon")
    from tern.compiler import build
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    prog = ROOT / "examples" / "hybrid_int_train.tern"
    build(prog.read_text(), p, prog)
    return p


def run(cmd):
    r = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV"] + cmd, capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE="cpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_compiled_trainer(src, tmp_path, exe):
    """examples/hybrid_int_train.tern on the CPU: `eval` of the grown checkpoint prints the source's val loss; `train
    from=GROWN from_opt=1` loads it (the rule states of the source tensors, fresh ones for the new) and trains."""
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(9)
    rng.integers(0, 70, 4000).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, 70, 600).astype(np.uint16).tofile(d / "valid.bin")
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), layers=4, ffn=8)
    ev = [eval_fields(run([str(exe), "eval", str(s), f"data={d}", "eval_tokens=160"])) for s in (src, out)]
    assert ev[0][3] == ev[1][3] and float(ev[0][3]) > 0
    ft = tmp_path / "ft"
    o = run([str(exe), "train", str(ft), f"from={out}", "from_opt=1", f"data={d}", "tokens=200", "lr=4000000",
             "eval_tokens=80", "seed=2"])
    assert "fine-tuning" in o and "its optimizer state" in o
    last = sorted(ft.glob("step_*"))[-1]
    assert np.array_equal(np.load(ft / "cfg.npy"), np.load(out.parent / "cfg.npy"))
    assert np.load(last / "1.o.npy").any() and np.load(last / "3.C.npy").any()
    assert np.load(last / "0.qkv.ct.npy")[1] == 3 + 5 and np.load(last / "1.qkv.ct.npy")[1] == 5

    # d_model: d48 / 3 heads (base width 32): eval == the source's, from= trains it, the new dims move
    w = tmp_path / "w" / "step_00003"
    G.grow(str(src), str(w), dmodel=48)
    assert eval_fields(run([str(exe), "eval", str(w), f"data={d}", "eval_tokens=160"]))[3] == ev[0][3]
    fw = tmp_path / "fw"
    run([str(exe), "train", str(fw), f"from={w}", "from_opt=1", f"data={d}", "tokens=200", "lr=4000000",
         "eval_tokens=80", "seed=2"])
    assert np.load(fw / "cfg.npy").tolist() == np.load(w.parent / "cfg.npy").tolist()
    lw = sorted(fw.glob("step_*"))[-1]
    assert np.load(lw / "E.npy")[:, 32:].any() and np.load(lw / "0.o.npy")[32:].any()

    # a wsd run of the trainer itself (its own checkpoint files), grown, then branched with a decay: the grown run dir
    # has the parent's sched.npy, so branch= continues its schedule, data order and step count with the bigger model
    base = tmp_path / "base"
    run([str(exe), "train", str(base), f"data={d}", "vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2",
         "seq=20", "tokens=400", "sched=wsd", "eval_tokens=80"])
    g2 = tmp_path / "g2" / "step_00010"
    G.grow(str(base / "step_00010"), str(g2), layers=3, ffn=7, where="append")
    assert (g2.parent / "sched.npy").read_bytes() == (base / "sched.npy").read_bytes()
    ev = [eval_fields(run([str(exe), "eval", str(s), f"data={d}", "eval_tokens=160"]))[3] for s in (base / "step_00010", g2)]
    assert ev[0] == ev[1]
    same_logits(base / "step_00010", g2, T=20)
    br = tmp_path / "br"
    o = run([str(exe), "train", str(br), f"branch={g2}", f"data={d}", "decay_tokens=80", "eval_tokens=80"])
    assert "branched" in o and "at step 10" in o
    assert np.load(br / "step_00012" / "2.o.ct.npy")[1] == 2 and np.load(br / "step_00012" / "1.o.ct.npy")[1] == 12


# ---------------------------------------------------------------- residual width (d_model) with more heads: D0

@pytest.fixture(scope="module")
def wide(src, tmp_path_factory):
    """src (d32, 2 heads of 16) grown to d48 / 3 heads, 3 layers, F 7: cfg's base width D0 = 32."""
    out = tmp_path_factory.mktemp("wide") / "g" / "step_00003"
    c = G.grow(str(src), str(out), dmodel=48, heads=3, layers=3, ffn=7)
    assert (c.D, c.H, c.DH, c.D0) == (48, 3, 16, 32) and np.load(out.parent / "cfg.npy").tolist()[8:] == [127, 0, 32]
    return out


@pytest.mark.parametrize("kw", [dict(dmodel=48), dict(dmodel=64, where="append", layers=4),
                                dict(dmodel=64, ffn=9, init="shuffle", opt="reset")])
def test_dmodel_logits_equal(src, tmp_path, kw):
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), **kw)
    same_logits(src, out, seed=1)
    same_logits(src, out, k=2, T=13, seed=2)


def test_dmodel_twice_and_kvq1(tmp_path):
    """A grown model grown again (its D0 kept), and ternary K / V with codes of 45 levels."""
    s = trained(tmp_path / "s", [70, 32, 2, 2, 5, 1, 2, 16, 45], steps=2, seed=4)
    a, b = tmp_path / "a" / "step_00002", tmp_path / "b" / "step_00002"
    G.grow(str(s), str(a), dmodel=48)
    c = G.grow(str(a), str(b), dmodel=80, layers=3)
    assert (c.D, c.H, c.D0) == (80, 5, 32)
    same_logits(s, b, T=16, seed=3)


def test_dmodel_refused(src, tmp_path):
    with pytest.raises(ValueError, match="multiple of the head size"):
        G.grow(str(src), str(tmp_path / "a" / "s"), dmodel=40)
    with pytest.raises(ValueError, match="heads"):
        G.grow(str(src), str(tmp_path / "b" / "s"), dmodel=48, heads=4)
    with pytest.raises(AssertionError):
        G.grow(str(src), str(tmp_path / "c" / "s"), dmodel=1040)          # D <= 1024


def test_dmodel_needs_d0(src, wide):
    """Without the base width (D0 = D: the norms divide by 48, the cube's sqrt is sqrt(48)) the logits differ; the
    padded dims stay exactly 0 through every layer, the new head's v^ is 0."""
    tok = windows(70)
    ref = G.logits(src, tok)
    v = np.load(wide.parent / "cfg.npy")
    np.save(wide.parent / "cfg.npy", v[:8])
    try:
        assert not np.array_equal(G.logits(wide, tok), ref)
    finally:
        np.save(wide.parent / "cfg.npy", v)
    m = G.StepModel(str(wide), 4, 20)
    f = m.forward(tok.reshape(-1), np.zeros(80, np.int64))
    for L in f["layers"]:
        assert not L["x"][:, 32:].any() and not L["xm"][:, 32:].any() and L["x"][:, :32].any()
        assert not L["v"][:, 32:].any() and L["q"][:, 32:].any() and L["k"][:, 32:].any()
    assert not f["x"][:, 32:].any()


def test_dmodel_decoder(src, wide):
    tok = windows(70, 1, 20, seed=5)
    ref = G.logits(src, tok)
    cfg, par = HD.load_params(str(wide))
    dec = HD.Decoder(cfg, par)
    assert np.array_equal(np.stack([dec.step([t])[0] for t in tok[0]]), ref)


def test_dmodel_transcoder_binding(wide):
    """lens/dictionaries.py's transcoder binding reads the model's D0: its ffn_input on the grown model's residual rows
    is the FFN input h = q a / 2^24 the forward computes (inorm with the divisor D0)."""
    from lens import dictionaries as DI
    m = G.StepModel(str(wide), 4, 20)
    tok = windows(70)
    L = m.forward(tok.reshape(-1), np.zeros(80, np.int64))["layers"][1]
    d = DI.TCDictionary({"b": np.zeros(48, np.float32)}, {"kind": "dense", "d": 48, "layer": 1}).bind(str(wide))
    assert d.d0 == 32 and DI._d0_of(str(wide)) == 32
    want = L["mq"].astype(np.float32) * (L["ma"].astype(np.float64) / 2.0 ** 24).astype(np.float32)[:, None]
    assert np.array_equal(d.ffn_input(L["xm"] / 65536.0), want)
    d.d0 = None                     # (the row length: another unit)
    assert not np.array_equal(d.ffn_input(L["xm"] / 65536.0), want)


def test_dmodel_structure(src, wide):
    ld = lambda n: np.load(wide / (n + ".npy"))          # noqa: E731
    D, D2 = 32, 48
    assert not ld("E")[:, D:].any() and np.array_equal(ld("E")[:, :D], np.load(src / "E.npy"))
    for l2 in range(3):
        q = ld(f"{l2}.qkv")
        assert not q[2 * D2 + D:].any() and (np.abs(q[D:D2]).max(axis=1) > 0).all()     # new v rows 0, q rows not
        assert not ld(f"{l2}.o")[D:].any() and not ld(f"{l2}.C")[D:].any()                # rows writing new dims
        assert (ld(f"{l2}.o.e") > 0).all() and (ld(f"{l2}.C.e") > 0).all()
    o0, so = ld("0.o"), np.load(src / "0.o.npy")
    assert np.array_equal(o0[:D, :D], so) and (np.abs(o0[:D, D:]) >= 128).mean() > 0.9   # reads the new head


def test_dmodel_gradients(wide):
    """The new dims and heads train: at step 1 nonzero gradients for E's new columns, the rows writing the new dims
    (W_o, C; the last source layer's C from step 2, when the head's new columns are no longer 0) and the new heads' W_v
    rows (through W_o's nonzero new columns); W_o's columns of the new heads read their
    output, 0 until v^ moves; within a few steps those, the new heads' W_q / W_k and the final gain's new entries get
    gradients too, and the residual stream's new dims are no longer 0."""
    D, D2 = 32, 48
    tr = G.load_trainer(str(wide), seed=5, steps=40, warmup=1)
    rng = np.random.default_rng(6)
    for s in range(12):
        w = rng.integers(0, 70, (tr.cfg.N + 1,))
        tr.step(w[:-1], w[1:])
        g = tr.last["G"]
        if s == 0:
            assert g["E"][:, D:].any()
            for l in (0, 1):                      # the source layers (layer 2 is new: its o and C start at zero)
                assert g[f"{l}.o"][D:].any() and not g[f"{l}.o"][:, D:].any()
                assert g[f"{l}.qkv"][2 * D2 + D:].any()
            assert g["0.C"][D:].any()     # (the last source layer's output: read by nothing but the head yet)
    for l in (0, 1):
        assert g[f"{l}.qkv"][D:D2].any() and g[f"{l}.qkv"][D2 + D:2 * D2].any() and g[f"{l}.o"][:, D:].any()
        assert tr.W8(f"{l}.o")[D:].any() and tr.W8(f"{l}.qkv")[2 * D2 + D:].any() and g[f"{l}.C"][D:].any()
    assert tr.last["f"]["x"][:, D:].any() and g["gf"][D:].any()


GEN = ROOT / "examples" / "hybrid_int_gen.tern"
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]


@pytest.fixture(scope="module")
def gen_exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang on Apple Silicon")
    from tern.compiler import build
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(GEN.read_text(), p, GEN)
    return p


def tern_run(cmd, dev):
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV"] + cmd, capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE={"cpu": "cpu", "sim": "gpu", "metal": "gpu"}[dev]))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


# "sim": the interpreter's simulation of the gpu kernels (CPU only); "metal": the compiled program on the GPU
@pytest.mark.parametrize("how,dev,rows", [("interp", "cpu", 1), ("interp", "sim", 1), ("interp", "sim", 3),
                                          ("compiled", "cpu", 1), ("compiled", "metal", 1), ("compiled", "metal", 6),
                                          ("compiled", "metal", 33)])
def test_dmodel_tern(src, wide, tmp_path, request, how, dev, rows):
    """The tern model (tensor code, gpu kernels) and its decoder on the grown d48 checkpoint (examples/hybrid_int_gen.tern
    check=: the prompt's logits from the decoder and from the training forward): the source's logits."""
    ref = G.logits(src, np.array([PROMPT]))
    cmd = [sys.executable, "-m", "tern", str(GEN)] if how == "interp" else [str(request.getfixturevalue("gen_exe"))]
    pre = tmp_path / "c"
    out = tern_run(cmd + [str(wide), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", f"rows={rows}"], dev)
    assert "decoder == training forward: true" in out, out
    for k in ("dec", "train"):
        assert np.array_equal(np.load(f"{pre}_{k}.npy"), ref), k


D0_SHAPE = [70, 32, 2, 2, 6, 4, 2, 20, 127, 0, 24]     # base width 24 at D 32: every use of D0 changes the integers


@pytest.mark.parametrize("how,dev", [("interp", "cpu"), ("interp", "sim"), ("compiled", "cpu"), ("compiled", "metal")])
def test_d0_training_steps(tmp_path, request, how, dev):
    """3 training steps of a model with D0 != D: reference == the tern trainer (tensor code, the gpu kernels'
    simulation, compiled CPU, GPU): the step lines and every state array (the norms' backward mean, the cube's
    sqrt(D0) in its forward, dX and dW)."""
    from test_hybrid_int import check_state, lines_of, make_dir, reference
    d = make_dir(tmp_path / "m", cfg=D0_SHAPE[:8], seed=2)
    np.save(d / "cfg.npy", np.array(D0_SHAPE, np.int64))
    lines, state = reference(d, 3, 10, 2)
    prog = ROOT / "examples" / "hybrid_int_train.tern"
    cmd = [sys.executable, "-m", "tern", str(prog)] if how == "interp" else [str(request.getfixturevalue("exe"))]
    out = tern_run(cmd + ["steps", str(d), "3", "10", "2"], dev)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_d0_default():
    """D0 = D is the default (the cfg vector without it, as every existing run's), and D0 enters the integers."""
    c = IH.Cfg(*D0_SHAPE)
    assert c.D0 == 24 and c.vec().tolist() == D0_SHAPE
    assert IH.Cfg(*D0_SHAPE[:8]).D0 == 32 and IH.Cfg(*D0_SHAPE[:8], 127, 0, 32).vec().tolist() == D0_SHAPE[:8]
    assert IH.Cfg(*D0_SHAPE[:8], 45).vec().tolist() == D0_SHAPE[:8] + [45]
    rng = np.random.default_rng(0)
    par = IH.from_float(c, float_params(D0_SHAPE, rng))
    tok = rng.integers(0, 70, 40)
    a = IH.Trainer(c, par).forward(tok, tok)["logits"]
    b = IH.Trainer(IH.Cfg(*D0_SHAPE[:8]), par).forward(tok, tok)["logits"]
    assert not np.array_equal(a, b)


# ---------------------------------------------------------------- the two-level head (docs/integer_hybrid.md)

TWO = [72, 32, 2, 2, 6, 4, 2, 20, 127, 0, 32, 8]   # 8 groups of 9


@pytest.fixture(scope="module")
def src2(tmp_path_factory):
    """A two-level checkpoint after 3 steps of the spec's trainer (the group scorer trained, groups.npy saved)."""
    from tern import intref_head2 as H2
    rng = np.random.default_rng(4)
    c = IH.Cfg(*TWO)
    groups = H2.balanced_groups(72, 8, rng.permutation(72))
    tr = IH.Trainer(c, IH.from_float(c, float_params(TWO, rng), groups=groups), seed=4, steps=20, warmup=2,
                    groups=groups)
    for _ in range(3):
        w = rng.integers(0, c.V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    step = tmp_path_factory.mktemp("src2") / "run" / "step_00003"
    G.save_trainer(tr, step)
    return step


@pytest.mark.parametrize("kw", [dict(layers=4, ffn=8), dict(dmodel=48, layers=3), dict(dmodel=64, where="append",
                                                                                       layers=3, ffn=7)])
def test_two_level(src2, tmp_path, kw):
    """grp widens as E (new columns 0) and the map is copied: the grown model's logits and group scores are the
    source's bit for bit (grow's --check compares both), and it trains (the spec's trainer from the files)."""
    out = tmp_path / "g" / "step_00003"
    c = G.grow(str(src2), str(out), **kw)
    assert c.NG == 8 and np.load(out.parent / "cfg.npy").tolist()[11] == 8
    assert np.array_equal(np.load(out / "groups.npy"), np.load(src2 / "groups.npy"))
    tok = windows(72, T=20)
    (la, ga), (lb, gb) = G.scores(src2, tok), G.scores(out, tok)
    assert np.array_equal(la, lb) and np.array_equal(ga, gb) and np.abs(ga).max() > 0
    assert np.load(out / "grp.npy").shape == (8, c.D) and not np.load(out / "grp.npy")[:, 32:].any()
    grow_main([str(src2), str(tmp_path / "h" / "step_00003"), "--layers", "3", "--check", "2", "--check-len", "16"])
    tr = G.load_trainer(str(out), steps=20, warmup=2)
    rng = np.random.default_rng(5)
    w = rng.integers(0, 72, (tr.cfg.N + 1,))
    l0 = tr.step(w[:-1], w[1:])["loss"]
    for _ in range(3):
        tr.step(w[:-1], w[1:])
    assert tr.step(w[:-1], w[1:])["loss"] < l0


def test_two_level_compiled_eval(src2, tmp_path, exe):
    """The compiled trainer's eval of a grown two-level checkpoint (the scorer, the map read back) == the source's."""
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(10)
    rng.integers(0, 72, 4000).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, 72, 600).astype(np.uint16).tofile(d / "valid.bin")
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src2), str(out), dmodel=48, layers=3, ffn=7)
    ev = [eval_fields(run([str(exe), "eval", str(s), f"data={d}", "eval_tokens=160"])) for s in (src2, out)]
    assert ev[0][3] == ev[1][3] and float(ev[0][3]) > 0
