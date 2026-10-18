"""Function-preserving growth of the integer hybrid (grow/, docs/grow.md): a small model trained a few steps by the spec
(tern/intref_hybrid.py), grown in depth (interleaved, appended, prepended, an explicit plan; new layers copied or
shuffled) and in FFN width, has the source's logits bit for bit (integer equality) through the training forward and
the decoder's KV-cache path; the new parts are wired as claimed (zero outputs, nonzero inputs, positive row scales),
receive gradients and train; the optimizer state is kept / fresh as documented; the compiled trainer (CPU) evaluates
the grown checkpoint to the source's val loss and fine-tunes it (from= from_opt=1)."""

import os
import subprocess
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
    ev = [run([str(exe), "eval", str(s), f"data={d}", "eval_tokens=160"]).split() for s in (src, out)]
    assert ev[0][3] == ev[1][3] and float(ev[0][3]) > 0
    ft = tmp_path / "ft"
    o = run([str(exe), "train", str(ft), f"from={out}", "from_opt=1", f"data={d}", "tokens=200", "lr=4000000",
             "eval_tokens=80", "seed=2"])
    assert "fine-tuning" in o and "its optimizer state" in o
    last = sorted(ft.glob("step_*"))[-1]
    assert np.array_equal(np.load(ft / "cfg.npy"), np.load(out.parent / "cfg.npy"))
    assert np.load(last / "1.o.npy").any() and np.load(last / "3.C.npy").any()
    assert np.load(last / "0.qkv.ct.npy")[1] == 3 + 5 and np.load(last / "1.qkv.ct.npy")[1] == 5

    # a wsd run of the trainer itself (its own checkpoint files), grown, then branched with a decay: the grown run dir
    # has the parent's sched.npy, so branch= continues its schedule, data order and step count with the bigger model
    base = tmp_path / "base"
    run([str(exe), "train", str(base), f"data={d}", "vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2",
         "seq=20", "tokens=400", "sched=wsd", "eval_tokens=80"])
    g2 = tmp_path / "g2" / "step_00010"
    G.grow(str(base / "step_00010"), str(g2), layers=3, ffn=7, where="append")
    assert (g2.parent / "sched.npy").read_bytes() == (base / "sched.npy").read_bytes()
    ev = [run([str(exe), "eval", str(s), f"data={d}", "eval_tokens=160"]).split()[3] for s in (base / "step_00010", g2)]
    assert ev[0] == ev[1]
    same_logits(base / "step_00010", g2, T=20)
    br = tmp_path / "br"
    o = run([str(exe), "train", str(br), f"branch={g2}", f"data={d}", "decay_tokens=80", "eval_tokens=80"])
    assert "branched" in o and "at step 10" in o
    assert np.load(br / "step_00012" / "2.o.ct.npy")[1] == 2 and np.load(br / "step_00012" / "1.o.ct.npy")[1] == 12
