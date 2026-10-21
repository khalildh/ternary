"""A trit-E checkpoint (the tied embedding / head E's int8 values all in -1..1, as a trit-E fine-tune saves it) in the
GPU decoder: the matrix-vector step runs E as packed trits (examples/hybrid_int_decode.tern new_opts etrit; kernels
dn_pack_t, dn_lin_t, embed_t in examples/hybrid_int_kernels.tern), the same integers as the int8 path and the
reference tern/intref_hybrid_decode.py: logits (check=, dump=), sampled tokens; a non-trit E stays on the int8 path."""

import os
import subprocess

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
CFG = [70, 32, 2, 2, 6, 1, 1, 16]   # V D NL H F KVQ B T
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]
TOKS = [(i * 37 + 11) % 70 for i in range(30)]


def save_ckpt(run, trit_e):
    cfg = IH.Cfg(*CFG)
    rng = np.random.default_rng(5)
    V, D, NL, H, F = CFG[:5]
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    if trit_e:
        par["E"] = rng.choice([-1, 0, 0, 1], size=(V, D)).astype(np.int64) << 8
        par["E.e"] = np.asarray(par["E.e"], dtype=np.int64) * 64
    np.save(run / "cfg.npy", np.array(CFG, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", np.asarray(par[n + ".e"]).astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", np.asarray(par[n]).astype(np.int64))
    return d


@pytest.fixture(scope="module")
def tck(tmp_path_factory):
    return save_ckpt(tmp_path_factory.mktemp("hybt"), True)


@pytest.fixture(scope="module")
def ick(tmp_path_factory):
    return save_ckpt(tmp_path_factory.mktemp("hyb8"), False)


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


def run(cmd, t=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE="gpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


INTERP = ["uv", "run", "python", "-m", "tern", str(PROG)]


def test_reference(tck):
    cfg, par = HD.load_params(str(tck))
    assert set(np.unique(par["E"] >> 8)) == {-1, 0, 1} and np.all(par["E"] % 256 == 0)
    assert len(np.unique(HD.train_logits(cfg, par, PROMPT))) > 100       # not degenerate


def check(cmd, ck, tmp_path, rows, extra=()):
    """The prompt's logits step by step (check=) == the training forward (the reference's), bit for bit."""
    pre = tmp_path / "c"
    out = run([*cmd, str(ck), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", f"rows={rows}", *extra])
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ck))
    assert np.array_equal(np.load(f"{pre}_dec.npy"), HD.train_logits(cfg, par, PROMPT))


# 1 row (dn_lin_t's register path), 3 and 6 rows (groups of 4 rows), 33 (the GPU step: the int8 GEMM, unaffected)
@pytest.mark.parametrize("rows", [1, 3, 6, 33])
def test_compiled(exe, tck, tmp_path, rows):
    check([str(exe)], tck, tmp_path, rows)


# the kernels in the interpreter's simulation (races, divergence)
@pytest.mark.parametrize("rows", [1, 5])
def test_interpreter(tck, tmp_path, rows):
    check(INTERP, tck, tmp_path, rows, ["etrit=1"])


def gen(exe, ck, rows, extra=()):
    return run([str(exe), str(ck), "ids=" + ",".join(map(str, PROMPT)), "n=40", "temp=0.9", "topk=0", "stop=-1",
                f"rows={rows}", "prefill=5", *extra])


def body(out):
    return [ln for ln in out.splitlines() if ln.startswith("[")]


# sampled tokens (the batched prefill, then sampled steps on the GPU): packed == int8 (etrit=0); the last logits after
# a batched prefill (dump=) packed == int8 == the reference decoder's
@pytest.mark.parametrize("rows", [1, 4])
def test_tokens_and_prefill(exe, tck, tmp_path, rows):
    packed, int8 = gen(exe, tck, rows), gen(exe, tck, rows, ["etrit=0"])
    assert "E packed trits" in packed and "E int8" in int8, (packed, int8)
    assert body(packed) == body(int8) and len(body(packed)) == rows
    for et in ("1", "0"):
        run([str(exe), str(tck), "ids=" + ",".join(map(str, TOKS)), "tmax=64", f"rows={rows}", f"etrit={et}",
             f"dump={tmp_path / et}", "prefill=8"])
    cfg, par = HD.load_params(str(tck))
    dec = HD.Decoder(cfg, par, rows=rows, tmax=64)
    last = [dec.step([t] * rows) for t in TOKS][-1]
    assert np.array_equal(np.load(tmp_path / "1_last.npy"), last)
    assert np.array_equal(np.load(tmp_path / "0_last.npy"), last)


CFG2 = [72, 32, 2, 2, 6, 1, 1, 16, 127, 0, 32, 8]   # a two-level head: 8 groups of 9


@pytest.fixture(scope="module")
def tck2(tmp_path_factory):
    """A two-level checkpoint with a trit E (and a random group scorer, so the greedy search skips groups)."""
    run_ = tmp_path_factory.mktemp("hybt2")
    from tern import intref_head2 as H2
    cfg = IH.Cfg(*CFG2)
    rng = np.random.default_rng(9)
    V, D, NL, H, F = CFG2[:5]
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    groups = H2.balanced_groups(V, CFG2[11], rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    par["E"] = rng.choice([-1, 0, 0, 1], size=(V, D)).astype(np.int64) << 8
    par["E.e"] = np.asarray(par["E.e"], dtype=np.int64) * 64
    par["grp"] = rng.integers(-32512, 32513, (CFG2[11], D))
    par["grp.e"] = par["E.e"][:CFG2[11]] * 2
    np.save(run_ / "cfg.npy", np.array(CFG2, dtype=np.int64))
    d = run_ / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", np.asarray(par[n + ".e"]).astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", np.asarray(par[n]).astype(np.int64))
    np.save(d / "groups.npy", groups)
    return d


def gen2(cmd, ck, rows, temp, k, seed, et):
    out = run([*cmd, str(ck), "ids=" + ",".join(map(str, PROMPT[:5])), "n=10", f"temp={temp}", f"topk={k}",
               f"seed={seed}", "out=ids", "stop=-1", f"rows={rows}", f"etrit={et}"])
    return out, [[int(x) for x in ln.split()[1].split(",")] for ln in body(out)]


def test_two_level_trit_e(exe, tck2, tmp_path):
    """dn_head2 on the packed trit E (etrit=1): the full distribution and the greedy and sampled tokens of the spec
    (tern/intref_head2.py through tern/intref_hybrid_decode.py), as the int8 path (etrit=0)."""
    from tern import intref_head2 as H2
    cfg, par = HD.load_params(str(tck2))
    groups = HD.load_groups(str(tck2))
    for rows in (1, 3):
        for temp, k, seed in (("1.0", 0, 3), ("2.0", 4, 11), ("0", 0, 0)):
            want = HD.generate(HD.Decoder(cfg, par, rows=rows), [PROMPT[:5]] * rows, 10, HD.q16(temp), k, seed,
                               groups=groups)
            out, got = gen2([str(exe)], tck2, rows, temp, k, seed, 1)
            assert "E packed trits" in out and got == want, (rows, temp)
            assert gen2([str(exe)], tck2, rows, temp, k, seed, 0)[1] == want
    dec = HD.Decoder(cfg, par, rows=1)
    for t in PROMPT[:5]:
        lg = dec.step([t])
    pre = tmp_path / "dist"
    run([str(exe), str(tck2), "ids=" + ",".join(map(str, PROMPT[:5])), f"dist={pre}", "etrit=1"])
    assert np.array_equal(np.load(f"{pre}.npy")[0], H2.full_dist(dec.gl, lg, groups)[0])


def test_two_level_trit_e_interpreter(tck2):
    """The same in the interpreter's simulation of dn_head2 (races, divergent barriers), greedy and sampled."""
    cfg, par = HD.load_params(str(tck2))
    groups = HD.load_groups(str(tck2))
    for temp, k, seed in (("2.0", 4, 11), ("0", 0, 0)):
        want = HD.generate(HD.Decoder(cfg, par, rows=1), [PROMPT[:5]], 10, HD.q16(temp), k, seed, groups=groups)
        out, got = gen2(INTERP, tck2, 1, temp, k, seed, 1)
        assert "E packed trits" in out and got == want, temp


def test_not_trits(exe, ick):
    assert "E int8" in gen(exe, ick, 1)
    r = subprocess.run([str(exe), str(ick), "ids=0,5", "n=2", "etrit=1"], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE="gpu"), timeout=120)
    assert r.returncode != 0 and "not all trits" in r.stdout + r.stderr
