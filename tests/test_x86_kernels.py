"""The x86-64 runtime's native int8 kernels (tern/rt_x86dot.h; docs/linux.md "x86 kernels"): AVX-512 VNNI and AVX2
dot products and AVX2 FMA exact-double rows, chosen at run time (TERN_X86_KERNELS caps the level; simde: SIMDe's NEON).

- tests/x86dot_check.c: the kernels themselves against plain C, at each level the CPU has (random and extreme
  values, every K tail, row groups, strided rows, the 65536-element chunks).
- A compiled program of integer matrix products that reach each path of tern/rt_tensor.c's `@` (int8 / trit dots
  in row blocks, a row split into column chunks, the limb path with b read in place or copied, the exact-double
  rows, wide values, batched and broadcast operands, saturating casts, int8 extremes) against numpy, under every
  level and thread setting: the same integers everywhere. It runs wherever compiled programs do (on ARM it checks the
  NEON kernels the same way).
- rt_ihead (tern/rt_int.c, the integer transformer's tied head) against tern/intref.py under each level."""

import os
import subprocess

import numpy as np
import pytest

from tern import intref as R
from tern import target
from ternary.paths import ROOT

native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs compiled programs")
x86 = pytest.mark.skipif(not (target.X86 and target.RUNS_COMPILED), reason="needs an x86-64 Linux host")
LEVELS = ["vnni", "avx2", "simde"] if target.X86 else [""]


@x86
@pytest.mark.parametrize("level", ["vnni", "avx2"])
def test_kernels_match_plain_c(tmp_path, level):
    exe = tmp_path / "x86dot_check"
    subprocess.run(target.cc("-O2", "-o", str(exe), str(ROOT / "tests" / "x86dot_check.c")), check=True)
    r = subprocess.run([str(exe), level], capture_output=True, text=True, timeout=600)
    if r.returncode == 3:
        pytest.skip(f"the CPU has no {level}")
    assert r.returncode == 0 and r.stdout.startswith("ok "), r.stdout + r.stderr
    assert int(r.stdout.split()[1]) > 100000


@x86
@pytest.mark.parametrize("level", ["vnni", "avx2"])
def test_matvec_kernels_match_plain_c(tmp_path, level):
    """tern/rt_matvec_c.h: the ternary table-lookup matvec at each x86 level against its plain C kernel."""
    exe = tmp_path / "matvec_check"
    subprocess.run(target.cc("-O2", "-o", str(exe), str(ROOT / "tests" / "matvec_check.c")), check=True)
    r = subprocess.run([str(exe), level], capture_output=True, text=True, timeout=600)
    if r.returncode == 3:
        pytest.skip(f"the CPU has no {level}")
    assert r.returncode == 0 and r.stdout.startswith("ok "), r.stdout + r.stderr


def _inputs(rng):
    """name -> (dtype, array): the operands of PROGRAM."""
    i8 = lambda *s: rng.integers(-128, 128, s)
    ext = lambda *s: rng.choice(np.array([-128, 127, -127, 0, 1, -1]), s)  # int8 extremes
    a = {
        "a8": ("int8", i8(37, 203)), "b8": ("int8", i8(45, 203)),
        "n8": ("int8", np.full((5, 1000), -128)), "p8": ("int8", np.full((7, 1000), -128)),
        "e8": ("int8", ext(23, 129)), "f8": ("int8", ext(30, 129)),
        "ta": ("trit", rng.integers(-1, 2, (9, 77))), "tb": ("int8", i8(70, 77)),
        "q1": ("int8", i8(1, 300)), "w1": ("int8", i8(1001, 300)),
        "v8": ("int8", i8(203)),
        "q4": ("int8", i8(2, 3, 17, 40)), "k4": ("int8", i8(2, 3, 19, 40)), "w4": ("int8", i8(33, 40)),
        "x16": ("int16", np.concatenate([rng.integers(-32768, 32768, (11, 700)), np.full((1, 700), -32768),
                                         np.full((1, 700), 32767)])), "c8": ("int8", i8(90, 700)),
        "r16": ("int16", rng.integers(-32768, 32768, (1, 6400))), "cc8": ("int8", i8(768, 6400)),
        "x32": ("int32", rng.integers(-2**31, 2**31, (7, 300))), "y8": ("int8", i8(300, 66)),
        "x64": ("int64", rng.integers(-2**40, 2**40, (3, 300))),
        "s64": ("int64", rng.integers(-3000, 3000, (2, 50))), "b64": ("int64", i8(50, 30)),
        "k64": ("int64", i8(4, 30, 90)), "q64": ("int64", rng.integers(-2**20, 2**20, (4, 1, 90))),
        "g16": ("int16", rng.integers(-32768, 32768, (9, 150))), "h16": ("int16", rng.integers(-32768, 32768, (150, 33))),
        # 9 limbs by 3: the int64 loop, wrapping
        "z64": ("int64", rng.integers(-2**62, 2**62, (3, 20))), "u32": ("int32", rng.integers(-2**20, 2**20, (20, 6))),
    }
    return a


PRODUCTS = {  # output name -> expression over the inputs
    "ab": "a8 @ transpose(b8)", "ab16": 'cast(a8 @ transpose(b8), "int16")', "n": "n8 @ transpose(p8)",
    "e": "e8 @ transpose(f8)", "t": "ta @ transpose(tb)", "q1": "q1 @ transpose(w1)",
    "q1n": 'cast(q1 @ transpose(w1), "int8")', "v": "a8 @ v8", "q4": "q4 @ transpose(k4, [0, 1, 3, 2])",
    "w4": "q4 @ transpose(w4)", "x16": "x16 @ transpose(c8)", "x16n": 'cast(x16 @ transpose(c8), "int32")',
    "r16": "r16 @ transpose(cc8)", "x32": "x32 @ y8", "x64": "x64 @ y8", "s64": "s64 @ b64",
    "kq": "q64 @ transpose(k64, [0, 2, 1])", "g16": "g16 @ h16", "ta": "transpose(a8) @ tb[0..37]",
    "r16n": 'cast(r16 @ transpose(cc8), "int16")', "z64": "z64 @ u32",
}


def program(d, a):
    lines = [f'let {k} = load_tensor("{d}/{k}.npy", "{dt}", {x.ndim})' for k, (dt, x) in a.items()]
    lines += [f'save_tensor("{d}/o_{k}.npy", {e})' for k, e in PRODUCTS.items()]
    return "\n".join(lines + ['print("done")']) + "\n"


def _expected(a):
    v = {k: x.astype(np.int64) for k, (_, x) in a.items()}
    sat = lambda x, b: np.clip(x, -(1 << (b - 1)), (1 << (b - 1)) - 1)
    ab = v["a8"] @ v["b8"].T
    return {
        "ab": ab, "ab16": sat(ab, 16), "n": v["n8"] @ v["p8"].T, "e": v["e8"] @ v["f8"].T, "t": v["ta"] @ v["tb"].T,
        "q1": v["q1"] @ v["w1"].T, "q1n": sat(v["q1"] @ v["w1"].T, 8), "v": v["a8"] @ v["v8"],
        "q4": v["q4"] @ v["k4"].transpose(0, 1, 3, 2), "w4": v["q4"] @ v["w4"].T,
        "x16": v["x16"] @ v["c8"].T, "x16n": sat(v["x16"] @ v["c8"].T, 32), "r16": v["r16"] @ v["cc8"].T,
        "x32": v["x32"] @ v["y8"], "x64": v["x64"] @ v["y8"], "s64": v["s64"] @ v["b64"],
        "kq": v["q64"] @ v["k64"].transpose(0, 2, 1), "g16": v["g16"] @ v["h16"], "ta": v["a8"].T @ v["tb"][:37],
        "r16n": sat(v["r16"] @ v["cc8"].T, 16),
        "z64": np.array([[(sum(int(p) * int(q) for p, q in zip(row, col)) + 2**63) % 2**64 - 2**63
                          for col in v["u32"].T] for row in v["z64"]], dtype=np.int64),
    }


@pytest.fixture(scope="module")
def matmul_prog(tmp_path_factory):
    from tern.compiler import build
    d = tmp_path_factory.mktemp("x86mm")
    a = _inputs(np.random.default_rng(7))
    for k, (_, x) in a.items():
        np.save(d / f"{k}.npy", x.astype(np.int64))
    build(program(d, a), d / "prog")
    return d, _expected(a)


@native
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("threads", ["default", "par0", "one"])
def test_matmul_paths_exact(matmul_prog, level, threads):
    d, want = matmul_prog
    env = dict(os.environ, TERN_X86_KERNELS=level)
    env.pop("TERN_PAR_MIN", None), env.pop("TERN_THREADS", None)
    if threads == "par0":
        env["TERN_PAR_MIN"] = "0"  # every call on the threads: row blocks and column chunks split up
    elif threads == "one":
        env["TERN_THREADS"] = "1"
    for f in d.glob("o_*.npy"):
        f.unlink()
    r = subprocess.run([str(d / "prog")], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0 and r.stdout.strip() == "done", r.stdout + r.stderr
    for k, w in want.items():
        got = np.load(d / f"o_{k}.npy")
        assert got.shape == w.shape and np.array_equal(got.astype(np.int64), w), k


def test_unknown_level_is_an_error(matmul_prog):
    if not (target.X86 and target.RUNS_COMPILED):
        pytest.skip("needs an x86-64 Linux host")
    d, _ = matmul_prog
    r = subprocess.run([str(d / "prog")], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, TERN_X86_KERNELS="sse9"))
    assert r.returncode != 0 and "TERN_X86_KERNELS=sse9" in r.stderr


IHEAD = """
let M = load_imodel("{d}/m.npz")
let x = load_ints("{d}/x.npy")
let g = load_ints("{d}/g.npy")
save_int_rows("{d}/head.npy", [ihead(M, inorm(x, g))])
"""


@native
@pytest.mark.parametrize("level", LEVELS)
def test_ihead_exact(tmp_path, level):
    from tern.compiler import build
    from tests.test_int_forward import random_float_model
    rng = np.random.default_rng(5)
    dim = 100  # (a K tail at every level), vocab 37: four rows per pass and a tail
    x = np.concatenate([rng.integers(-2**30, 2**30, dim - 2), [2**31 - 1, -2**31]]).astype(np.int64)
    g = rng.integers(0, 2**17, dim).astype(np.int64)
    np.save(tmp_path / "x.npy", x)
    np.save(tmp_path / "g.npy", g)
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(5, vocab=37, dim=dim, heads=4, ffn=8, layers=1)))
    M = R.IntModel(dict(np.load(tmp_path / "m.npz")))
    q, a = R.inorm(x, g)
    build(IHEAD.format(d=tmp_path), tmp_path / "prog")
    env = dict(os.environ, TERN_X86_KERNELS=level, TERN_PAR_MIN="0")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.load(tmp_path / "head.npy")[0], R.ihead(M.E8, M.Escale, q, a, exact=True))
