"""The integer parameter rule in tensor code (examples/int_params.tern) against its exact reference
(tern/intref_params.py, which the builtins pstate / param_update match bit for bit): an int8 embedding
with per-row scales (row halving and doubling) and batched Qf rows (gains, f = 16; scales, f = 24), with
and without the normalizer lag, global clipping factors, weight decay, gradients at +-(2^31 - 1) (sums of
squares beyond 2^63). Values, scales, clip counts and the 128-bit running mean squares, interpreted and
compiled, for 1 and 10 threads."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref_params as PR
from test_tensors import native

ROOT = Path(__file__).resolve().parent.parent
I32 = (1 << 31) - 1

DRIVER = """
import int_params as R
let d = "{dir}"
let E = load_tensor(d + "/E.npy", "int8", 2)
let e = load_tensor(d + "/esc.npy", "int64", 1)
let F = load_tensor(d + "/F.npy", "int64", 2)
let PE = R.pstate(len(E), [{seed_e}])
let PF = R.pstate(len(F), {seeds_f})
for t in 0..{steps} {{
    let G = load_tensor(d + "/ge" + str(t) + ".npy", "int64", 2)
    let H = load_tensor(d + "/gf" + str(t) + ".npy", "int64", 2)
    let (st, e8, e2, c1) = R.embed(PE, E, e, G, {lr}, {lrwd}, {nolag}, {gmul})
    let (sf, f2, c2) = R.fixed(PF, F, H, {lr_f}, {f}, {nolag}, {gmul})
    PE = st
    E = e8
    e = e2
    PF = sf
    F = f2
    print("clips", c1, c2, PE.c, PE.t)
    print(PE.r2)
    print(PF.r2)
}}
save_tensor(d + "/E_out.npy", E)
save_tensor(d + "/esc_out.npy", e)
save_tensor(d + "/F_out.npy", F)
"""


def scenario(tmp, rng, steps, nolag, gmul, lr, lrwd, lr_f, f):
    rows, cols, fr, fc = 7, 40, 4, 33
    E = rng.integers(-127, 128, (rows, cols))
    E[6] = rng.integers(-5, 6, cols)  # (no gradient below: doubled until its max reaches 32)
    e = np.array([(1 << 12) + 5, 1 << 13, 3 << 12, 1 << 20, 1 << 25, 1 << 30, 1 << 14], dtype=np.int64)
    F = rng.integers(-(1 << 20), 1 << 20, (fr, fc))
    F[0, :3] = [I32, -I32, 0]
    seed_e, seeds_f = 0x1234_5678_9ABC, [7 + (k << 32) for k in range(fr)]
    np.save(tmp / "E.npy", E.astype(np.int8))
    np.save(tmp / "esc.npy", e)
    np.save(tmp / "F.npy", F.astype(np.int64))
    pe = PR.ParamState(E, seed_e, e=e)
    pf = [PR.ParamState(F[k], s, f=f) for k, s in enumerate(seeds_f)]
    lines = []
    for t in range(steps):
        scale = [1 << 30, 1 << 8, 1 << 20, 3][t % 4]
        G = rng.integers(-scale, scale + 1, (rows, cols))
        G[1] = I32 if t % 2 else -I32  # sums of squares beyond 2^63
        G[2, ::2] = I32
        G[6] = 0
        H = rng.integers(-scale, scale + 1, (fr, fc))
        H[3] = -I32
        np.save(tmp / f"ge{t}.npy", G.astype(np.int64))
        np.save(tmp / f"gf{t}.npy", H.astype(np.int64))
        kw = dict(lag=nolag == 0, gmul=gmul)
        c1 = PR.update(pe, G, lr, lrwd, **kw)
        c2 = sum(PR.update(p, H[k], lr_f, 0, **kw) for k, p in enumerate(pf))
        lines.append(f"clips {c1} {c2} {pe.norm.c} {pe.t}")
        lines.append(f"<tensor int128 [{rows}]: [{', '.join(str(r) for r in pe.norm.r2)}]>")
        lines.append(f"<tensor int128 [{fr}]: [{', '.join(str(p.norm.r2[0]) for p in pf)}]>")
    src = DRIVER.format(dir=tmp, seed_e=seed_e, seeds_f=seeds_f, steps=steps, lr=lr, lrwd=lrwd, nolag=nolag,
                        gmul=gmul, lr_f=lr_f, f=f)
    (tmp / "drive.tern").write_text(src)
    want = dict(E=pe.P, esc=pe.e, F=np.stack([p.P for p in pf]))
    return lines, want, pe


def check(tmp, lines, want, cmd, env):
    for k in ("E", "esc", "F"):
        (tmp / f"{k}_out.npy").unlink(missing_ok=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=ROOT,
                       env={**os.environ, "TERN_PATH": str(ROOT / "examples"), **env})
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.splitlines() == lines
    for k, v in want.items():
        assert np.array_equal(np.load(tmp / f"{k}_out.npy"), v), k


CASES = [  # nolag, gmul, lr (Q32), lrwd, lr of the Qf rows, f
    (0, 1 << 16, 1 << 24, 1 << 20, 6442450, 16),
    (1, 40000, 1 << 22, 0, 1 << 22, 24),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_rule_interpreted(tmp_path, case):
    lines, want, pe = scenario(tmp_path, np.random.default_rng(case), 6, *CASES[case])
    assert pe.n_up and pe.n_down and max(max(r) for r in [pe.norm.r2]) >= 1 << 63  # the paths are exercised
    check(tmp_path, lines, want, [sys.executable, "-m", "tern", str(tmp_path / "drive.tern")], {})


@native
@pytest.mark.parametrize("case", range(len(CASES)))
def test_rule_compiled_threads(tmp_path, case):
    lines, want, _ = scenario(tmp_path, np.random.default_rng(case), 12, *CASES[case])
    r = subprocess.run([sys.executable, "-m", "tern.compiler", str(tmp_path / "drive.tern")], capture_output=True,
                       text=True, timeout=300, cwd=ROOT, env={**os.environ, "TERN_PATH": str(ROOT / "examples")})
    assert r.returncode == 0, r.stdout + r.stderr
    for threads in ("1", "10"):
        check(tmp_path, lines, want, [str(tmp_path / "drive")], {"TERN_THREADS": threads})


@native
def test_normalizer_multiplier_all_ranges(tmp_path):
    """mult's (K, S) against intref_params.Normalizer.mult for running mean squares from 0 to 2^90 (the
    int64 paths for rms <= 2^46, b <= 32 and b > 32, and the int128 one beyond), interpreted and compiled."""
    rng = np.random.default_rng(7)
    r2 = [0, 1, 2, 3, 255, 256, 1 << 20, 1 << 40, (1 << 70) - 1, 1 << 70]
    r2 += [int(rng.integers(1, 1 << 62)) << int(rng.integers(0, 9)) for _ in range(40)]
    for vals, c in ((r2, 1 << 25), (r2 + [1 << 90, (1 << 90) + 12345], (1 << 32) - 5)):
        norm = PR.Normalizer(len(vals))
        norm.r2, norm.c = list(vals), c
        want = norm.mult(1 << 16)
        hs, ms, ls = zip(*((v >> 84, (v >> 42) & ((1 << 42) - 1), v & ((1 << 42) - 1)) for v in vals))
        t = lambda xs: f'cast(tensor({list(xs)}, "int64"), "int128")'
        (tmp_path / "m.tern").write_text(
            f"import int_params as R\nlet r2 = shl({t(hs)}, 84) + shl({t(ms)}, 42) + {t(ls)}\n"
            f"let (k, s) = R.mult(R.pstate_at(r2, {c}, 1, [0]))\n"
            f"for i in 0..len(k) {{ print(k[i], s[i]) }}\n")
        lines = [f"{k} {s}" for k, s in want]
        for cmd in ([sys.executable, "-m", "tern", str(tmp_path / "m.tern")],
                    [sys.executable, "-m", "tern.compiler", str(tmp_path / "m.tern"), "--run"]):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=ROOT,
                               env={**os.environ, "TERN_PATH": str(ROOT / "examples")})
            assert r.returncode == 0, r.stdout + r.stderr
            assert r.stdout.splitlines() == lines, (cmd, r.stdout)
