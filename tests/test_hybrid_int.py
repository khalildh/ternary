"""The integer-only (float-free) hybrid trainer (examples/hybrid_int_train.tern, hybrid_int_model.tern,
hybrid_int_kernels.tern; docs/integer_hybrid.md) against its spec tern/intref_hybrid.py: over several training steps
on small shapes the reference, the interpreter (tensor code, and the simulation of the gpu kernels with its race and
matrix-unit exactness checks), the compiled program on the CPU and on the GPU (Metal) print the same per-step lines
(loss, saturation counts, clipping factor) and end with the same parameters and rule states (int16 masters, row
scales, momentum, normalizers), bit for bit; one step at the full d192 shape; a run stopped at a checkpoint and
resumed ends bit for bit like one that was not stopped."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_train.tern"
on_metal = target.METAL
needs_metal = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
on_cuda = bool(target.LINUX and target.RUNS_COMPILED and not target.NO_GPU
               and os.environ.get("TERN_REAL_CUDA") == "1" and shutil.which("nvidia-smi"))
needs_cuda = pytest.mark.skipif(not on_cuda, reason="needs an NVIDIA GPU on Linux (TERN_REAL_CUDA=1)")


def device_arch():
    """sm_<major><minor> of GPU 0, which the PTX .target must not exceed (tern/gpuk_ptx.py ARCH)."""
    cc = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                        capture_output=True, text=True, timeout=60).stdout.splitlines()[0].strip()
    return "sm_" + cc.replace(".", "")


SMALL = [70, 32, 2, 2, 6, 1, 2, 20]   # V D NL H F KVQ B T


def make_dir(d, cfg=SMALL, batches=3, seed=0):
    """cfg.npy, random float parameters in the float trainer's flat layout (examples/hybrid_model.tern), random
    batches tok.npy / tgt.npy."""
    d.mkdir(parents=True, exist_ok=True)
    V, D, NL, H, F, _, B, T = cfg
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    np.save(d / "cfg.npy", np.array(cfg, dtype=np.int64))
    np.save(d / "params.npy", np.concatenate(parts).astype(np.float32))
    w = rng.integers(0, V, size=(batches, B * T + 1))
    np.save(d / "tok.npy", w[:, :-1].astype(np.int64))
    np.save(d / "tgt.npy", w[:, 1:].astype(np.int64))
    return d


def reference(d, steps, total, warmup, gain_wd=0, set_gain=()):
    """The reference's step lines and final state (tern/intref_hybrid.py)."""
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup,
                    gain_wd=gain_wd)
    for n, v in set_gain:
        tr.set_gain(n, v)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


def check_state(ref, out):
    for k, v in ref.items():
        got = np.load(out / (k + ".npy")).astype(np.int64).reshape(-1)
        assert np.array_equal(got, np.asarray(v, dtype=np.int64).reshape(-1)), k


def run(cmd, env=None, t=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def lines_of(out):
    return [ln for ln in out.splitlines() if ln.startswith("step ")]


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not (on_metal or on_cuda):
        pytest.skip("needs a GPU: Metal on Apple Silicon, or CUDA on Linux (TERN_REAL_CUDA=1)")
    if on_cuda:  # the PTX .target is fixed when the program is built, not when it runs
        os.environ.setdefault("TERN_PTX_ARCH", device_arch())
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def test_interpreter_matches_reference(tmp_path):
    """The tensor code (TERN_DEVICE=cpu) in the interpreter: 3 steps of a 10-step schedule (warmup 2, so clipping
    and the cosine both act)."""
    d = make_dir(tmp_path / "m")
    lines, state = reference(d, 3, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": "cpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_interpreter_gpu_kernels_match_reference(tmp_path):
    """The gpu kernels in the interpreter's simulation (TERN_DEVICE=gpu: it stops on any race, divergent barrier or
    matrix sum that could leave the exact range)."""
    d = make_dir(tmp_path / "m", seed=1)
    lines, state = reference(d, 2, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_interpreter_gpu_kernels_head_dim_48(tmp_path):
    """The simulation at a head size of 48 (the d192 model's: the attention products' 48-column tiles) and 40 positions
    (two 32-row tiles, the causal masks inside a tile)."""
    d = make_dir(tmp_path / "m", cfg=[70, 96, 1, 2, 6, 1, 2, 40], batches=1, seed=4)
    lines, state = reference(d, 1, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_long_window_large_vocab(tmp_path, device):
    """A window past 256 positions (320: ten 32-row tiles, the causal masks between and inside them; the probabilities'
    sums over more keys) and a vocabulary past 8192 (9000): the tensor code and the gpu kernels' simulation against
    the reference."""
    d = make_dir(tmp_path / "m", cfg=[9000, 32, 1, 2, 6, 4, 1, 320], batches=2, seed=8)
    lines, state = reference(d, 2, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


WIDE = [200, 768, 1, 8, 80, 4, 1, 32]   # the d768 model's width: D 768, 8 heads of 96, F 80 (C rows of 6400)


def test_interpreter_gpu_kernels_wide(tmp_path):
    """The simulation at the d768 width: the norm backward's per-lane arrays over 768 columns and the rule's over the
    cube's rows of F^2 = 6400 (both overflowed before: the simulation stops on an index out of range, the GPU wrote past
    them silently), head size 96."""
    d = make_dir(tmp_path / "m", cfg=WIDE, batches=1, seed=9)
    lines, state = reference(d, 1, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("cfg,steps", [([12000, 96, 2, 2, 8, 4, 1, 1024], 2), (WIDE[:6] + [2, 64], 2)],
                         ids=["T1024-V12000", "d768-F80"])
def test_compiled_long_window_and_wide(tmp_path, exe, device, cfg, steps):
    """Compiled, CPU and GPU: a 1024-token window with a vocabulary past 8192 (the attention products' sums over 1024
    keys, the head's and cross-entropy's over 12000 classes), and the d768 width (F 80)."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=steps, seed=10)
    lines, state = reference(d, steps, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), str(steps), "10", "2"],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_cuda
@pytest.mark.parametrize("cfg,steps", [(SMALL, 3), (WIDE[:6] + [2, 64], 2)], ids=["small", "d768-F80"])
def test_compiled_cuda_bit_identical(tmp_path, exe, cfg, steps):
    """Compiled on an NVIDIA GPU: the same step lines AND the same parameters and rule states as the reference.

    The Metal arms above are skipped off a Mac, so until now the CUDA port was only ever checked on the loss
    it printed. That is the one thing a residency bug cannot disturb: a model array that stops being copied
    back leaves the loss bit-identical, because the loss is computed from values that did make the trip, and
    only the saved parameters go wrong. check_state is what sees it, so the GPU needs its own arm here.

    TERN_GPU_LOG=1 proves the kernels launched. Without that the comparison would pass vacuously whenever the
    GPU path is not taken -- which is the normal state of affairs for the tensor-op trainer on Linux, where
    rt_gpu_route (tern/rt_nogpu.c) always says CPU and only `gpu kernel` launches reach the driver.

    The emitter's default target is sm_90 (tern/gpuk_ptx.py) and the driver rejects PTX above the device, so
    the exe fixture builds for the card the test is actually running on; the .target is fixed at build time,
    so setting TERN_PTX_ARCH for the run would come too late to matter.
    """
    lines, state = reference(make_dir(tmp_path / "ref", cfg=cfg, batches=steps, seed=11), steps, 10, 2)
    for device in ("cpu", "gpu"):
        d = make_dir(tmp_path / device, cfg=cfg, batches=steps, seed=11)
        r = subprocess.run([str(exe), "steps", str(d), str(steps), "10", "2"], capture_output=True, text=True,
                           timeout=900, cwd=ROOT, env=dict(os.environ, TERN_DEVICE=device, TERN_GPU_LOG="1"))
        assert r.returncode == 0, (device, r.stderr[-3000:])
        assert lines_of(r.stdout) == lines, device
        check_state(state, d / "tern")
        assert ("gpu: kernel " in r.stderr) == (device == "gpu"), (device, r.stderr[-2000:])


def test_shape_bounds():
    """The spec's bounds (tern/intref_hybrid.Cfg's proofs) admit the 1024-token d768 model (and its long windows up to
    32768, tests/test_hybrid_long.py) and refuse what they don't cover."""
    IH.Cfg(32768, 768, 12, 8, 80, 4, 4, 1024)
    IH.Cfg(32768, 1024, 12, 8, 90, 4, 16, 1024)
    IH.Cfg(32768, 768, 12, 8, 80, 4, 4, 4096)
    IH.Cfg(131072, 768, 12, 8, 80, 4, 4, 1024)                         # (V <= 2^17; two-level: tests/test_vocab_3_11.py)
    for bad in ([32768, 768, 12, 8, 80, 4, 1, 65536], [32768, 1536, 12, 12, 80, 4, 4, 1024],
                [32768, 768, 12, 8, 96, 4, 4, 1024], [131073, 768, 12, 8, 80, 4, 4, 1024],
                [32768, 768, 12, 8, 80, 4, 64, 1024]):
        with pytest.raises(AssertionError):
            IH.Cfg(*bad)


GEMM_CHECK = ROOT / "tests" / "hybrid_int_gemm_check.tern"
GEMM_OUT = "flush true\nsplit true\nlimbs true\n"


def test_gemm_kernel_simulated():
    """The GEMM kernel (immh) against tensor @ in the simulation: a K past the float accumulators' flush, a K split,
    the pair code's limb rows."""
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    assert run([sys.executable, "-m", "tern", str(GEMM_CHECK)], env) == GEMM_OUT


GEMM_WG_CHECK = ROOT / "tests" / "hybrid_int_gemm_wg_check.tern"


def test_gemm_wg_kernel_simulated():
    """immh_wg (the tiled int32 GEMM WebGPU runs in immh's place) against immh in the simulation: every mode, beta, a K
    split, the limb rows, saturation counts."""
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    lines = run([sys.executable, "-m", "tern", str(GEMM_WG_CHECK)], env).splitlines()
    assert len(lines) == 7 and all(" out true sat true " in ln for ln in lines), lines
    assert all(int(ln.split("(")[1].split()[0]) > 0 for ln in lines if ln.startswith(("mode1", "mode2"))), lines


HELPERS_CHECK = ROOT / "tests" / "hybrid_int_helpers_check.tern"


def helper_inputs(d):
    """udiv / divq / isqrt64 inputs: a in 0..2^62 at every magnitude, b at every magnitude, squares and their
    neighbours, plus the edges that are still exact (b = 0: quotient 0; a = 2^62). Inputs outside the preconditions
    are an error (HELPER_FAILS). div127 / iexp / kdiv / div_small inputs in a3_W.npy, b3_W.npy (want3)."""
    import math
    rng = np.random.default_rng(1)
    a = [int(x) for x in rng.integers(0, 1 << 62, 300, dtype=np.int64) >> rng.integers(0, 62, 300)]
    b = [max(1, int(x)) for x in rng.integers(1, 1 << 62, 300, dtype=np.int64) >> rng.integers(0, 62, 300)]
    for r in [1, 2, 3, 1 << 20, 3037000499 // 2, 2147483647, 2147483648]:
        for v in (r * r - 1, r * r, r * r + 1):
            if 0 <= v < 1 << 62:
                a.append(v)
                b.append(r)
    a += [(1 << 62) - 1, (1 << 62) - 1, 127 << 32, 0, 5]
    b += [1, 3, 1, 7, 5]
    n = len(a)
    a += [7, 1 << 62]                                          # edges: b = 0 (quotient 0, as quot), a = 2^62
    b += [0, 1]
    np.save(d / "a.npy", np.array(a, np.int64))
    np.save(d / "b.npy", np.array(b, np.int64))
    # divr: num in 0..2^62, den > 0 (quotients past 2^20: its udiv fallback), softmax's shape (num < 2^46, quotient
    # <= 2^15); levq: 0 <= a <= M (M < 2^20: the 32-bit path; 2^20, 2^40: udiv's), levels 1..8 and 127
    a2 = a[:n] + [int(x) for x in rng.integers(0, 1 << 46, 300, dtype=np.int64)]
    b2 = b[:n] + [int(x) for x in rng.integers(1 << 31, 1 << 40, 300, dtype=np.int64)]
    c2 = [1] * len(a2)
    for M in [1, 2, 3, 7, 96, 1000, (1 << 20) - 1, 1 << 20, 1 << 40]:
        for L in [1, 2, 3, 4, 8, 127]:
            for x in sorted({0, 1, M // 3, M // 2, M - 1, M} | {int(v) for v in rng.integers(0, M + 1, 20)}):
                if 0 <= x <= M:
                    a2.append(x)
                    b2.append(M)
                    c2.append(L)
    np.save(d / "a2.npy", np.array(a2, np.int64))
    np.save(d / "b2.npy", np.array(b2, np.int64))
    np.save(d / "c2.npy", np.array(c2, np.int64))
    want = []
    for x, y in zip(a[:n], b[:n]):
        want += [x // y, x // y, math.isqrt(x)]
    # int_helpers3: div127 on 0..2^63 at every magnitude; iexp on d <= 0 (past its 0 bound too); kdiv(e, d) with
    # quotients < 2^32 (rnorm_row's e = s + 24 among them); div_small(h, l, d) with 0 < d <= 2^32
    from tern import intref
    A3 = [[int(x) for x in rng.integers(0, (1 << 63) - 1, 300, dtype=np.int64) >> rng.integers(0, 63, 300)]
          + [0, 126, 127, 128, (1 << 63) - 1],
          [-int(x) for x in rng.integers(0, 2000000, 300)] + [0, -1, -45426, -1862465, -1862466, -(1 << 40)], [], []]
    B3 = [[0] * len(A3[0]), [0] * len(A3[1]), [], []]
    A3.append([])
    B3.append([])
    for _ in range(300):
        dv = max(1, int(rng.integers(1, 1 << 62)) >> int(rng.integers(0, 62)))
        e = min(dv.bit_length() - 1 + int(rng.integers(0, 33)), 127)
        if (1 << e) // dv < 1 << 32:
            A3[2].append(e)
            B3[2].append(dv)
    for rms in [1, 2, 3, 1000, (1 << 31) - 1, 1 << 40]:
        A3[2].append(min((rms - 1).bit_length() + 6, 62) + 24)
        B3[2].append(rms)
    for _ in range(300):
        A3[3].append(int(rng.integers(0, 1 << 62)) >> int(rng.integers(0, 62)))
        B3[3].append(max(1, int(rng.integers(1, (1 << 32) + 1)) >> int(rng.integers(0, 32))))
    A3[3] += [0, 1, (1 << 62) - 1]
    B3[3] += [1, 1 << 32, 1 << 32]
    # divp (softmax without divr's fallback): p = ((e << 15) + S / 2) // S for 0 <= e <= S, S from the smallest row sum
    # iexp(0) = 2^30 - 59441 to 8192 keys of it, e at every magnitude and the edges e = 0, S
    for _ in range(600):
        S = int(rng.integers(1073682383, 8192 * 1073682383))
        e = [0, S, S - 1, 1, S // 2][_ % 5] if _ < 50 else int(rng.integers(0, S + 1)) >> int(rng.integers(0, 40))
        A3[4].append((e << 15) + S // 2)
        B3[4].append(S)
    want3 = []
    for w in range(5):
        np.save(d / f"a3_{w}.npy", np.array(A3[w], np.int64))
        np.save(d / f"b3_{w}.npy", np.array(B3[w], np.int64))
        if w == 0:
            want3.append([[x // 127, 0] for x in A3[0]])
        elif w == 1:
            want3.append([[intref.iexp(x), 0] for x in A3[1]])
        elif w == 2:
            want3.append([[(1 << e) // dv, 0] for e, dv in zip(A3[2], B3[2])])
        elif w == 4:
            want3.append([[x // y, 0] for x, y in zip(A3[4], B3[4])])
        else:
            rows = []
            for h, dv in zip(A3[3], B3[3]):
                q = ((h << 64) | (h * 2654435761 % (1 << 64))) // dv
                rows.append([q >> 64, q % (1 << 64) - ((1 << 64) if q % (1 << 64) >= 1 << 63 else 0)])
            want3.append(rows)
    return n, want, want3


# inputs outside a helper's precondition, (which: -1 int_helpers, else int_helpers3's, a, b, the helper's gpu_fail
# code): each must stop the launch with the error, never return a number
HELPER_FAILS = [(-1, 7, -3, 1),                    # udiv / divq: a negative divisor
                (-1, (1 << 63) - 1, 1, 2),         # isqrt64(a >= 2^62): the root's correction loops cannot reach it
                (-1, -5, 1, 2),                    # isqrt64(a < 0)
                (0, -1, 0, 3),                     # div127(a < 0)
                (1, 5, 0, 4),                      # iexp(d > 0)
                (2, 100, 1, 5), (2, 40, 0, 5),     # kdiv: a quotient >= 2^32, d = 0
                (3, 1, 0, 6), (3, 1, (1 << 32) + 1, 6)]   # div_small: d = 0, d > 2^32


def helper_fail_inputs(d, a, b):
    np.save(d / "fa.npy", np.array([a, 3, a], np.int64))   # (a valid input between: only the bad ones fail)
    np.save(d / "fb.npy", np.array([b, 1, b], np.int64))


def check_helpers(d, n, want, want3):
    o = np.load(d / "o.npy")
    assert list(o[:3 * n]) == want
    assert list(o[3 * n:3 * n + 6]) == [0, 0, 2, 1 << 62, 1 << 62, 1 << 31]   # (b = 0: quotient 0; isqrt64(7) = 2)
    a2, b2, c2 = (np.load(d / f).tolist() for f in ("a2.npy", "b2.npy", "c2.npy"))
    o2 = np.load(d / "o2.npy").reshape(-1, 2).tolist()
    assert [r[0] for r in o2] == [x // y for x, y in zip(a2, b2)]
    lev = [(r[1], (2 * L * x + M) // (2 * M)) for r, x, M, L in zip(o2, a2, b2, c2) if 0 <= x <= M and L > 1]
    assert len(lev) > 300 and all(g == w for g, w in lev)
    for w in range(5):
        got = np.load(d / f"o3_{w}.npy").reshape(-1, 2).tolist()
        assert got == want3[w], w


def fails_with(cmd, env, which, code):
    """cmd stops with the helper's gpu_fail error of its kernel, before printing a result."""
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT, env=dict(os.environ, **env))
    kernel = which if isinstance(which, str) else "int_helpers" if which < 0 else "int_helpers3"
    assert r.returncode != 0 and "not reached" not in r.stdout, (r.stdout, r.stderr[-2000:])
    assert (f"gpu kernel hybrid_int_kernels.{kernel}: gpu_fail({code}) (a broken precondition: no exact result)"
            in r.stderr), r.stderr[-2000:]


def test_int_helpers_simulated(tmp_path):
    """The kernels' integer helpers exact in their domain (float estimates corrected to the floor quotient / root,
    the exact divisions and roots of the parameter rule), and an error outside it: no silent fallback value."""
    n, want, want3 = helper_inputs(tmp_path)
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    assert run([sys.executable, "-m", "tern", str(HELPERS_CHECK), str(tmp_path)], env) == "ok\n"
    check_helpers(tmp_path, n, want, want3)
    for which, a, b, code in HELPER_FAILS:
        helper_fail_inputs(tmp_path, a, b)
        fails_with([sys.executable, "-m", "tern", str(HELPERS_CHECK), str(tmp_path), "fail", str(which)], env, which,
                   code)
    fails_with([sys.executable, "-m", "tern", str(HELPERS_CHECK), str(tmp_path), "codes"], env, "codes", 2)
    assert not (tmp_path / "saved.npy").exists()


@needs_metal
def test_int_helpers_compiled(tmp_path):
    """The same compiled, on Metal: the same integers, and a broken precondition stops the program with the same
    error (the launch's status words, read when the GPU is waited for), outside and inside a GPU batch."""
    n, want, want3 = helper_inputs(tmp_path)
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    exe = tmp_path / "helpers_check"
    old = os.environ.get("TERN_PATH")
    os.environ["TERN_PATH"] = env["TERN_PATH"]
    try:
        build(HELPERS_CHECK.read_text(), exe, HELPERS_CHECK)
    finally:
        if old is None:
            del os.environ["TERN_PATH"]
        else:
            os.environ["TERN_PATH"] = old
    assert run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), str(tmp_path)], env) == "ok\n"
    check_helpers(tmp_path, n, want, want3)
    for which, a, b, code in HELPER_FAILS:
        helper_fail_inputs(tmp_path, a, b)
        fails_with(["perl", "-e", "alarm 120; exec @ARGV", str(exe), str(tmp_path), "fail", str(which)], env, which,
                   code)
    fails_with(["perl", "-e", "alarm 120; exec @ARGV", str(exe), str(tmp_path), "codes"], env, "codes", 2)
    assert not (tmp_path / "saved.npy").exists()   # (the trainer's kernel in a GPU batch: stopped at its end)


@needs_metal
def test_gemm_kernel_compiled(tmp_path):
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    exe = tmp_path / "gemm_check"
    old = os.environ.get("TERN_PATH")
    os.environ["TERN_PATH"] = env["TERN_PATH"]
    try:
        build(GEMM_CHECK.read_text(), exe, GEMM_CHECK)
    finally:
        if old is None:
            del os.environ["TERN_PATH"]
        else:
            os.environ["TERN_PATH"] = old
    assert run([str(exe)], env) == GEMM_OUT


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu", "auto"])
def test_compiled_matches_reference(tmp_path, exe, device):
    """Compiled: the tensor code on the CPU, the gpu kernels on Metal (one GPU batch per step), and `auto`."""
    d = make_dir(tmp_path / "m", seed=2)
    lines, state = reference(d, 3, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_compiled_profile_hooks(tmp_path, exe):
    """The profiling hooks (docs/gpu_training.md "Profiling the hybrid trainer") change no result: TERN_GPU_BATCH_PROF=3
    (every kernel in its own command buffer, timed per kernel, grid and tern call site) and TERN_GPU_BATCH_WHY=1 (each
    batch wait's call site); without the profile a step is one batch (one wait per step)."""
    d = make_dir(tmp_path / "m", seed=2)
    lines, state = reference(d, 3, 10, 2)
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2"]
    env = dict(os.environ, TERN_DEVICE="gpu", TERN_GPU_BATCH_PROF="3")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert lines_of(r.stdout) == lines
    check_state(state, d / "tern")
    assert any(ln.startswith("hybrid_int_kernels.immh[") and "@" in ln and " ops " in ln for ln in r.stderr.splitlines())
    env = dict(os.environ, TERN_DEVICE="gpu", TERN_GPU_BATCH_WHY="1")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert lines_of(r.stdout) == lines
    waits = [ln for ln in r.stderr.splitlines() if ln.startswith("tern: batch wait at line")]
    assert len(waits) == 3, waits


def test_gains_no_weight_decay_by_default(tmp_path):
    """The spec: weight decay (lr / 10) on the matrices, not on the RMSNorm gains (gain_wd=1: on both). With zero
    gradients only the decay moves a parameter."""
    d = make_dir(tmp_path / "m", seed=3)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    for gwd in (0, 1):
        tr = IH.Trainer(cfg, par, steps=10, warmup=1, gain_wd=gwd)
        before = tr.params()
        G = {n: np.zeros(tr.st[n].P.shape, np.int64) for n in tr.st}
        G.update({n: G[n].reshape(-1) for n in IH.gain_names(cfg)})
        tr.update(G, 1)
        after = tr.params()
        for n in IH.gain_names(cfg):
            same = np.array_equal(before[n], after[n])
            assert same == (gwd == 0), (gwd, n)
            if gwd:
                assert (np.abs(after[n]) <= np.abs(before[n])).all() and (np.abs(after[n]) < np.abs(before[n])).any()
        assert not np.array_equal(before["0.qkv"], after["0.qkv"])      # (the matrices decay either way)


def test_set_gain_spec(tmp_path):
    """Trainer.set_gain: the vector set to round(v 2^16), a fresh rule state (momentum 0, normalizer and step 0)."""
    d = make_dir(tmp_path / "m", seed=3)
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), steps=10, warmup=2)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    tr.step(toks[0], tgts[0])
    assert tr.st["0.ga"].t == 1 and tr.st["0.ga"].m.any()
    tr.set_gain("0.ga", 0.25)
    st = tr.st["0.ga"]
    assert (tr.g("0.ga") == 16384).all() and st.t == 0 and not st.m.any() and st.norm.c == 0
    assert tr.st["0.gm"].t == 1


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_gain_wd_and_set_gain(tmp_path, exe, device):
    """gain_wd=1 (the gains decayed, the old rule) and set_gain= (in steps mode on the initial parameters) match the
    spec's Trainer(gain_wd=1) and Trainer.set_gain, bit for bit."""
    d = make_dir(tmp_path / "m", seed=2)
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR)]
    lines0, state0 = reference(d, 3, 10, 2)
    lines, state = reference(d, 3, 10, 2, gain_wd=1)
    assert not np.array_equal(state0["1.gm"], state["1.gm"])
    out = run(cmd + ["gain_wd=1", "out=wd"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "wd")
    lines, state = reference(d, 3, 10, 2, set_gain=[("0.ga", 0.25), ("gf", 1.5)])
    out = run(cmd + ["set_gain=0.ga:0.25,gf:1.5", "out=sg"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "sg")


@needs_metal
def test_gain_wd_kept_and_set_gain_on_resume(tmp_path, exe):
    """A wsd run keeps gain_wd in sched.npy (entry 8) across resumes; an older 8-entry sched.npy resumes without gain
    decay (with a note) and gets the entry; set_gain= on a resume in a copied run dir resets that gain's optimizer
    state only (its step count restarts)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(7)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=128",
            f"data={data}", "sched=wsd", "warmup_tokens=128", "ckpt_every=3"]
    env = {"TERN_DEVICE": "gpu"}
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "train"]
    a, b = tmp_path / "a", tmp_path / "b"
    run(cmd + [str(a), "tokens=384", "gain_wd=1"] + opts, env)               # 6 steps
    assert np.load(a / "sched.npy").tolist()[8] == 1
    b.mkdir()
    for f in ("cfg.npy", "sched.npy", "resume.npy"):
        shutil.copy(a / f, b / f)
    shutil.copytree(a / "resume_00006", b / "resume_00006")
    np.save(b / "sched.npy", np.load(a / "sched.npy")[:8])                  # (as written before gain_wd=)
    out = run(cmd + [str(a), "tokens=448", f"data={data}", "eval_tokens=128"], env)
    assert "gain decay on" in out and np.load(a / "sched.npy").tolist()[8] == 1
    out = run(cmd + [str(b), "tokens=448", "set_gain=0.ga:0.25", f"data={data}", "eval_tokens=128"], env)
    assert "resumed" in out and "note: sched.npy predates gain_wd=" in out and "gain decay off" in out
    assert "set_gain: 0.ga = 16384" in out
    assert np.load(b / "sched.npy").tolist()[8] == 0 and np.load(b / "sched.npy").tolist()[7] == 7
    assert np.load(b / "step_00007" / "0.ga.ct.npy")[1] == 1 and np.load(b / "step_00007" / "0.gm.ct.npy")[1] == 7
    assert np.load(a / "step_00007" / "0.ga.ct.npy")[1] == 7
    assert not np.array_equal(np.load(a / "step_00007" / "1.gm.npy"), np.load(b / "step_00007" / "1.gm.npy"))


@needs_metal
def test_full_size_step(tmp_path, exe):
    """One step at the trained shape (vocab 8192, dim 192, 4 layers, F 40, 8 x 256 tokens) on the GPU: the formats'
    bounds at full size (the head's 8192-term sums, the cube's 1600-term pair code, the K splits of the dW products)."""
    d = make_dir(tmp_path / "m", cfg=[8192, 192, 4, 4, 40, 1, 8, 256], batches=1, seed=3)
    lines, state = reference(d, 1, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_two_trit_kv_interpreter(tmp_path, device):
    """KVQ = 4 (K and V in -4..4 times max |z| / 4 per head vector: two balanced trits per entry): the tensor code
    and the gpu kernels' simulation against the reference."""
    d = make_dir(tmp_path / "m", cfg=SMALL[:5] + [4] + SMALL[6:], seed=5)
    lines, state = reference(d, 2, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_two_trit_kv_compiled(tmp_path, exe):
    """KVQ = 4 compiled on Metal; and the levels differ from ternary (KVQ 1: the losses change)."""
    d = make_dir(tmp_path / "m", cfg=SMALL[:5] + [4] + SMALL[6:], seed=6)
    lines, state = reference(d, 3, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
    d1 = make_dir(tmp_path / "t", seed=6)
    assert reference(d1, 3, 10, 2)[0] != lines


@needs_metal
def test_checkpoint_resume(tmp_path, exe):
    """train mode on a synthetic token stream: a run stopped at a checkpoint and resumed writes the same checkpoints,
    log lines and final state, bit for bit, as one that was not stopped."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(4)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "tokens=1280", "ckpt_every=8",
            "eval_tokens=128", f"data={data}"]
    a, b = tmp_path / "a", tmp_path / "b"
    env = {"TERN_DEVICE": "gpu"}
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "train"]
    run(cmd + [str(a)] + opts, env)
    run(cmd + [str(b)] + opts + ["stop=12"], env)
    assert (b / "resume.npy").exists() and not (b / "step_00020").exists()
    out = run(cmd + [str(b)] + opts, env)
    assert "resumed" in out
    for step in ("step_00016", "step_00020"):
        fa = sorted(p.name for p in (a / step).iterdir())
        assert fa == sorted(p.name for p in (b / step).iterdir()) and len(fa) == 6 * 9 + 5 * 5
        for f in fa:
            assert (a / step / f).read_bytes() == (b / step / f).read_bytes(), (step, f)
    strip = lambda ls: [" ".join(ln.split()[:4]) for ln in ls]       # (the times differ)
    va = (a / "log.txt").read_text().splitlines()
    vb = [ln for ln in (b / "log.txt").read_text().splitlines() if not ln.startswith("val 12 ")]
    assert strip(va) == strip(vb)
    assert len(list(b.glob("resume_*"))) == 1                     # older resume states are removed


def crash_run(tmp_path, cmd, opts, env, fail, last):
    """A run whose step `fail` hits a broken precondition (fail_test=): it stops with the gpu_fail error, writes
    RUN/crash.json and RUN/crash_NNNNN/ (the state at the failure), and leaves resume.npy and the checkpoints as the
    last good checkpoint (step `last`) left them. Returns the run dir and the report."""
    import json
    b = tmp_path / "b"
    r = subprocess.run(cmd + [str(b)] + opts + [f"fail_test={fail}"], capture_output=True, text=True, timeout=1200,
                       cwd=ROOT, env=dict(os.environ, **env))
    assert r.returncode != 0, r.stdout[-2000:]
    assert "gpu kernel hybrid_int_kernels.int_helpers3: gpu_fail(4)" in r.stderr, r.stderr[-2000:]
    assert list(np.load(b / "resume.npy")) == [last]
    assert sorted(p.name for p in b.glob("resume_*")) == [f"resume_{last:05d}"]
    assert not any(int(p.name[5:]) > last for p in b.glob("step_*"))       # no checkpoint after the failure
    rep = json.loads((b / "crash.json").read_text())
    assert rep["step"] == fail and rep["kernel"] == "hybrid_int_kernels.int_helpers3" and rep["code"] == 4
    assert rep["error"].startswith("gpu kernel hybrid_int_kernels.int_helpers3: gpu_fail(4)")
    assert rep["phase"] == "step" and rep["last_checkpoint"]["resume_step"] == last
    assert rep["last_checkpoint"]["dir"] == str(b / f"resume_{last:05d}")
    assert len(rep["data"]["window_starts"]) == 2 and isinstance(rep["data"]["prng_before"], int)
    dump = b / f"crash_{fail:05d}"
    assert rep["state_dump"]["dir"] == str(dump) and rep["state_dump"]["complete"] is True
    assert "update is applied" in rep["state_dump"]["when"]
    names = sorted(p.name for p in dump.iterdir())
    assert names == sorted([p.name for p in (b / f"step_{last:05d}").iterdir()] + ["crash.json"])
    return b, rep


def test_crash_report_simulated(tmp_path):
    """The same in the interpreter's simulation of the gpu kernels: the same error, report and dump."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(4)
    rng.integers(0, 70, 3000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 1000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "tokens=192", "ckpt_every=1",
            "eval_tokens=64", f"data={data}"]
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    crash_run(tmp_path, [sys.executable, "-m", "tern", str(PROG), "train"], opts, env, 2, 1)


@needs_metal
def test_crash_report(tmp_path, exe):
    """A broken precondition in step 11 of a run checkpointed every 8 steps: the error, RUN/crash.json with the step,
    kernel, code, last good checkpoint and replay data, the state dump RUN/crash_00011/ (not a resume point: branch=
    refuses it), resume.npy and the checkpoints untouched. The replay (the same command again) fails the same way with
    the same report and the same dump, bit for bit; without the broken input the run resumes from step 8 and ends
    with the same checkpoints as a run that never failed."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(4)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "tokens=1280", "ckpt_every=8",
            "eval_tokens=128", f"data={data}"]
    env = {"TERN_DEVICE": "gpu"}
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "train"]
    b, rep = crash_run(tmp_path, cmd, opts, env, 11, 8)
    dump = b / "crash_00011"
    first = {p.name: p.read_bytes() for p in dump.iterdir()}
    resume_bytes = (b / "resume.npy").read_bytes()
    r = subprocess.run(cmd + [str(tmp_path / "c")] + opts + [f"branch={dump}"], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode != 0 and "a crash dump (RUN/crash_NNNNN), not a resume point" in r.stderr, r.stderr[-2000:]
    _, rep2 = crash_run(tmp_path, cmd, opts, env, 11, 8)                  # the replay: the same failure, bit for bit
    assert rep2["last_checkpoint"].pop("session_start_step") == 8 and rep["last_checkpoint"].pop("session_start_step") == 0
    assert rep2 == rep
    assert {p.name: p.read_bytes() for p in dump.iterdir() if p.name != "crash.json"} == \
        {k: v for k, v in first.items() if k != "crash.json"}
    assert (b / "resume.npy").read_bytes() == resume_bytes
    out = run(cmd + [str(b)] + opts, env)                                   # resumed from the last good checkpoint
    assert "resumed" in out and "at step 8" in out
    a = tmp_path / "a"
    run(cmd + [str(a)] + opts, env)
    for step in ("step_00016", "step_00020"):
        for f in sorted(p.name for p in (a / step).iterdir()):
            assert (a / step / f).read_bytes() == (b / step / f).read_bytes(), (step, f)


@needs_metal
def test_kvq_default_finetune_merge_eval(tmp_path, exe):
    """New runs default to the two-trit cache (cfg KVQ 4; kvq=1 keeps ternary); from= fine-tunes a checkpoint (its
    cfg, a new schedule); eval reproduces a checkpoint's logged val loss; merge: X with itself is X, and base + dA + dB
    with B = base (every group at 100%) is A, bit for bit."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(5)
    rng.integers(0, 70, 20000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 3000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=128", f"data={data}"]
    env = {"TERN_DEVICE": "gpu"}
    cap = ["perl", "-e", "alarm 300; exec @ARGV", str(exe)]
    base, t1, a = tmp_path / "base", tmp_path / "t1", tmp_path / "a"
    run(cap + ["train", str(base), "tokens=640"] + shape + common, env)
    run(cap + ["train", str(t1), "tokens=64", "kvq=1"] + shape + common, env)
    assert list(np.load(base / "cfg.npy")) == [70, 32, 2, 2, 6, 4, 2, 32]
    assert np.load(t1 / "cfg.npy")[5] == 1
    ck = base / "step_00010"
    run(cap + ["train", str(a), f"from={ck}", "tokens=320", "seed=3"] + common, env)
    assert np.array_equal(np.load(a / "cfg.npy"), np.load(base / "cfg.npy"))
    val = [ln.split() for ln in (base / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap + ["ev" + "al", str(ck)] + common, env)
    assert float(out.split()[-1]) == float(val)
    fa = a / "step_00005"
    for name, srcs, w, want in (("self", [ck, ck, ck], [], ck),
                                ("ta", [ck, fa, ck], ["emb=100", "att=100", "ffn=100", "gain=100"], fa)):
        run(cap + ["merge", str(tmp_path / name)] + [str(s) for s in srcs] + w, env)
        for f in want.glob("*.npy"):
            if not f.name.endswith((".m.npy", ".r2hi.npy", ".r2lo.npy", ".ct.npy")):
                assert np.array_equal(np.load(tmp_path / name / f.name), np.load(f)), (name, f.name)


def same_files(a, b):
    fa = sorted(p.name for p in a.iterdir())
    assert fa == sorted(p.name for p in b.iterdir()) and fa, (a, b)
    for f in fa:
        assert (a / f).read_bytes() == (b / f).read_bytes(), (a, f)


@needs_metal
@pytest.mark.parametrize("cq", [[], ["codeq=45"]])
def test_wsd_extend_and_branch(tmp_path, exe, cq):
    """sched=wsd (warmup-stable-decay): a stable run stopped and resumed with a larger tokens= ends bit for bit like one
    trained with that tokens= from the start (checkpoints, log); a decay branched from a stable checkpoint (step_NNNNN:
    the data PRNG replayed; resume_NNNNN: its saved state) into a new run equals the run trained with that decay at its
    end, and the parent run is left alone."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(6)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "ckpt_every=4", "eval_tokens=128",
            f"data={data}", "sched=wsd", "warmup_tokens=192"] + cq
    env = {"TERN_DEVICE": "gpu"}
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "train"]
    a, b, c, d, e = (tmp_path / x for x in "abcde")
    run(cmd + [str(a), "tokens=1280"] + opts, env)                          # 20 steps of 64 tokens, stable
    run(cmd + [str(b), "tokens=768"] + opts, env)                           # 12 steps ...
    run(cmd + [str(e), f"branch={b / 'resume_00012'}", "decay_tokens=512", "ckpt_every=4", "eval_tokens=128", f"data={data}"], env)
    out = run(cmd + [str(b), "tokens=1280"] + opts, env)                    # ... extended to 20
    assert "resumed" in out
    for step in ("step_00016", "step_00020"):
        same_files(a / step, b / step)
    strip = lambda p: [" ".join(ln.split()[:4]) for ln in p.read_text().splitlines() if not ln.startswith(("val 12 ", "train 12 "))]
    assert strip(a / "log.txt") == strip(b / "log.txt")
    run(cmd + [str(c), "tokens=1280", "decay_tokens=512"] + opts, env)      # decayed over steps 13..20
    a_files = sorted(p.name for p in a.iterdir())
    run(cmd + [str(d), f"branch={a / 'step_00012'}", "decay_tokens=512", "ckpt_every=4", "eval_tokens=128", f"data={data}"], env)
    assert sorted(p.name for p in a.iterdir()) == a_files
    for step in ("step_00016", "step_00020"):
        same_files(c / step, d / step)
        same_files(c / step, e / step)
        assert (a / step / "E.npy").read_bytes() != (c / step / "E.npy").read_bytes()
    sc = np.load(d / "sched.npy").tolist()
    assert sc == np.load(c / "sched.npy").tolist() and sc[:2] == [1, 3] and sc[4:] == [8, 6554, 0, 20, 0]
    cfg = np.load(a / "cfg.npy").tolist()
    assert np.load(d / "cfg.npy").tolist() == cfg and (len(cfg) == 9 and cfg[8] == 45) == bool(cq)
