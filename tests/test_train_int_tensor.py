"""The integer training step written with tensors (examples/int_tensor.tern): the batched forward
(examples/train_forward_int_tensor.tern) saves the training tape of tern/intref_train.py bit for bit,
and the whole trainer (examples/train_int_tensor.tern) prints the same log and saves the same model
and trit-update states as tern/intref_trainstep.py, interpreted and compiled, for every thread count
and device."""

import os
import subprocess
import sys

import numpy as np
import pytest

from test_train_int import native, setup
from phase2 import check_train_int as C  # noqa: E402
from tern import intops_step  # noqa: E402
from tern import intref as R  # noqa: E402
from tern import intref_train as RT  # noqa: E402
from tern import intref_trainstep as S  # noqa: E402
from tern import target  # noqa: E402
from tern.compiler import build  # noqa: E402
from test_int_forward import random_float_model  # noqa: E402

from ternary.paths import ROOT

FWD = ROOT / "examples" / "train_forward_int_tensor.tern"
PROG = C.PROG


def forward_inputs(tmp_path, seed, B, T, vocab=150, **kw):
    m = R.quantize_model(random_float_model(seed, vocab=vocab, **kw))
    np.savez(tmp_path / "m.npz", **m)
    rng = np.random.default_rng(seed + 1)
    tok, tg = rng.integers(0, vocab, (B, T)), rng.integers(0, vocab, (B, T))
    np.save(tmp_path / "tok.npy", tok.reshape(-1))
    np.save(tmp_path / "tg.npy", tg.reshape(-1))
    np.save(tmp_path / "cfg.npy", np.array([T, 1]))
    ref = RT.forward(R.IntModel(m), tok, tg).flat(stored_only=True)
    args = [str(tmp_path / n) for n in ("m.npz", "tok.npy", "tg.npy", "cfg.npy", "tape.npy")]
    return ref, args


def same_tape(path, ref):
    got = intops_step.load_ragged(path)
    return len(got) == len(ref) and all(np.array_equal(a, b) for a, b in zip(got, ref))


def test_forward_tape_interpreter(tmp_path):
    ref, args = forward_inputs(tmp_path, 1, 3, 7)
    r = subprocess.run([sys.executable, "-m", "tern", str(FWD), *args], capture_output=True, text=True, cwd=ROOT,
                       timeout=600)
    assert r.returncode == 0, r.stderr
    assert same_tape(tmp_path / "tape.npy", ref)


@native
@pytest.mark.parametrize("seed,B,T", [(2, 2, 9), (3, 4, 16)])
def test_forward_tape_compiled(tmp_path, seed, B, T):
    ref, args = forward_inputs(tmp_path, seed, B, T)
    build(FWD.read_text(), str(tmp_path / "fwd"), str(FWD))
    envs = [{"TERN_THREADS": "1"}, {"TERN_THREADS": "8"}] + [{"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}] * target.METAL
    for env in envs:
        r = subprocess.run([str(tmp_path / "fwd"), *args], capture_output=True, text=True, cwd=ROOT, timeout=300,
                           env={**os.environ, **env})
        assert r.returncode == 0, r.stderr
        assert same_tape(tmp_path / "tape.npy", ref), env


@native
@pytest.mark.parametrize("err_dw,params,extra", [
    (S.ERR_DW_INT8, S.PARAMS_INT, {}), (S.ERR_DW_TERNARY, S.PARAMS_INT, {}), (S.ERR_DW_INT8, S.PARAMS_SIGNSGD, {}),
    (S.ERR_DW_INT8, S.PARAMS_INT, dict(nolag=0, clip=0, scale_group=0)),
    (S.ERR_DW_INT8, S.PARAMS_INT, dict(lr=8000000, scale_min=200000)),
    (S.ERR_DW_INT8, S.PARAMS_INT, dict(acc_frac=5))])   # the trit accumulators at 5 fractional bits
def test_trainer_bit_exact(tmp_path, err_dw, params, extra):
    m, hp, out, data = setup(tmp_path, 3, err_dw, params=params, lr_embed=65536, lr_gain=300, lr_scale=20000, **extra)
    ref_log, _, ref_st = C.run_reference(out, m, hp, data, data)
    exe = C.build(out / "train_int_tensor", PROG)
    runs = [("interp", None), ("compiled", {"TERN_THREADS": "1"}), ("compiled", {"TERN_THREADS": "8"})]
    if err_dw == S.ERR_DW_INT8 and params == S.PARAMS_INT and not extra:
        # the fused GPU primitives (tgpu_*: tern/rt_tensor_gpu.c, tern/tgpu.py), each step one GPU batch (and
        # without batches: TERN_GPU_BATCH=0), also with every 3rd call left to the tensor ops (TERN_TGPU_SKIP: the
        # fallbacks in the middle of a run, and of a batch) and interpreted (tgpu.py)
        runs += [("compiled", {"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}), ("compiled", {"TERN_DEVICE": "auto"}),
                 ("compiled", {"TERN_DEVICE": "gpu", "TERN_GPU_BATCH": "0"}),
                 ("compiled", {"TERN_DEVICE": "auto", "TERN_GPU_BATCH": "0"}),
                 ("compiled", {"TERN_DEVICE": "gpu", "TERN_TGPU_SKIP": "3"}),
                 ("compiled", {"TERN_DEVICE": "gpu", "TERN_GPU_BATCH": "0", "TERN_TGPU_SKIP": "3"}),
                 ("compiled", {"TERN_DEVICE": "gpu", "TERN_METAL_FUSE": "0"}),
                 ("interp", {"TERN_DEVICE": "gpu", "TERN_TGPU_SKIP": "2"})]
    if err_dw == S.ERR_DW_TERNARY:
        runs += [("compiled", {"TERN_DEVICE": "gpu"}), ("compiled", {"TERN_DEVICE": "gpu", "TERN_TGPU_SKIP": "2"})]
    if not target.METAL:  # (compiled TERN_DEVICE=gpu needs Metal; auto runs on the CPU)
        runs = [(mode, env) for mode, env in runs if mode == "interp" or env.get("TERN_DEVICE") != "gpu"]
    for mode, env in runs:
        log = C.strip_timing(C.run_tern(out, data, data, mode, timeout=600, prog=PROG, exe=exe,
                                        env=None if env is None else {**os.environ, **env}))
        assert log == ref_log, (mode, env)
        bad, n = C.compare_models(out / "model_ref.npz", out / "model_out.npz")
        assert not bad and n == 71, (mode, env, bad)
        assert not C.compare_states(ref_st, out / "state_out.npy"), (mode, env)


@native
def test_trainer_unfused_bit_exact(tmp_path):
    """TERN_FUSE=0 (every tensor op on its own) gives the same training run."""
    import tern.tensor_types as TTY
    m, hp, out, data = setup(tmp_path, 3, S.ERR_DW_INT8)
    ref_log, _, ref_st = C.run_reference(out, m, hp, data, data)
    saved = TTY.FUSE_OFF
    try:
        TTY.FUSE_OFF = True
        exe = C.build(out / "train_int_tensor", PROG)
    finally:
        TTY.FUSE_OFF = saved
    log = C.strip_timing(C.run_tern(out, data, data, "compiled", timeout=600, prog=PROG, exe=exe))
    assert log == ref_log
    assert not C.compare_models(out / "model_ref.npz", out / "model_out.npz")[0]
    assert not C.compare_states(ref_st, out / "state_out.npy")


QSPLIT = ROOT / "examples" / "qerr_split_check.tern"


def test_qerr_split_interpreter():
    """qerr8 / qerr8w / qerr3 test r m < X 2^32 in pieces below 2^48: the same as the earlier r m form, on edge and
    random values (examples/qerr_split_check.tern)."""
    r = subprocess.run([sys.executable, "-m", "tern", str(QSPLIT), "60"], capture_output=True, text=True, cwd=ROOT,
                       timeout=600)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:2] == ["comparison mismatches: 0", "mismatches: 0"], r.stdout


@native
def test_qerr_split_compiled(tmp_path):
    build(QSPLIT.read_text(), str(tmp_path / "qsplit"), str(QSPLIT))
    r = subprocess.run([str(tmp_path / "qsplit"), "400"], capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:2] == ["comparison mismatches: 0", "mismatches: 0"], r.stdout
