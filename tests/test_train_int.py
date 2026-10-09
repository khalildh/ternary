"""Float-free trainer (docs/integer_trainer.md): tern/intref_trainstep.py (the spec) == the builtin
trainer examples/train_int.tern interpreted == compiled, bit for bit (losses, flips, saturations, every
model array, trit accumulators and update statistics; the trainer, examples/train_int_tensor.tern:
tests/test_train_int_tensor.py), and the loss goes down (the trainer)."""

import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phase2 import check_train_int as C  # noqa: E402
from tern import intops_step  # noqa: E402
from tern import intref_bwd as B  # noqa: E402
from tern import intref_init as I  # noqa: E402
from tern import intref_signsgd as PU  # noqa: E402
from tern import intref_trainstep as S  # noqa: E402

native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)
VOCAB = 40


def synthetic(path, n=6000, seed=0):
    """A learnable token stream: a cycle of 16 tokens with 10% random substitutions."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) % 16 + 3
    noise = rng.random(n) < 0.1
    t[noise] = rng.integers(0, VOCAB, noise.sum())
    t.astype("<u2").tofile(path)
    return path


def setup(tmp_path, steps, err_dw, B_=2, T=16, **kw):
    data = synthetic(tmp_path / "tok.bin")
    hp = S.HP(B=B_, T=T, steps=steps, warmup=2, eval_every=steps, eval_windows=B_, seed=3, err_dw=err_dw, **kw)
    m = I.init_model(VOCAB, 32, 2, 4, 48, seed=1)
    return m, hp, C.prepare(tmp_path, m, hp), data


@native
@pytest.mark.parametrize("err_dw,params,extra", [
    (S.ERR_DW_INT8, S.PARAMS_INT, {}), (S.ERR_DW_TERNARY, S.PARAMS_INT, {}), (S.ERR_DW_INT8, S.PARAMS_SIGNSGD, {}),
    (S.ERR_DW_INT8, S.PARAMS_INT, dict(nolag=0, clip=0, scale_group=0)),  # the earlier SR configuration
    (S.ERR_DW_INT8, S.PARAMS_INT, dict(lr=8000000, scale_min=200000))])  # scales held at a floor  # the largest lr the Q24 scales allow
def test_reference_interpreter_compiled_bit_exact(tmp_path, err_dw, params, extra):
    m, hp, out, data = setup(tmp_path, 3, err_dw, params=params, lr_embed=65536, lr_gain=300, lr_scale=20000, **extra)
    ref_log, _, ref_st = C.run_reference(out, m, hp, data, data)
    assert ref_log.count("step") == 3
    for mode in ("interp", "compiled"):
        log = C.strip_timing(C.run_tern(out, data, data, mode, timeout=600, prog=C.PROGS["builtin"]))
        assert log == ref_log, mode
        bad, n = C.compare_models(out / "model_ref.npz", out / "model_out.npz")
        assert not bad and n == 71, (mode, bad)
        assert not C.compare_states(ref_st, out / "state_out.npy"), mode


@native
@pytest.mark.parametrize("params,lr", [(S.PARAMS_INT, 6442451 // 4), (S.PARAMS_SIGNSGD, S.HP.lr)])
def test_loss_decreases(tmp_path, params, lr):
    m, hp, out, data = setup(tmp_path, 30, S.ERR_DW_INT8, B_=4, params=params, lr=lr)
    steps, evals, _ = C.parse_log(C.run_tern(out, data, data, "compiled", timeout=600))
    loss = [s["loss_sum"] / s["tokens"] / 65536 for s in steps]
    assert len(loss) == 30
    assert np.mean(loss[-5:]) < np.mean(loss[:5]) - 0.3, loss
    assert evals[-1]["loss_sum"] < evals[0]["loss_sum"]
    # the saved checkpoint loads as an integer model
    z = np.load(out / "model_out.npz")
    assert z["embed.q"].shape == (VOCAB, 32) and int(z["n_layers"]) == 2


def test_clipping_is_exercised(tmp_path):
    """On the test model the non-ternary gradient norm exceeds 1 (mean loss): gmul < 2^16, as MLX would clip."""
    m, hp, out, data = setup(tmp_path, 3, S.ERR_DW_INT8)
    tr = S.Trainer(m, hp, data)
    for _ in range(2):
        tr.step()
        assert 0 < tr.last_gmul < 1 << 16


def test_scale_grad_and_clip_units():
    # dot = scale dL/dscale: Q19 for q, Q16 for o; dL/dscale in Q16, rounded half away from zero
    assert S.scale_grad(3 << 19, 1 << 24, "q") == 3 << 16 and S.scale_grad(-(3 << 16), 1 << 23, "o") == -(6 << 16)
    assert S.scale_grad(1, 3, "o") == round((1 << 24) / 3) and S.scale_grad(-1, 3, "o") == -round((1 << 24) / 3)
    assert S.scale_grad(1 << 40, 1, "o") == (1 << 31) - 1
    # norm in Q8 of the sum loss: N tokens, mean-loss norm 2 -> factor 1/2
    N = 4
    ge = np.zeros(3, np.int64)
    ge[0] = 2 * N << 20  # embedding unit Q20: a mean-loss gradient of 2
    assert S.clip_gmul(N, ge, [np.zeros(2, np.int64)], np.zeros(1, np.int64)) == 1 << 15
    ge[0] = N << 20  # norm exactly 1: no clipping
    assert S.clip_gmul(N, ge, [], np.zeros(1, np.int64)) == 1 << 16


def test_schedule_shape():
    s = [S.sched(i, 1000, 100) for i in range(1000)]
    assert s[0] == 655 and s[99] == 65536
    assert all(a >= b for a, b in zip(s[100:], s[101:]))
    assert abs(s[550] - 65536 * 0.55) < 200 and s[-1] >= 6554


def test_iqerr8w_unbiased():
    rng = np.random.default_rng(0)
    e = rng.integers(-2**20, 2**20, (30, 5))
    a = rng.integers(1, 2**22, 30)
    mean = np.mean([B.iqerr8w(e, a, 1, c) for c in range(3000)], axis=0)
    u = e * a[:, None]
    exact = 127 * u / np.abs(u).max()
    assert np.abs(mean - exact).max() < 0.06
    assert np.abs(B.iqerr8w(e, a, 1, 0)).max() == 127


def test_placeholder_rules():
    E8 = np.array([[0, 127, -127, 5]], dtype=np.int8)
    n = PU.iupd_embed(E8, np.array([1, -1, 1, 0]), 65536, 1, 2)  # one whole step each
    assert E8.tolist() == [[-1, 127, -127, 5]] and n == 1
    g = np.array([65536, -5], dtype=np.int64)
    assert PU.iupd_gain(g, np.array([3, -2]), 10) == 2 and g.tolist() == [65526, 5]
    assert PU.iupd_scale(100, -7, 30) == 130 and PU.iupd_scale(10, 5, 30) == 1
    assert PU.idot(np.array([3, -5]), np.array([4, 4]), 2) == 3 + -5  # rshr(12, 2) + rshr(-20, 2)


def test_save_imodel_roundtrip(tmp_path):
    from tern.intops import load_imodel

    m = I.init_model(VOCAB, 32, 2, 4, 48, seed=2)
    np.savez(tmp_path / "a.npz", **m)
    intops_step.save_imodel(str(tmp_path / "b.npz"), load_imodel(str(tmp_path / "a.npz")))
    bad, n = C.compare_models(tmp_path / "a.npz", tmp_path / "b.npz")
    assert not bad and n == len(m)
