"""The hybrid trainer in tern (examples/hybrid_train.tern, hybrid_model.tern, hybrid_kernels.tern: attention with
ternary keys / values + triadic FFNs, float32 gpu kernels) against MLX (triadic/train_memory.py's model through
triadic/hybrid_ref.py) on small shapes: the same initialization and batch give the same loss and gradient (float32
rounding), interpreted == compiled bit for bit; finite differences agree with the gradient (float K / V: the
ternary codes' straight-through gradient is not the function's); AdamW steps track MLX's; a run stopped at a
checkpoint and resumed ends with the same parameters, bit for bit, as one that was not stopped. Fine-tuning (sft):
the weighted loss Σ w ce / max(Σ w, 1) and its gradient against MLX (0 / 1 masks and signed weights), weights 1 equal
to the mean loss bit for bit, AdamW steps of finetune_chat.py's optimizer on padded batches against MLX, and
phase0/finetune_chat.py --dump-batches end to end."""

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from tern.compiler import build  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_train.tern"
on_metal = platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang")
needs_metal = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
SMALL = ["--vocab", "70", "--dim", "32", "--layers", "2", "--heads", "2", "--ffn-dk", "6", "--batch-size", "2",
         "--seq-len", "20"]


def ref(*args):
    r = subprocess.run([sys.executable, "-m", "triadic.hybrid_ref", *map(str, args)], capture_output=True, text=True,
                       timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def setup(d, kv_bits=2, steps=1):
    ref("init", d, *SMALL, "--kv-bits", kv_bits)
    ref("batch", d, "--steps", steps)
    return d


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_train"
    build(PROG.read_text(), p, PROG)
    return p


def run_exe(exe, *args, t=300):
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", str(exe), *map(str, args)], capture_output=True,
                       text=True, timeout=t + 30, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def rel_err(d, a, b):
    out = ref("compare", a, b, d)
    return float(re.search(r"worst rel L2 (\S+)", out).group(1))


@pytest.mark.parametrize("kv_bits", [2, 0])
def test_gradient_matches_mlx(tmp_path, exe, kv_bits):
    d = setup(tmp_path / "m", kv_bits)
    ref("grad", d)
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), "grad", str(d)], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    loss = float(r.stdout.split()[-1])
    assert abs(loss - float(np.load(d / "mlx_loss.npy")[0])) < 1e-5
    assert rel_err(d, d / "tern_grad.npy", d / "mlx_grad.npy") < 1e-5
    interp = np.load(d / "tern_grad.npy")
    assert run_exe(exe, "grad", d) == r.stdout
    assert np.array_equal(np.load(d / "tern_grad.npy").view(np.int32), interp.view(np.int32))   # bit for bit


@needs_metal
def test_finite_differences(tmp_path, exe):
    d = setup(tmp_path / "m", kv_bits=0)
    out = run_exe(exe, "fd", d, "0.002")
    rows = re.findall(r"fd (\S+) grad (\S+) rel", out)
    assert len(rows) == 2 * (2 + 2 * 6)          # two directions per parameter tensor
    for fd, an in rows:
        fd, an = float(fd), float(an)
        assert abs(fd - an) <= 0.01 * abs(an) + 2e-5, (fd, an)


@needs_metal
def test_adamw_steps_track_mlx(tmp_path, exe):
    d = setup(tmp_path / "m", steps=3)
    out = ref("steps", d, 5, "--lr", "0.01", "--warmup", "2", "--total", "5")
    mlx_losses = [float(v) for v in out.split()[2:]]
    tern_losses = [float(v) for v in run_exe(exe, "steps", d, 5, 0.01, 2, 5).split()[2:]]
    assert np.allclose(tern_losses, mlx_losses, atol=1e-5), (tern_losses, mlx_losses)
    assert rel_err(d, d / "tern_params_5.npy", d / "mlx_params_5.npy") < 2e-4


@needs_metal
@pytest.mark.skipif(not (ROOT / "data" / "train.bin").exists(), reason="needs data/train.bin")
def test_checkpoint_resume(tmp_path, exe):
    opts = ["dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "tokens=1280", "ckpt_every=8",
            "eval_tokens=128", f"data={ROOT / 'data'}", "vocab=8192"]   # (vocab=: no tokenizer load)
    a, b = tmp_path / "a", tmp_path / "b"
    run_exe(exe, "train", a, *opts)
    run_exe(exe, "train", b, *opts, "stop=12")
    assert (b / "resume" / "state.npy").exists() and not (b / "params.npy").exists()
    out = run_exe(exe, "train", b, *opts)
    assert "resumed" in out
    assert (a / "params.npy").read_bytes() == (b / "params.npy").read_bytes()
    assert (a / "step_00016" / "params.npy").read_bytes() == (b / "step_00016" / "params.npy").read_bytes()
    va = [ln for ln in (a / "log.txt").read_text().splitlines()]
    vb = [ln for ln in (b / "log.txt").read_text().splitlines() if not ln.startswith("val 12 ")]
    strip = lambda ls: [" ".join(ln.split()[:4]) for ln in ls]       # (the times differ)
    assert strip(va) == strip(vb)
    # the parameters load into MLX's model (triadic/hybrid_ref.py): its loss on tern's batch equals tern's
    ref("batch", a, "--steps", 1)
    ref("grad", a)
    tern_loss = float(run_exe(exe, "grad", a).split()[-1])
    assert abs(tern_loss - float(np.load(a / "mlx_loss.npy")[0])) < 1e-5


@pytest.mark.parametrize("weights", ["mask", "real"])
def test_weighted_gradient_matches_mlx(tmp_path, exe, weights):
    d = setup(tmp_path / "m")
    ref("batch", d, "--weights", weights)
    ref("wgrad", d)
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), "wgrad", str(d)], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    loss = float(r.stdout.split()[-1])
    assert abs(loss - float(np.load(d / "mlx_loss.npy")[0])) < 1e-5 * max(1.0, abs(loss))
    assert rel_err(d, d / "tern_grad.npy", d / "mlx_grad.npy") < 1e-5
    interp = np.load(d / "tern_grad.npy")
    assert run_exe(exe, "wgrad", d) == r.stdout
    assert np.array_equal(np.load(d / "tern_grad.npy").view(np.int32), interp.view(np.int32))


def test_unit_weights_are_the_mean_loss(tmp_path, exe):
    d = setup(tmp_path / "m")
    out = run_exe(exe, "grad", d)
    g = np.load(d / "tern_grad.npy")
    np.save(d / "w.npy", np.ones(np.load(d / "tok.npy").shape, np.float32))
    assert run_exe(exe, "wgrad", d) == out
    assert np.array_equal(np.load(d / "tern_grad.npy").view(np.int32), g.view(np.int32))


def test_sft_steps_match_mlx(tmp_path, exe):
    d = setup(tmp_path / "m")
    ref("sftbatch", d, "--steps", 6, "--lr", "0.01", "--warmup", "2", "--total", "6")
    mlx_losses = [float(v) for v in ref("sft", d, 6).split()[2:]]
    out = run_exe(exe, "sft", d, d / "out")
    tern_losses = [float(v) for v in out.splitlines()[-1].split()[2:]]
    assert np.allclose(tern_losses, mlx_losses, atol=1e-5), (tern_losses, mlx_losses)
    assert rel_err(d, d / "out" / "params.npy", d / "mlx_sft_params_6.npy") < 1e-4
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), "sft", str(d), str(d / "interp"), "2"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    run_exe(exe, "sft", d, d / "comp", 2)
    for f in ("params.npy", "losses.npy"):
        assert (d / "interp" / f).read_bytes() == (d / "comp" / f).read_bytes()


@pytest.mark.skipif(not all((ROOT / "data" / f).exists() for f in ("tokenizer.json", "train.bin",
                                                                    "chat/everyday.train_sft.jsonl")),
                    reason="needs data/tokenizer.json, data/train.bin and data/chat/everyday.train_sft.jsonl")
def test_finetune_chat_batches_in_tern(tmp_path, exe):
    """finetune_chat.py --dump-batches on a tiny train_memory.py run: tern's losses on its batches are MLX's, the
    batches of --dump-only are the training run's, and the result exports to a run directory MLX loads."""
    import json
    run = tmp_path / "run"
    run.mkdir()
    cfg = dict(V=8192, D=32, NL=1, H=2, F=6, KVQ=1, B=2, T=64)
    sys.path.insert(0, str(ROOT))
    from triadic import hybrid_ref
    hybrid_ref.model(cfg).save_weights(str(run / "model.safetensors"))
    (run / "args.json").write_text(json.dumps(dict(
        mixer="attn", ffn="tri", token_codes="", kv_bits=2, ffn_c_init=1.0, dim=32, layers=1, heads=2, tern_p=8,
        dk=16, ffn_dk=6, seq_len=64, lr=0.003, batch_size=2)))
    common = [sys.executable, "-m", "phase0.finetune_chat", "--checkpoint", str(run), "--data",
              "data/chat/everyday.train_sft.jsonl", "--steps", "6", "--batch-size", "2", "--seq-len", "64",
              "--val", "4"]
    for extra in (["--dump-batches", str(tmp_path / "d"), "--name", "ft"],
                  ["--dump-batches", str(tmp_path / "d2"), "--dump-only"]):
        r = subprocess.run(common + extra, capture_output=True, text=True, timeout=600, cwd=ROOT)
        assert r.returncode == 0, r.stderr
    d = tmp_path / "d"
    for f in sorted((d / "batches").iterdir()):
        assert f.read_bytes() == (tmp_path / "d2" / "batches" / f.name).read_bytes()
    assert len(list((d / "batches").iterdir())) == 18
    run_exe(exe, "sft", d, d / "tern")
    tern, mlx = np.load(d / "tern" / "losses.npy"), np.load(d / "mlx_losses.npy")
    assert np.allclose(tern, mlx, atol=1e-4), (tern, mlx)
    ref("export", d / "tern" / "params.npy", d, run, tmp_path / "out")
    from triadic import export_attn
    m, _, _ = export_attn.load(tmp_path / "out")
    assert np.array_equal(hybrid_ref.flatten(cfg, m.parameters()), np.load(d / "tern" / "params.npy"))


AXPY = """
gpu kernel axpy(x: buf[float32], y: buf[float32], a: float32, n: uint32) group 64 {
    let i = global_id()
    if i < n { y[i] = y[i] + a * x[i] }
}
let x = tensor([1.0, 2.0, 3.0], "float32")
let y = zeros("float32", [3])
gpu_batch_begin()
launch(axpy, 1, x, y, 2.0, 3)
launch(axpy, 1, y, y, 0.5, 3)
print(tsum(y))
launch(axpy, 1, x, y, 1.0, 3)
gpu_batch_end()
print(y)
"""


@needs_metal
def test_launches_queued_in_a_batch(tmp_path):
    """launch inside gpu_batch_begin .. gpu_batch_end is queued (TERN_DEVICE=gpu): the same results, in order, and a
    CPU tensor op on a buffer a queued launch writes waits for it."""
    import os
    src = tmp_path / "axpy.tern"
    src.write_text(AXPY)
    exe = tmp_path / "axpy"
    build(AXPY, exe, src)
    env = dict(os.environ, TERN_DEVICE="gpu", TERN_GPU_LOG="1")
    c = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60, env=env)
    assert c.returncode == 0, c.stderr
    assert c.stderr.count("queued") == 3
    r = subprocess.run([sys.executable, "-m", "tern", str(src)], capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert c.stdout == r.stdout == "18.0\n<tensor float32 [3]: [4.0, 8.0, 12.0]>\n"
