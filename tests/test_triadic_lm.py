"""examples/triadic_lm.tern (the all-triadic language model, float32, token by token) against MLX
(triadic/train_memory.py's LM): a randomly initialized model with ternary codes and one with float codes
is exported with triadic/export_lm.py; tern's greedy tokens equal MLX's and its logits agree to float32
rounding; interpreted and compiled output are identical. Online cube writes (`triadic_lm DIR learn ...`)
equal the numpy reference on MLX's per-token pieces (losses and the written cube). Integer memories
(TRIADIC_INT=16: int32 cubes, take_wsum / scatter_wadd, stochastic rounding) stay within 0.01 of float, the
same in both implementations; with int8 projections too (TRIADIC_W8=1) within 0.1. The integer-only model
(examples/triadic_lm_int.tern, no floats in the forward) within 0.1 of float, the same in both implementations;
its integer cube writes learn new text."""

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from tern.compiler import build  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "triadic_lm.tern"
needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def make_run(tmp, tern, levels=1):
    """A small random all-triadic model saved like train_memory.py --save (levels: code levels per sign)."""
    sys.path.insert(0, str(ROOT))
    import triadic.train_memory as T
    from phase0.model import ModelConfig
    args = {"mixer": "tri-tern" if tern else "tri", "ffn": "tri-tern" if tern else "tri", "token_codes": "all-embed",
            "thresh": 1.0 if tern else 0.0, "ffn_c_init": 1.0, "dim": 64, "layers": 2, "heads": 2, "dk": 8,
            "ffn_dk": 12, "tern_p": 8, "code_levels": levels}
    if levels > 1:
        args["thresh"] = 0.5
    T.THRESH, T.C_INIT, T.LEVELS = args["thresh"], 1.0, levels
    mx.random.seed(3)
    m = T.LM(ModelConfig(vocab_size=8192, dim=64, n_layers=2, n_heads=2, ffn_dim=160, compute_dtype="float32"),
             args["mixer"], 8, 8, args["ffn"], 12, "all-embed")
    for layer in m.layers:  # a cube with some weight, so the FFN matters at init
        layer.mlp.C = mx.random.normal(layer.mlp.C.shape) * 0.05
    T.LEVELS = 1
    run = tmp / "run"
    run.mkdir()
    m.save_weights(str(run / "model.safetensors"))
    (run / "args.json").write_text(json.dumps(args))
    return run


@pytest.mark.parametrize("tern", [True, False])
def test_tern_matches_mlx(tmp_path, tern):
    import triadic.export_lm as X
    out = tmp_path / "out"
    X.export(make_run(tmp_path, tern), out, prompt=np.random.default_rng(1).integers(0, 8192, 12), new=6)
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(out), "6"], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    same, err = X.compare(out)
    assert same == 6 and err < 1e-4, (same, err)
    interp_logits = np.load(out / "tern_logits.npy")
    if not needs_arm64.args[0]:
        exe = tmp_path / "triadic_lm"
        build(PROG.read_text(), exe, PROG)
        c = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), str(out), "6"], capture_output=True,
                           text=True, timeout=180)
        assert c.returncode == 0, c.stderr
        assert c.stdout == r.stdout
        assert np.array_equal(np.load(out / "tern_logits.npy"), interp_logits)   # bit for bit


def test_cube_writes_match_reference(tmp_path):
    import triadic.export_lm as X
    out = tmp_path / "out"
    run = make_run(tmp_path, True)
    X.export(run, out, prompt=np.arange(4), new=1)
    rng = np.random.default_rng(4)
    new, old = rng.integers(0, 50, (2, 8)), rng.integers(0, 50, (2, 8))  # a small vocabulary: learnable
    ref, C = X.learn_ref(run, out, 0.5, 2, new, old)
    argv = [str(out), "learn", str(out / "new.npy"), str(out / "old.npy"), "0.5", "2"]
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), *argv], capture_output=True, text=True, timeout=900,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    got = np.load(out / "tern_learn.npy")
    assert np.abs(got - ref).max() < 1e-4, (got, ref)
    assert np.abs(np.load(out / "tern_c.npy") - C).max() < 1e-5
    assert got[4] < got[0] - 0.1                     # the new text was learned
    if not needs_arm64.args[0]:
        exe = tmp_path / "triadic_lm"
        build(PROG.read_text(), exe, PROG)
        c = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                           timeout=400)
        assert c.returncode == 0, c.stderr
        assert c.stdout == r.stdout
        assert np.array_equal(np.load(out / "tern_learn.npy"), got)


def test_integer_memories(tmp_path):
    import os
    import triadic.export_lm as X
    out = tmp_path / "out"
    run = make_run(tmp_path, True)
    X.export(run, out, prompt=np.arange(4), new=1)
    rng = np.random.default_rng(6)
    np.save(out / "new.npy", rng.integers(0, 50, (2, 8)))
    np.save(out / "old.npy", rng.integers(0, 50, (1, 8)))
    argv = [str(out), "learn", str(out / "new.npy"), str(out / "old.npy"), "0.5", "1"]

    def tern(f):
        r = subprocess.run([sys.executable, "-m", "tern", str(PROG), *argv], capture_output=True, text=True,
                           timeout=900, cwd=ROOT, env={**os.environ, "TRIADIC_INT": str(f)})
        assert r.returncode == 0, r.stderr
        return r.stdout, np.load(out / "tern_learn.npy")
    _, flt = tern(0)
    os.environ["TRIADIC_W8"] = "1"
    try:
        _, w8 = tern(16)
    finally:
        del os.environ["TRIADIC_W8"]
    assert np.abs(w8 - flt).max() < 0.1, (w8, flt)
    text, got = tern(16)
    assert np.abs(got - flt).max() < 0.01, (got, flt)
    assert got[2] < got[0] - 0.05                    # learned with integer writes
    if not needs_arm64.args[0]:
        exe = tmp_path / "triadic_lm"
        build(PROG.read_text(), exe, PROG)
        c = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                           timeout=400, env={**os.environ, "TRIADIC_INT": "16"})
        assert c.returncode == 0, c.stderr
        assert c.stdout == text
        assert np.array_equal(np.load(out / "tern_learn.npy"), got)   # bit for bit


INT_PROG = ROOT / "examples" / "triadic_lm_int.tern"


def test_integer_only_model(tmp_path):
    import triadic.export_lm as X
    out = tmp_path / "out"
    run = make_run(tmp_path, True)
    X.export(run, out, prompt=np.arange(4), new=1)
    seqs = np.random.default_rng(7).integers(0, 8192, (2, 12))
    np.save(out / "seqs.npy", seqs)
    m, _ = X.load(run)
    want = X.seq_losses(m, seqs)
    r = subprocess.run([sys.executable, "-m", "tern", str(INT_PROG), str(out), "eval", str(out / "seqs.npy")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    got = float(r.stdout.split("mean loss ")[1].split()[0])
    assert abs(got - want) < 0.1, (got, want)
    if not needs_arm64.args[0]:
        exe = tmp_path / "triadic_lm_int"
        build(INT_PROG.read_text(), exe, INT_PROG)
        c = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), str(out), "eval", str(out / "seqs.npy")],
                           capture_output=True, text=True, timeout=400)
        assert c.returncode == 0, c.stderr
        assert c.stdout == r.stdout


def test_integer_only_learning(tmp_path):
    import triadic.export_lm as X
    out = tmp_path / "out"
    run = make_run(tmp_path, True)
    X.export(run, out, prompt=np.arange(4), new=1)
    rng = np.random.default_rng(4)
    np.save(out / "new.npy", rng.integers(0, 50, (2, 8)))
    np.save(out / "old.npy", rng.integers(0, 50, (1, 8)))
    argv = [str(out), "learn", str(out / "new.npy"), str(out / "old.npy"), "1.0", "1"]
    r = subprocess.run([sys.executable, "-m", "tern", str(INT_PROG), *argv], capture_output=True, text=True,
                       timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    before = float(lines[0].split("new ")[1].split()[0])
    after = float(lines[-1].split("after: new ")[1].split()[0])
    assert after < before - 0.1, r.stdout
    if not needs_arm64.args[0]:
        exe = tmp_path / "triadic_lm_int"
        build(INT_PROG.read_text(), exe, INT_PROG)
        c = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                           timeout=400)
        assert c.returncode == 0, c.stderr
        assert c.stdout == r.stdout


TOKENIZER = ROOT / "data" / "tokenizer.json"


@needs_arm64
@pytest.mark.skipif(not TOKENIZER.exists(), reason="needs data/tokenizer.json")
def test_teach_a_story(tmp_path):
    """`triadic_lm DIR teach`: writing a story into the last cube lowers its loss (compiled; BPE in tern)."""
    import triadic.export_lm as X
    out = tmp_path / "out"
    run = make_run(tmp_path, True)
    X.export(run, out, prompt=np.arange(4), new=1)
    exe = tmp_path / "triadic_lm"
    build(PROG.read_text(), exe, PROG)
    story = "Zib the purple dragon lived in a castle of ice. Zib ate green apples."
    # GC stress pinned off: collecting on every allocation while tern parses the 8192-token tokenizer.json takes
    # minutes; the memory's code is stress-tested by the tests above (tern/README.md, tests/conftest.py "pinned")
    import os
    c = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), str(out), "teach", story, "0.5", "3",
                        "Zib the purple", str(TOKENIZER)], capture_output=True, text=True, timeout=700,
                       env={**os.environ, "TERN_GC_STRESS": "0"})
    assert c.returncode == 0, c.stderr
    losses = [float(line.split("story loss ")[1]) for line in c.stdout.splitlines() if "story loss" in line]
    assert len(losses) == 2 and losses[1] < losses[0] - 0.5, c.stdout


def test_two_trit_codes(tmp_path):
    """Codes of two balanced trits (code levels 4, -4..4): tern equals MLX; the integer-only model is close."""
    import triadic.export_lm as X
    out = tmp_path / "out"
    run = make_run(tmp_path, True, levels=4)
    X.export(run, out, prompt=np.random.default_rng(1).integers(0, 8192, 12), new=6)
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(out), "6"], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    same, err = X.compare(out)
    assert same == 6 and err < 1e-4, (same, err)
    seqs = np.random.default_rng(7).integers(0, 8192, (2, 12))
    np.save(out / "seqs.npy", seqs)
    m, _ = X.load(run)
    want = X.seq_losses(m, seqs)
    r = subprocess.run([sys.executable, "-m", "tern", str(INT_PROG), str(out), "eval", str(out / "seqs.npy")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    got = float(r.stdout.split("mean loss ")[1].split()[0])
    assert abs(got - want) < 0.1, (got, want)
