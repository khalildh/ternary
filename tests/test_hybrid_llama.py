"""The Llama block of the integer hybrid trainer (examples/hybrid_int_model.tern cfg KV / FK: GQA and SwiGLU, the block
of a converted SmolLM2; docs/smollm_conversion.md "Stage 3") against its spec tern/intref_hybrid.py (gqa_expand,
gqa_reduce, glu_fwd, glu_bwd): over training steps on small shapes the reference, the interpreter (tensor code, and the
gpu kernels' simulation with its race and exactness checks) and the compiled program on Metal print the same per-step
lines and end with the same parameters and rule states, bit for bit; and the trainer's forward of a converted model is
scripts/research_smol/intref_smol.py's integer forward."""

import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_train.tern"
needs_metal = pytest.mark.skipif(not target.METAL, reason="needs clang and Metal on Apple Silicon")

#       V   D  NL H  F  KVQ B  T   CQ DI D0 NG NE GT KV FK
LLAMA = [70, 32, 2, 4, 12, 4, 2, 20, 127, 0, 0, 0, 0, 0, 2, 1]
ROTC = [70, 48, 2, 3, 24, 4, 2, 20, 127, 0, 0, 0, 0, 0, 1, 1]   # (the rotations: D = 12 4, F = 12 2, DH = 16)
OPTS = ["0", str(IH.LR), "qlevels=4", "rope_glob_theta=100000"]


def make_dir(d, cfg=LLAMA, batches=3, seed=0, rot=False, scale=1.0):
    """cfg.npy, random float parameters in from_float's Llama layout (per layer ga, qkv (D + 2 KV DH) x D, o, gm,
    xy = [gate; up] (2F x D), C = W_down (D x F)), random batches."""
    d.mkdir(parents=True, exist_ok=True)
    V, D, NL, H, F = cfg[:5]
    B, T = cfg[6], cfg[7]
    KV = cfg[14] or H
    WQ = D + 2 * KV * (D // H)
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.06 * scale, WQ * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.normal(0, 0.08 * scale, 2 * F * D), rng.normal(0, 0.05, D * F)]
    parts.append(1 + rng.normal(0, 0.1, D))
    np.save(d / "cfg.npy", np.array(cfg, dtype=np.int64))
    np.save(d / "params.npy", np.concatenate(parts).astype(np.float32))
    w = rng.integers(0, V, size=(batches, B * T + 1))
    np.save(d / "tok.npy", w[:, :-1].astype(np.int64))
    np.save(d / "tgt.npy", w[:, 1:].astype(np.int64))
    if rot:
        np.save(d / "rot.npy", np.concatenate([IH.rot_signs(D, 1), IH.rot_signs(F, 2)]))
    return d


def reference(d, steps, total, warmup, ttrit=0):
    cfg = IH.Cfg.load(d)
    rot = None
    if (d / "rot.npy").exists():
        r = np.load(d / "rot.npy")
        rot = (r[:cfg.D], r[cfg.D:])
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    if ttrit:                   # (the trainer's ttrit=1 ternarizes every matrix but E: HM.ternarize_mat)
        for n, _, _ in IH.mat_names(cfg):
            if n != "E":
                par[n], par[n + ".e"] = IH.ternarize_rows_k(par[n], par[n + ".e"])
    tr = IH.Trainer(cfg, par, seed=0, steps=total, warmup=warmup, qlevels=4, rope_glob=(0, 100000), rot=rot,
                    ttrit=ttrit)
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


def run(cmd, env=None, t=900):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def lines_of(out):
    return [ln for ln in out.splitlines() if ln.startswith("step ")]


def test_spec_tables_and_gqa():
    """The sigmoid tables are monotone, symmetric (sig(-x) + sig(x) = 2^16 within 1), silu' in range; gqa_reduce is the
    adjoint of gqa_expand on integers."""
    sig, dsig = IH.sig_tables()
    assert (np.diff(sig) >= 0).all() and sig[IH.SIG_N] == 1 << 15
    assert np.abs(sig + sig[::-1] - (1 << 16)).max() <= 1
    assert dsig.min() >= -1900 and dsig.max() <= 18300 and dsig[IH.SIG_N] == 1 << 13
    cfg = IH.Cfg(*LLAMA)
    rng = np.random.default_rng(0)
    a = rng.integers(-1000, 1000, (5, cfg.D + 2 * cfg.KVD))
    b = rng.integers(-1000, 1000, (5, 3 * cfg.D))
    assert (IH.gqa_expand(a, cfg) * b).sum() == (a * IH.gqa_reduce(b, cfg)).sum()
    for n in (576, 1536, 64, 24):           # H H^T = n I, and hmul's transpose
        H = IH.hmul(np.eye(n, dtype=np.int64), n)
        assert (H @ H.T == n * np.eye(n, dtype=np.int64)).all()
        assert (IH.hmul(np.eye(n, dtype=np.int64), n, transpose=True) == H.T).all()


@pytest.mark.parametrize("rot", [False, True], ids=["plain", "rot"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_matches_reference(tmp_path, device, rot):
    d = make_dir(tmp_path / "m", ROTC if rot else LLAMA, rot=rot)
    lines, state = reference(d, 3, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2"] + OPTS, {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_ternary_matrices(tmp_path, device):
    """ttrit=1: every matrix but E ternary, stepped by the trit update (trit_step), with the rotations; 4 steps (the
    GPU's first step of each matrix on the CPU, then in the batch)."""
    d = make_dir(tmp_path / "m", ROTC, rot=True, seed=7, scale=3.0)
    lines, state = reference(d, 4, 10, 2, ttrit=1)
    assert max(int(v.max()) for n, v in state.items() if n.endswith(".tk")) > 0   # (rows with W8 = t 2^k, k > 0)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "10", "2"] + OPTS + ["ttrit=1"],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs Metal")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


@needs_metal
@pytest.mark.parametrize("rot", [False, True, "ttrit"], ids=["plain", "rot", "rot-ttrit"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_matches_reference(tmp_path, exe, device, rot):
    d = make_dir(tmp_path / "m", ROTC if rot else LLAMA, seed=3, rot=bool(rot), scale=3.0 if rot == "ttrit" else 1.0)
    tt = int(rot == "ttrit")
    lines, state = reference(d, 4, 10, 2, ttrit=tt)
    out = run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), "steps", str(d), "4", "10", "2"] + OPTS +
              ["ttrit=1"] * tt, {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
