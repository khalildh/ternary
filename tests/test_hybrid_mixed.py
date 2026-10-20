"""Mixed AR / block-diffusion training in the integer hybrid trainer (examples/hybrid_int_train.tern mixed=M dlen=
dblock=; docs/diffusion.md) against its spec tern/intref_hybrid.py Trainer(mixed=M, dmode="bd3"): the diffusion steps
(BD3-LM's doubled window over the first half of the step's tokens, the bd3 attention mask, the masked rows' weights)
and the AR steps between them print the same lines and end in the same state, bit for bit: the tensor code in the
interpreter and the gpu kernels' simulation everywhere; the compiled program (ternc) on the CPU and the GPU on Apple
Silicon (the `exe` fixture skips elsewhere)."""

import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

from test_hybrid_int import PROG, check_state, exe, lines_of, make_dir, needs_metal, run  # noqa: F401

CFG = [70, 32, 2, 2, 6, 4, 2, 16]          # V D NL H F KVQ B T: N 32 = 2 windows of 2 x dlen 8
MIX = dict(mixed=2, dlen=8, dblock=4)


def args(m=MIX):
    return [f"{k}={v}" for k, v in m.items()]


def reference(d, steps, total, warmup, m=MIX, par=None, **kw):
    cfg = IH.Cfg.load(d)
    nd = cfg.N // (2 * m["dlen"])
    par = IH.from_float(cfg, np.load(d / "params.npy")) if par is None else par
    tr = IH.Trainer(cfg, par, seed=0, steps=total, warmup=warmup,
                    mixed=m["mixed"], dmode="bd3", dlen=m["dlen"], dblock=m["dblock"], dbatch=nd, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        tok, tgt = toks[s % len(toks)], tgts[s % len(tgts)]
        if tr.is_diff(s + 1):
            tok, tgt = tok[:cfg.N // 2], np.abs(tgt[:cfg.N // 2])
        i = tr.step(tok, tgt)
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


def test_interpreter_matches_reference(tmp_path):
    """4 steps (2 AR, 2 block diffusion) of the tensor code in the interpreter == the reference."""
    d = make_dir(tmp_path / "m", cfg=CFG, batches=3)
    lines, state = reference(d, 4, 8, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + args(), {"TERN_DEVICE": "cpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


SIM = [([70, 32, 2, 2, 6, 4, 2, 16], [], {}),
       ([70, 32, 1, 2, 6, 4, 1, 64], [], {}),
       ([70, 32, 1, 2, 6, 4, 1, 64], ["attn=recompute", "attn_chunk=32"], dict(attn="recompute")),
       ([70, 32, 2, 2, 6, 1, 2, 64], ["attn=recompute", "attn_chunk=64"], dict(attn="recompute")),
       ([70, 32, 1, 2, 6, 4, 1, 96], [], {}),
       ([70, 32, 1, 2, 6, 4, 1, 96], ["attn=recompute", "attn_chunk=32"], dict(attn="recompute"))]


@pytest.mark.parametrize("cfg,extra,kw", SIM)
def test_interpreter_gpu_kernels_match_reference(tmp_path, cfg, extra, kw):
    """The gpu kernels in the interpreter's simulation (the bd3 mask in attn_s / softmax / attn_v / dsoft / attn_r, the
    recomputed attention's chunks over every key, row_scale): AR and diffusion steps == the reference. At T 64, dlen
    32, blocks of 8: two 32-row tiles per doubled window (the clean copy's and the noisy copy's); at T 96, dlen 48,
    blocks of 24: blocks across tiles (a noisy key's queries start in the tile before it)."""
    m = sim_mix(cfg)
    d = make_dir(tmp_path / "m", cfg=cfg, batches=2, seed=3)
    lines, state = reference(d, 4, 8, 2, m=m, **kw)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + args(m) + extra,
              {"TERN_DEVICE": "gpu"}, t=1800)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_train_resume_and_eval(tmp_path):
    """train mixed=2 (the tensor code in the interpreter) on a synthetic stream: the log has the diffusion steps' dtrain
    lines and the checkpoints' vald lines; a run stopped at step 12 and resumed writes the same checkpoints and log as
    one that was not stopped; eval mixed=2 prints the block-diffusion bound of the spec's evaluate_diff."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(5)
    rng.integers(0, 70, 8000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 2000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=1", "heads=2", "ffn_dk=6", "batch=2", "seq=16", "tokens=640", "ckpt_every=8",
            "eval_tokens=64", f"data={data}"] + args()
    a, b = tmp_path / "a", tmp_path / "b"
    env = {"TERN_DEVICE": "cpu"}
    cmd = [sys.executable, "-m", "tern", str(PROG), "train"]
    out = run(cmd + [str(a)] + opts, env, t=1800)
    assert "block diffusion" in out
    log = (a / "log.txt").read_text().splitlines()
    assert [ln.split()[1] for ln in log if ln.startswith("vald ")] == ["8", "16", "20"]
    assert sum(ln.startswith("dtrain ") for ln in log) == 2
    run(cmd + [str(b)] + opts + ["stop=12"], env, t=1800)
    assert "resumed" in run(cmd + [str(b)] + opts, env, t=1800)
    for step in ("step_00016", "step_00020"):
        fa = sorted(p.name for p in (a / step).iterdir())
        assert fa == sorted(p.name for p in (b / step).iterdir())
        for f in fa:
            assert (a / step / f).read_bytes() == (b / step / f).read_bytes(), (step, f)
    strip = lambda ls: [" ".join(ln.split()[:4]) for ln in ls]       # noqa: E731 (the times differ)
    lb = [ln for ln in (b / "log.txt").read_text().splitlines() if not ln.startswith(("val 12 ", "vald 12 "))]
    assert strip(log) == strip(lb)
    ck = a / "step_00020"
    out = run([sys.executable, "-m", "tern", str(PROG), "eval", str(ck), f"data={data}", "eval_tokens=64"] + args(), env)
    got = float([ln for ln in out.splitlines() if ln.startswith("eval-diffusion")][0].split()[-1])
    cfg, par = HD.load_params(str(ck))
    tr = IH.Trainer(cfg, par, mixed=2, dmode="bd3", dlen=8, dblock=4, dbatch=cfg.N // 16)
    tot, n = tr.evaluate_diff(np.fromfile(data / "valid.bin", np.uint16).astype(np.int64), 64)
    assert got == tot / 65536 / n


def sim_mix(cfg):
    return {16: MIX, 64: dict(mixed=2, dlen=32, dblock=8), 96: dict(mixed=2, dlen=48, dblock=24)}[cfg[7]]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("cfg,extra,kw", SIM)
def test_compiled_matches_reference(tmp_path, exe, device, cfg, extra, kw):
    """The compiled program (ternc; Apple Silicon) on the CPU and on the GPU (Metal) == the reference, the cases of
    the simulation test."""
    m = sim_mix(cfg)
    d = make_dir(tmp_path / "m", cfg=cfg, batches=2, seed=3)
    lines, state = reference(d, 4, 8, 2, m=m, **kw)
    out = run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + args(m)
              + extra, {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_trit_e_and_teacher(tmp_path, exe, device):
    """test_trit_e_and_teacher with the compiled program (Apple Silicon)."""
    trit_e_and_teacher(tmp_path, ["perl", "-e", "alarm 600; exec @ARGV", str(exe)], device)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_trit_e_and_teacher(tmp_path, device):
    """mixed=2 with a trit E (etrit=1) and a teacher (KL on the AR steps; the diffusion steps' plain masked loss): the
    tensor code and the kernels' simulation == the reference, and E stays ternary."""
    trit_e_and_teacher(tmp_path, [sys.executable, "-m", "tern", str(PROG)], device)


def trit_e_and_teacher(tmp_path, prog, device):
    from test_hybrid_trit_e import ARGS, OPTS, teacher_dir
    d = make_dir(tmp_path / "m", cfg=CFG, batches=3, seed=6)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tpar = dict(par)
    par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    lines, state = reference(d, 4, 8, 2, par=par, teacher=tpar, etrit=1, **OPTS)
    t = teacher_dir(d, tpar)
    out = run(prog + ["steps", str(d), "4", "8", "2", "0", str(IH.LR)] + ARGS + [f"teacher={t}"] + args(),
              {"TERN_DEVICE": device}, t=1800)
    assert lines_of(out) == lines
    check_state(state, d / "tern")
    assert set(np.unique(np.load(d / "tern" / "E.npy"))) <= {-256, 0, 256}


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_model_with_projector(tmp_path, device):
    """A model with an image projector (cfg DI 8, as vlm3's) and image rows on the AR steps: the diffusion steps run
    without image rows (zeros, the reference's img None) == the reference."""
    d = make_dir(tmp_path / "m", cfg=CFG, batches=2, seed=9)
    np.save(d / "cfg.npy", np.array(CFG + [127, 8], np.int64))
    rng = np.random.default_rng(2)
    img8 = rng.integers(-127, 128, (4, 32, 8)).astype(np.int8)
    imga = np.where(rng.random((4, 32)) < 0.3, rng.integers(1 << 20, 1 << 23, (4, 32)), 0).astype(np.int64)
    np.save(d / "img8.npy", img8)
    np.save(d / "imga.npy", imga)
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=8, warmup=2, mixed=2, dmode="bd3",
                    dlen=8, dblock=4, dbatch=2)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(4):
        tok, tgt = toks[s % 2], tgts[s % 2]
        if tr.is_diff(s + 1):
            i = tr.step(tok[:16], np.abs(tgt[:16]))
        else:
            i = tr.step(tok, tgt, img=IH.image_rows(np.where(imga[s] > 0, np.arange(32), -1), img8[s], imga[s]))
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + args(),
              {"TERN_DEVICE": device}, t=1800)
    assert lines_of(out) == lines
    check_state(tr.state(), d / "tern")
