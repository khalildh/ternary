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
       ([70, 32, 1, 2, 6, 4, 1, 96], ["attn=recompute", "attn_chunk=32"], dict(attn="recompute")),
       ([70, 32, 1, 2, 6, 4, 1, 128], [], {}),
       ([70, 32, 1, 2, 6, 4, 1, 128], ["attn=recompute", "attn_chunk=32"], dict(attn="recompute"))]


@pytest.mark.parametrize("cfg,extra,kw", SIM)
def test_interpreter_gpu_kernels_match_reference(tmp_path, cfg, extra, kw):
    """The gpu kernels in the interpreter's simulation (the bd3 mask in attn_s / softmax / attn_v / dsoft / attn_r, the
    recomputed attention's chunks over every key, row_scale): AR and diffusion steps == the reference. At T 64, dlen
    32, blocks of 8: two 32-row tiles per doubled window (the clean copy's and the noisy copy's); at T 96, dlen 48,
    blocks of 24: blocks across tiles (a noisy key's queries start in the tile before it); at T 128, dlen 64, blocks of
    16 (the next pretraining's): whole tiles and slices the bd3 mask skips (kgap_* / qgap_* in the kernels)."""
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
    return {16: MIX, 64: dict(mixed=2, dlen=32, dblock=8), 96: dict(mixed=2, dlen=48, dblock=24),
            128: dict(mixed=2, dlen=64, dblock=16)}[cfg[7]]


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


# ---------------------------------------------------------------- loss masks and image placeholders (eligibility)

def test_bd3_eligibility_spec():
    """bd3_batch with an eligibility mask: an ineligible position is never masked nor scored (it stays clean in the
    noisy copy), a block of n eligible masks k in 1..n of them (none when n = 0) with weight min(n / k, cap), every k of
    1..n occurs; all-eligible == no mask, bit for bit; diff_eligible: loss mask 1 and no image row."""
    d = IH.Cfg(*CFG).with_mask("bd3", 4, B=2, T=32)
    rng = np.random.default_rng(1)
    tok = rng.integers(10, 70, 32)
    for c in range(5):
        a, b = IH.bd3_batch(tok, d, 2, c), IH.bd3_batch(tok, d, 2, c, elig=np.ones(32, np.int64))
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    noisy_rows = lambda x: x.reshape(2, 32)[:, 16:].reshape(-1)      # noqa: E731
    seen = set()
    for c in range(300):
        e = rng.integers(0, 2, 32)
        e[:4] = 0                                        # (block 0: nothing eligible)
        t2, g2, w2, k2, n2 = IH.bd3_batch(tok, d, 2, c, elig=e, with_n=True)
        noisy, tg = noisy_rows(t2), noisy_rows(g2)
        m = tg >= 0
        assert np.array_equal(noisy, np.where(m, IH.MASK_ID, tok)) and np.array_equal(tg[m], tok[m])
        assert not (m & (e == 0)).any()
        assert (g2.reshape(2, 32)[:, :16] < 0).all()
        for g in range(8):
            sl = slice(4 * g, 4 * g + 4)
            n, k = int(e[sl].sum()), int(m[sl].sum())
            assert (n == 0 and k == 0) or 1 <= k <= n
            if n:
                seen.add((n, k))
                assert (noisy_rows(k2)[sl] == k).all() and (noisy_rows(n2)[sl] == n).all()
                assert (noisy_rows(w2)[sl] == min(((n << 16) + k // 2) // k, IH.DIFF_CAP << 16)).all()
    assert seen == {(n, k) for n in range(1, 5) for k in range(1, n + 1)}
    assert np.array_equal(IH.diff_eligible(np.array([1, 0, 1, 1]), np.array([-1, -1, 3, -1])), [1, 0, 0, 1])
    assert IH.diff_eligible() is None


def test_unmasked_unchanged_spec(tmp_path):
    """A diffusion step and evaluate_diff with an all-ones eligibility (and no image rows) == without one, bit for bit."""
    d = make_dir(tmp_path / "m", cfg=CFG, batches=2, seed=8)
    cfg = IH.Cfg.load(d)
    kw = dict(seed=0, steps=4, warmup=1, mixed=1, dmode="bd3", dlen=8, dblock=4, dbatch=2)
    a = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), **kw)
    b = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), **kw)
    tok = np.load(d / "tok.npy")[0][:16]
    assert a.step(tok, tok) == b.step(tok, tok, elig=np.ones(16, np.int64))
    sa, sb = a.state(), b.state()
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    v = np.random.default_rng(3).integers(0, 70, 64)
    assert a.evaluate_diff(v, 64) == a.evaluate_diff(v, 64, mask=np.ones(64, np.uint8), rows=np.full(64, -1))


def masked_dir(tmp_path, cfg=CFG, seed=4):
    """make_dir plus elig.npy: each batch's eligibility (about half; the steps mode's diffusion steps read it)."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=3, seed=seed)
    rng = np.random.default_rng(seed + 1)
    np.save(d / "elig.npy", (rng.random((3, cfg[6] * cfg[7])) < 0.5).astype(np.int64))
    return d


def masked_reference(d, steps, total, warmup, m=MIX):
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup,
                    mixed=m["mixed"], dmode="bd3", dlen=m["dlen"], dblock=m["dblock"], dbatch=cfg.N // (2 * m["dlen"]))
    toks, tgts, els = np.load(d / "tok.npy"), np.load(d / "tgt.npy"), np.load(d / "elig.npy")
    lines = []
    for s in range(steps):
        tok, tgt, e = toks[s % len(toks)], tgts[s % len(tgts)], els[s % len(els)]
        if tr.is_diff(s + 1):
            i = tr.step(tok[:cfg.N // 2], tgt[:cfg.N // 2], elig=e[:cfg.N // 2])
        else:
            i = tr.step(tok, tgt)
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_masked_steps_interpreter(tmp_path, device):
    """Diffusion steps with an eligibility mask (DIR/elig.npy): the tensor code and the gpu kernels' simulation in the
    interpreter == the reference, bit for bit."""
    d = masked_dir(tmp_path)
    lines, state = masked_reference(d, 4, 8, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + args(),
              {"TERN_DEVICE": device}, t=1800)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_masked_steps(tmp_path, exe, device):
    """test_masked_steps_interpreter with the compiled program (Apple Silicon)."""
    d = masked_dir(tmp_path)
    lines, state = masked_reference(d, 4, 8, 2)
    out = run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + args(),
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def masked_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(5)
    rng.integers(0, 70, 8000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 2000).astype(np.uint16).tofile(data / "valid.bin")
    (rng.random(8000) < 0.6).astype(np.uint8).tofile(data / "train.mask.bin")
    (rng.random(2000) < 0.6).astype(np.uint8).tofile(data / "valid.mask.bin")
    for name, n, at in (("train", 8000, (100, 3000, 5000)), ("valid", 2000, (20,))):
        rows = np.full(n, -1, np.int32)                  # (images' placeholders: never eligible)
        for a in at:
            rows[a:a + 10] = np.arange(10)
        rows.tofile(data / f"{name}.img.bin")
    np.save(data / "feats.npy", np.array([10, 8], np.int64))        # (a feature store of 10 rows of 8)
    rng.integers(-127, 128, 80).astype(np.int8).tofile(data / "feats.i8")
    rng.integers(1 << 20, 1 << 23, 10).astype(np.int32).tofile(data / "feats.unit")
    return data


def masked_train(tmp_path, prog, env):
    """train mixed=2 on a data dir with loss masks: stopped at 12 and resumed == not stopped; eval mixed=2's bound ==
    evaluate_diff with valid's mask and image rows (the placeholders never masked)."""
    data = masked_data(tmp_path)
    opts = ["vocab=70", "dim=32", "layers=1", "heads=2", "ffn_dk=6", "batch=2", "seq=16", "tokens=640", "ckpt_every=8",
            "eval_tokens=64", f"data={data}"] + args()
    a, b = tmp_path / "a", tmp_path / "b"
    cmd = prog + ["train"]
    out = run(cmd + [str(a)] + opts, env, t=1800)
    assert "diffusion steps mask only the trained targets" in out
    log = (a / "log.txt").read_text().splitlines()
    assert sum(ln.startswith("dtrain ") for ln in log) == 2
    run(cmd + [str(b)] + opts + ["stop=12"], env, t=1800)
    assert "resumed" in run(cmd + [str(b)] + opts, env, t=1800)
    for f in sorted(p.name for p in (a / "step_00020").iterdir()):
        assert (a / "step_00020" / f).read_bytes() == (b / "step_00020" / f).read_bytes(), f
    strip = lambda ls: [" ".join(ln.split()[:4]) for ln in ls]       # noqa: E731 (the times differ)
    lb = [ln for ln in (b / "log.txt").read_text().splitlines() if not ln.startswith(("val 12 ", "vald 12 "))]
    assert strip(log) == strip(lb)
    ck = a / "step_00020"
    out = run(prog + ["eval", str(ck), f"data={data}", "eval_tokens=64"] + args(), env)
    got = float([ln for ln in out.splitlines() if ln.startswith("eval-diffusion")][0].split()[-1])
    cfg, par = HD.load_params(str(ck))
    tr = IH.Trainer(cfg, par, mixed=2, dmode="bd3", dlen=8, dblock=4, dbatch=cfg.N // 16)
    valid = np.fromfile(data / "valid.bin", np.uint16).astype(np.int64)
    vm, vr = np.fromfile(data / "valid.mask.bin", np.uint8), np.fromfile(data / "valid.img.bin", np.int32)
    tot, n = tr.evaluate_diff(valid, 64, mask=vm, rows=vr)
    assert n == IH.diff_eligible(vm[:64], vr[:64]).sum() < 64
    assert got == tot / 65536 / n
    assert got != tr.evaluate_diff(valid, 64)[0] / 65536 / 64


def test_train_masked_resume_and_eval(tmp_path):
    masked_train(tmp_path, [sys.executable, "-m", "tern", str(PROG)], {"TERN_DEVICE": "cpu"})


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_train_masked(tmp_path, exe, device):
    """test_train_masked_resume_and_eval with the compiled program (Apple Silicon) on the CPU and the GPU."""
    masked_train(tmp_path, ["perl", "-e", "alarm 900; exec @ARGV", str(exe)], {"TERN_DEVICE": device})
