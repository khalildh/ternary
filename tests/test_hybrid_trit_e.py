"""Trit E and distillation in the integer hybrid trainer (docs/integer_hybrid.md "Trit E and distillation"): with
etrit=1 the tied embedding / head E stays ternary (master t << 8, row scales e) and is stepped by the trit update
(tern/intref_update.py, accumulators at 5 fraction bits) instead of srm; teacher=STATE makes the loss KL(teacher ||
student). The reference (tern/intref_hybrid.py Trainer(etrit=1, teacher=...)) == the interpreter's tensor code ==
compiled CPU == GPU bit for bit (losses, every parameter, E's trit accumulators and statistics); E stays in {-1, 0, 1};
the default path is unchanged; KL of a model against itself is ~0; scripts/trit_e_ckpt.py round-trips."""

import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern.compiler import build

from test_hybrid_int import PROG, ROOT, check_state, lines_of, make_dir, needs_metal, on_metal, run

OPTS = dict(eeta=20000, egamma=2000, escale=1 << 14)        # (large: trits move within 3 steps)
ARGS = ["etrit=1", "egamma=0.030517578125", "etau=0.2", "elr=0.0009765625"]   # the same in the trainer's units


def opt_args(teacher=None):
    return ARGS + ([f"teacher={teacher}"] if teacher else [])


def write_state(par, d):
    """A parameter dict of the reference as a state dir (the trainer's load_params layout)."""
    d.mkdir(parents=True, exist_ok=True)
    for k, v in par.items():
        if k.endswith(".e"):
            np.save(d / f"{k}.npy", np.asarray(v, np.int64))
        elif np.asarray(v).ndim == 2:
            np.save(d / f"{k}.npy", np.ascontiguousarray(v, np.int16))
        else:
            np.save(d / f"{k}.npy", np.asarray(v, np.int64))
    return d


def reference(d, steps, total, warmup, teacher=False, etrit=True, topk=0):
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tpar = dict(par)
    if etrit:
        par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    kw = dict(OPTS, etrit=1) if etrit else {}
    tr = IH.Trainer(cfg, par, seed=0, steps=total, warmup=warmup, teacher=tpar if teacher else None,
                    teacher_topk=topk, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state(), tr, tpar


def teacher_dir(d, tpar):
    t = write_state(tpar, d / "teacher")
    np.save(t / "cfg.npy", np.load(d / "cfg.npy"))
    return t


# ---------------------------------------------------------------- the spec

def test_spec_etrit_stays_ternary(tmp_path):
    d = make_dir(tmp_path / "m", seed=3)
    lines, st, tr, _ = reference(d, 3, 10, 2)
    assert set(np.unique(st["E"])) <= {-256, 0, 256}
    assert tr.tst.flips > 0 and st["E.tst"][0] == 3
    assert np.abs(st["E.tacc"]).max() <= 127
    e0 = IH.ternarize_rows(*[IH.from_float(IH.Cfg.load(d), np.load(d / "params.npy"))[k] for k in ("E", "E.e")])[1]
    assert not np.array_equal(st["E.e"], e0)                  # (escale > 0: the row scales moved)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    t2 = IH.Trainer(cfg, par, steps=10, warmup=2, etrit=1, eeta=20000, egamma=2000)     # (frozen scales)
    for s in range(2):
        t2.step(np.load(d / "tok.npy")[s], np.load(d / "tgt.npy")[s])
    assert np.array_equal(t2.state()["E.e"], par["E.e"])


def test_spec_kl():
    rng = np.random.default_rng(0)
    lg = rng.integers(-5 << 16, 5 << 16, (6, 50))
    lv, dl = IH.kl_loss(lg, lg, np.arange(6))
    assert (np.abs(lv) <= 2).all() and (dl == 0).all()        # KL(p || p) = 0 up to rounding
    lt = lg + rng.integers(-1 << 16, 1 << 16, lg.shape)
    lv, dl = IH.kl_loss(lg, lt, np.array([0, 1, -1, 3, 4, 5]))
    assert (lv[[0, 1, 3, 4, 5]] > 0).all() and lv[2] == 0 and (dl[2] == 0).all()
    # against float: KL in nats
    def sm(x):
        x = x / 65536.0
        x = np.exp(x - x.max(-1, keepdims=True))
        return x / x.sum(-1, keepdims=True)
    ps, pt = sm(lg), sm(lt)
    kl = (pt * np.log(pt / ps)).sum(-1)
    assert np.allclose(lv[[0, 1, 3, 4, 5]] / 65536.0, kl[[0, 1, 3, 4, 5]], atol=2e-3)
    assert np.allclose(dl[0] / 2.0**24, ps[0] - pt[0], atol=1e-4)


def test_ternarize_rows():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.05, (40, 64))
    P, e = IH.quantize_rows(w)
    T, e2 = IH.ternarize_rows(P, e)
    t = T >> 8
    assert IH.is_trit_master(T) and set(np.unique(t)) <= {-1, 0, 1}
    W8 = IH.w8(P)
    m = np.abs(W8).mean(axis=1, keepdims=True)
    assert np.array_equal(t, np.sign(W8) * (np.abs(W8) > 0.7 * m))
    real = W8 * e[:, None] / 2.0**32
    s = (np.abs(real) * (t != 0)).sum(1) / (t != 0).sum(1)
    assert np.allclose(e2 / 2.0**32, s, rtol=1e-6)


# ---------------------------------------------------------------- the trainer's paths

@pytest.mark.parametrize("teacher", [False, True])
def test_interpreter_matches_reference(tmp_path, teacher):
    """The tensor code in the interpreter (TERN_DEVICE=cpu) == the reference: 3 steps of a 10-step schedule."""
    d = make_dir(tmp_path / "m", seed=4)
    lines, state, _, tpar = reference(d, 3, 10, 2, teacher=teacher)
    t = teacher_dir(d, tpar) if teacher else None
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2", "0", str(IH.LR),
               *opt_args(t)], {"TERN_DEVICE": "cpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
    assert set(np.unique(np.load(d / "tern" / "E.npy"))) <= {-256, 0, 256}


@pytest.mark.parametrize("teacher", [False, True])
def test_simulated_gpu_matches_reference(tmp_path, teacher):
    """The gpu kernels in the interpreter's simulation (TERN_DEVICE=gpu): E's step in the batch (etrit_row, from the
    update's second step on; it stops on races and divergent barriers) == the reference."""
    d = make_dir(tmp_path / "m", seed=8)
    lines, state, _, tpar = reference(d, 3, 10, 2, teacher=teacher)
    t = teacher_dir(d, tpar) if teacher else None
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2", "0", str(IH.LR),
               *opt_args(t)], {"TERN_DEVICE": "gpu"})
    assert "E's step in the GPU batch" in out
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


CAP = ["perl", "-e", "alarm 300; exec @ARGV"]


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu", "gpu-cpustep"])
@pytest.mark.parametrize("teacher", [False, True])
def test_compiled_matches_reference(tmp_path, exe, device, teacher):
    """gpu: E's step in the batch (etrit_row) from the second step on; gpu-cpustep (etrit_gpu=0): on the CPU after
    each batch (the earlier path)."""
    d = make_dir(tmp_path / "m", seed=5)
    lines, state, _, tpar = reference(d, 4, 10, 2, teacher=teacher)
    t = teacher_dir(d, tpar) if teacher else None
    extra = ["etrit_gpu=0"] if device == "gpu-cpustep" else []
    out = run(CAP + [str(exe), "steps", str(d), "4", "10", "2", "0", str(IH.LR), *opt_args(t), *extra],
              {"TERN_DEVICE": device.split("-")[0]})
    if device != "cpu":
        assert ("on the CPU after" in out) == (device == "gpu-cpustep")
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_compiled_etrit_one_batch(tmp_path, exe):
    """With E's step in the batch a step is one GPU batch (one wait) from the update's second step on (the first:
    E's step on the CPU, then its half copies: one more)."""
    d = make_dir(tmp_path / "m", seed=12)
    r = subprocess.run(CAP + [str(exe), "steps", str(d), "4", "10", "2", "0", str(IH.LR), *ARGS], capture_output=True,
                       text=True, timeout=600, cwd=ROOT, env=dict(os.environ, TERN_DEVICE="gpu", TERN_GPU_BATCH_WHY="1"))
    assert r.returncode == 0, r.stderr[-3000:]
    waits = [ln for ln in r.stderr.splitlines() if ln.startswith("tern: batch wait at line")]
    assert len(waits) == 5, waits


@needs_metal
def test_compiled_default_unchanged(tmp_path, exe):
    """Without the options: the plain reference (no trit state written)."""
    d = make_dir(tmp_path / "m", seed=6)
    lines, state, _, _ = reference(d, 3, 10, 2, etrit=False)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
    assert not (d / "tern" / "E.tacc.npy").exists()


@needs_metal
def test_train_resume_etrit(tmp_path, exe):
    """train with etrit=1 and a teacher: a run stopped and resumed ends byte for byte as one that was not."""
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    rng.integers(0, 70, 6000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 2000).astype(np.uint16).tofile(data / "valid.bin")
    base = tmp_path / "base"
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=20", "eval_tokens=80",
            f"data={data}"]
    run(CAP + [str(exe), "train", str(base), *opts, "tokens=400"])
    ck = base / "step_00010"
    ft = ["from=" + str(ck), "tokens=480", "ckpt_every=6", "eval_tokens=80", f"data={data}", "batch=2", "seq=20",
          *opt_args(ck)]
    a, b = tmp_path / "a", tmp_path / "b"
    out = run(CAP + [str(exe), "train", str(a), *ft])
    assert "etrit: E ternarized" in out and "distillation" in out
    run(CAP + [str(exe), "train", str(b), *ft, "stop=6"])
    out = run(CAP + [str(exe), "train", str(b), *ft])
    assert "resumed" in out and "trit update's state" in out
    for f in sorted((a / "step_00012").iterdir()):
        assert f.read_bytes() == (b / "step_00012" / f.name).read_bytes(), f.name
    assert set(np.unique(np.load(a / "step_00012" / "E.npy"))) <= {-256, 0, 256}
    st = np.load(a / "step_00012" / "E.tst.npy")
    assert st[0] == 12 and st[1] > 0



@needs_metal
def test_train_resume_etrit_settings(tmp_path, exe):
    """The trit update's settings (egamma= etau= efrac= elr=) are kept with its state (STATE/E.tset.txt): a run with
    non-default ones resumed without the options ends byte for byte as one that was not stopped; a state without the
    file (an older checkpoint) resumes with the options given, with a note; a given value that changes a kept one wins,
    with a warning; log.txt records each session's settings."""
    rng = np.random.default_rng(1)
    data = tmp_path / "data"
    data.mkdir()
    rng.integers(0, 70, 6000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 2000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=20", "eval_tokens=80",
            f"data={data}", "tokens=480", "ckpt_every=6"]
    eargs = ARGS + ["efrac=4"]
    cpu = {"TERN_DEVICE": "cpu"}
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    out = run(CAP + [str(exe), "train", str(a), *opts, *eargs], cpu)
    spec = "egamma=0.030517578125 etau=0.2 efrac=4 elr=0.0009765625"
    assert f"trit update {spec}: eta 20000 gamma 2000 (Q16) frac 4, row scales elr 16384 (Q24)" in out
    assert (a / "step_00012" / "E.tset.txt").read_text() == spec.replace(" ", "\n") + f"\npeak={PEAK32}\n"
    # stopped, then resumed with etrit=1 alone: the kept settings
    run(CAP + [str(exe), "train", str(b), *opts, *eargs, "stop=6"], cpu)
    out = run(CAP + [str(exe), "train", str(b), *opts, "etrit=1"], cpu)
    assert "resumed" in out and spec in out and "WARNING" not in out and "note: etrit" not in out
    for f in sorted((a / "step_00012").iterdir()):
        assert f.read_bytes() == (b / "step_00012" / f.name).read_bytes(), f.name
    assert [ln for ln in (b / "log.txt").read_text().splitlines() if ln.startswith("etrit ")] == \
        ["etrit 1 " + spec, "etrit 7 " + spec]
    # an older state (no E.tset.txt): the options given, with a note; efrac from E.tst.npy
    run(CAP + [str(exe), "train", str(c), *opts, *eargs, "stop=6"], cpu)
    (c / "resume_00006" / "E.tset.txt").unlink()
    out = run(CAP + [str(exe), "train", str(c), *opts, *ARGS], cpu)
    assert "predates E.tset.txt" in out and spec in out
    for f in sorted((a / "step_00012").iterdir()):
        assert f.read_bytes() == (c / "step_00012" / f.name).read_bytes(), f.name
    # a given value that changes a kept one: it wins, loudly
    d = tmp_path / "d"
    run(CAP + [str(exe), "train", str(d), *opts, *eargs, "stop=6"], cpu)
    out = run(CAP + [str(exe), "train", str(d), *opts, "etrit=1", "etau=0.1", "stop=7"], cpu)
    assert "WARNING: etrit: etau=0.1 given" in out and "etau=0.1 wins" in out
    assert "eta 40000 gamma 2000" in out
    assert "etau=0.1\n" in (d / "resume_00007" / "E.tset.txt").read_text()
    # efrac= is the accumulators' format: a different one is refused
    r = subprocess.run(CAP + [str(exe), "train", str(d), *opts, "etrit=1", "efrac=5"], capture_output=True, text=True,
                       timeout=600, cwd=ROOT, env=dict(os.environ, **cpu))
    assert r.returncode != 0 and "fraction bits" in r.stdout + r.stderr
    # etrit=1 left out on a resume of a trit E run: said loudly
    out = run(CAP + [str(exe), "train", str(d), *opts, "stop=8"], cpu)
    assert "WARNING: etrit:" in out and "etrit=1 is not given" in out

PEAK32 = 8589935 * 192 // 32          # (the trainer's default lr at dim 32)


@needs_metal
def test_from_continues_trit_peak(tmp_path, exe):
    """A from= continuation with its optimizer (from_opt=1) keeps the trit update's peak lr of its source (E.tset.txt's
    peak=, else the source's sched.npy): at the source's final lr E's eta / gamma are the source's last ones, not the
    peak's (the update scales them by lr / peak). The default equals an explicit peak=SOURCE'S and differs from
    peak=LR (the old behavior: from= at next6's final lr ran E's update at 10x and its val rose 0.1 in 0.5M tokens)."""
    rng = np.random.default_rng(2)
    data = tmp_path / "data"
    data.mkdir()
    rng.integers(0, 70, 6000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 2000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=20", "eval_tokens=80",
            f"data={data}"]
    cpu = {"TERN_DEVICE": "cpu"}
    base = tmp_path / "base"
    run(CAP + [str(exe), "train", str(base), *opts, *ARGS, "tokens=400", "sched=wsd", "decay=0.5"], cpu)
    assert f"peak={PEAK32}" in (base / "step_00010" / "E.tset.txt").read_text()
    final = PEAK32 * 6554 // 65536
    ft = [*opts, "etrit=1", "from=" + str(base / "step_00010"), "from_opt=1", f"lr={final}", "tokens=120",
          "sched=wsd", "warmup_tokens=0", "ckpt_every=3"]
    outs = {}
    for n, extra in (("a", []), ("b", [f"peak={PEAK32}"]), ("c", [f"peak={final}"])):
        outs[n] = run(CAP + [str(exe), "train", str(tmp_path / n), *ft, *extra], cpu)
    for f in sorted((tmp_path / "a" / "step_00003").iterdir()):
        assert f.read_bytes() == (tmp_path / "b" / "step_00003" / f.name).read_bytes(), f.name
    acc = lambda n: np.load(tmp_path / n / "step_00003" / "E.tacc.npy")  # noqa: E731
    assert not np.array_equal(acc("a"), acc("c"))
    # (the source's E.tset.txt has peak=, so no sched.npy note; without it the note names sched.npy)
    (base / "step_00010" / "E.tset.txt").write_text("\n".join(
        ln for ln in (base / "step_00010" / "E.tset.txt").read_text().splitlines() if not ln.startswith("peak=")) + "\n")
    out = run(CAP + [str(exe), "train", str(tmp_path / "d"), *ft], cpu)
    assert "relative to" in out and f"peak lr {PEAK32}" in out
    for f in sorted((tmp_path / "a" / "step_00003").iterdir()):
        if f.name != "E.tset.txt":
            assert f.read_bytes() == (tmp_path / "d" / "step_00003" / f.name).read_bytes(), f.name


def test_trit_e_tool(tmp_path):
    """scripts/trit_e_ckpt.py: ternarize (the reference's rule) or import trits / scales; the other files symlinked."""
    d = make_dir(tmp_path / "m", seed=7)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    run_dir = tmp_path / "run"
    ck = write_state(par, run_dir / "step_00005")
    np.save(run_dir / "cfg.npy", np.load(d / "cfg.npy"))
    out = tmp_path / "tri"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "trit_e_ckpt.py"), str(ck), str(out)], check=True,
                   cwd=ROOT, capture_output=True)
    T, e = IH.ternarize_rows(par["E"], par["E.e"])
    assert np.array_equal(np.load(out / "E.npy"), T) and np.load(out / "E.npy").dtype == np.int16
    assert np.array_equal(np.load(out / "E.e.npy"), e)
    assert (out / "0.qkv.npy").is_symlink() and np.array_equal(np.load(out / "cfg.npy"), np.load(d / "cfg.npy"))
    # import: real row = t s
    t = np.random.default_rng(2).integers(-1, 2, (cfg.V, cfg.D)).astype(np.int8)
    s = np.random.default_rng(3).uniform(0.01, 0.04, (cfg.V, 1)).astype(np.float32)
    np.save(tmp_path / "t.npy", t)
    np.save(tmp_path / "s.npy", s)
    out2 = tmp_path / "imp"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "trit_e_ckpt.py"), str(ck), str(out2), "--trits",
                    str(tmp_path / "t.npy"), "--scales", str(tmp_path / "s.npy")], check=True, cwd=ROOT,
                   capture_output=True)
    E, ee = np.load(out2 / "E.npy"), np.load(out2 / "E.e.npy")
    assert np.array_equal(E >> 8, t) and np.array_equal(ee, np.round(s[:, 0].astype(np.float64) * 2**32).astype(np.int64))
    assert np.allclose(IH.real_mat({"E": E, "E.e": ee}, "E"), t * s, rtol=1e-6)
    # row scales past the model's bound (E_MAX: 0.125 per trit) are clamped to it and reported, not an assertion
    s[:3] = 0.5
    s[3] = 0.0
    np.save(tmp_path / "s.npy", s)
    out3 = tmp_path / "clamp"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "trit_e_ckpt.py"), str(ck), str(out3), "--trits",
                        str(tmp_path / "t.npy"), "--scales", str(tmp_path / "s.npy")], check=True, cwd=ROOT,
                       capture_output=True, text=True)
    assert "3 rows above" in r.stdout and "1 rows <= 0" in r.stdout
    ee = np.load(out3 / "E.e.npy")
    assert (ee[:3] == IH.E_MAX - 1).all() and ee[3] == 1 and np.array_equal(ee[4:], np.load(out2 / "E.e.npy")[4:])
    P = par["E"].copy()
    P[0] = 0
    P[0, 0] = 127 << 8                               # one large weight: its least-squares scale e 127 > E_MAX
    e0 = par["E.e"].copy()
    e0[0] = IH.E_MAX // 8
    with pytest.raises(AssertionError):
        IH.ternarize_rows(P, e0)
    assert IH.ternarize_rows_unchecked(P, e0)[1][0] > IH.E_MAX


# ---------------------------------------------------------------- the top-k teacher (teacher_topk=K)

def test_spec_kl_topk():
    rng = np.random.default_rng(4)
    N, V = 7, 90
    ls = rng.integers(-6 << 16, 6 << 16, (N, V))
    lt = ls + rng.integers(-2 << 16, 2 << 16, (N, V))
    lt[0, :] = lt[0, 0]                                       # (one row of ties: the lower indices are T)
    tgt = np.array([0, 1, 2, -1, 4, 5, 6])
    idx, a, S = IH.teacher_topk(lt, 5)
    assert list(idx[0]) == [0, 1, 2, 3, 4] and (a <= 0).all()
    # K = V: the full KL's dlogits (no tail), its loss up to the tail's rounding
    lf, df = IH.kl_loss(ls, lt, tgt)
    lk, dk = IH.kl_topk_loss(ls, lt, tgt, V)
    assert np.array_equal(dk, df) and np.abs(lk - lf).max() <= 2
    # against float: the KL of the distributions coarsened to T and the tail
    def sm(x):
        x = x / 65536.0
        x = np.exp(x - x.max(-1, keepdims=True))
        return x / x.sum(-1, keepdims=True)
    ps, pt = sm(ls), sm(lt)
    for k in (1, 8, 32):
        lv, dl = IH.kl_topk_loss(ls, lt, tgt, k)
        idx = IH.teacher_topk(lt, k)[0]
        for n in (1, 2, 4, 5, 6):
            T = np.zeros(V, bool)
            T[idx[n]] = True
            q, p = np.append(pt[n][T], pt[n][~T].sum()), np.append(ps[n][T], ps[n][~T].sum())
            kl = (q * np.log(q / p)).sum()
            assert abs(lv[n] / 65536.0 - kl) < 3e-3, (k, n)
            g = ps[n] - np.where(T, pt[n], pt[n][~T].sum() * ps[n] / ps[n][~T].sum())
            assert np.abs(dl[n] / 2.0**24 - g).max() < 1e-4
        assert lv[3] == 0 and (dl[3] == 0).all()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_topk_interpreter_matches_reference(tmp_path, device):
    """teacher_topk=8: the tensor code (cpu) and the kernels' simulation (gpu, kl_topk) == the reference."""
    d = make_dir(tmp_path / "m", seed=9)
    lines, state, _, tpar = reference(d, 2, 10, 2, teacher=True, topk=8)
    t = teacher_dir(d, tpar)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2", "0", str(IH.LR),
               *opt_args(t), "teacher_topk=8"], {"TERN_DEVICE": device})
    assert "top 8 tokens" in out
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("k", [1, 8, 70])
def test_topk_compiled_matches_reference(tmp_path, exe, device, k):
    d = make_dir(tmp_path / "m", seed=10)
    lines, state, _, tpar = reference(d, 3, 10, 2, teacher=True, topk=k)
    t = teacher_dir(d, tpar)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), *opt_args(t), f"teacher_topk={k}"],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_topk_cache(tmp_path, exe, device):
    """teacher_cache=DIR: a run with the teacher writes its part of every step; a run from the cache alone (no
    teacher=) == the reference; the cache's files are the same from the CPU and the GPU; other windows are refused."""
    d = make_dir(tmp_path / "m", seed=11)
    lines, state, _, tpar = reference(d, 3, 10, 2, teacher=True, topk=8)
    t = teacher_dir(d, tpar)
    cache = tmp_path / "cache"
    base = [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), *ARGS, "teacher_topk=8", f"teacher_cache={cache}"]
    run(CAP + base + [f"teacher={t}", "out=a"], {"TERN_DEVICE": device})
    assert len(list(cache.glob("step_*.ts.npy"))) == 3
    out = run(CAP + base + ["out=b"], {"TERN_DEVICE": device})
    assert "from the cache" in out
    assert lines_of(out) == lines
    check_state(state, d / "b")
    other = tmp_path / "cache2"
    run(CAP + base[:-1] + [f"teacher_cache={other}", f"teacher={t}", "out=c"], {"TERN_DEVICE": "cpu" if device == "gpu" else "gpu"})
    for f in sorted(cache.iterdir()):
        assert f.read_bytes() == (other / f.name).read_bytes(), f.name
    toks = np.load(d / "tok.npy")
    np.save(d / "tok.npy", np.roll(toks, 1, axis=1))
    r = subprocess.run(CAP + base + ["out=d"], capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, TERN_DEVICE=device))
    assert r.returncode != 0 and "other tokens" in r.stderr + r.stdout
