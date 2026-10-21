"""Top-k distillation into a two-level student (teacher_topk=K with head=two; tern/intref_head2.py kl2_topk_loss,
teacher_topk2, teacher_part_flat): the spec against float64 (the KL of the distributions coarsened to T and the tail,
its gradient through the two-level product), its relation to the full KL (kl2_loss) when K covers every token, and the
trainer (examples/hybrid_int_train.tern: the tensor code HM.kl2tk, the kernels kl2tk_grp / kl2tk_fin / kl2tk_dl and
tk_sel2) bit for bit the spec in the interpreter and compiled, with a flat and a two-level teacher, and teacher_cache=
round trips."""

import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH

from test_head2 import rnd_scores
from test_head2_train import make_dir
from test_hybrid_int import PROG, ROOT, check_state, exe, lines_of, needs_metal, run  # noqa: F401

CAP = ["perl", "-e", "alarm 300; exec @ARGV"]


def float_coarse(gl, lg, T, pt, groups):
    """The float64 KL of one row, coarsened to T and the tail, of the teacher's pt on T (Pr = 1 - sum pt) against the
    two-level q, and its gradients wrt the group scores and the logits (the cross-entropy's against r: pt on T, the
    tail spread as q)."""
    NG = len(gl)
    g = np.exp(gl - gl.max())
    qg = g / g.sum()
    qt = np.zeros(len(lg))
    for k in range(NG):
        m = groups == k
        e = np.exp(lg[m] - lg[m].max())
        qt[m] = e / e.sum()
    q = qg[groups] * qt
    inT = np.zeros(len(lg), bool)
    inT[T] = True
    Pr = max(1 - pt.sum(), 0)
    Qr = q[~inT].sum()
    kl = float((pt * np.log(pt / q[T])).sum() + (Pr * np.log(Pr / Qr) if Pr > 0 else 0))
    r = np.where(inT, 0.0, Pr * q / Qr)
    r[T] = pt
    Rg = np.array([r[groups == k].sum() for k in range(NG)])
    return kl, Rg[groups] * qt - r, qg - Rg


@pytest.mark.parametrize("teacher", ["flat", "two"])
def test_kl2_topk_float(teacher):
    """The loss and both levels' gradients against float64, for k = 1, 5, 17, 40 (one row of tied teacher logits: T the
    lowest ids); the dlogits are 0 in every group without a token of T; a masked row 0s."""
    V, NG, N = 120, 8, 6
    rng = np.random.default_rng(5)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    gl, lg = rnd_scores(rng, N, NG, 2.0), rnd_scores(rng, N, V, 2.0)
    tl, tg = rnd_scores(rng, N, V, 3.0), (rnd_scores(rng, N, NG, 2.0) if teacher == "two" else None)
    tl[0] = tl[0, 0]
    if tg is not None:
        tg[0] = tg[0, 0]
    tgt = rng.integers(0, V, N)
    tgt[3] = -1
    for k in (1, 5, 17, 40):
        if tg is None:
            idx, a, St = IH.teacher_topk(tl, k)
            pt, lpt = H2.teacher_part_flat(idx, a, St)
            e = np.exp(tl / 65536 - (tl / 65536).max(-1, keepdims=True))
            pT = e / e.sum(-1, keepdims=True)
        else:
            idx, lpt, pt = H2.teacher_topk2(tl, tg, groups, k)
            pT = np.stack([np.asarray(row) for row in
                           (H2.full_dist(tg[n], tl[n], groups)[0] / 2.0**30 for n in range(N))])
        assert (np.diff(idx, axis=-1) > 0).all()
        assert list(idx[0]) == list(range(k)) or tg is not None
        lv, dl, dgl = H2.kl2_topk_loss(lg, gl, idx, pt, lpt, tgt, groups)
        assert lv[3] == 0 and not dl[3].any() and not dgl[3].any()
        for n in (0, 1, 2, 4, 5):
            # T is the teacher's top k (by the float p: up to rounding ties)
            assert pT[n][idx[n]].min() >= np.sort(pT[n])[::-1][k - 1] - 1e-6
            kl, fdl, fdgl = float_coarse(gl[n] / 65536, lg[n] / 65536, idx[n], pT[n][idx[n]], groups)
            assert abs(lv[n] / 65536 - kl) < 3e-3 * max(1, kl), (k, n)
            assert np.all(np.abs(dl[n] / 2.0**24 - fdl) <= 3e-4 * np.abs(fdl) + 3e-6), (k, n)
            assert np.all(np.abs(dgl[n] / 2.0**24 - fdgl) <= 3e-4 * np.abs(fdgl) + 3e-5), (k, n)
            touched = np.zeros(NG, bool)
            touched[groups[idx[n]]] = True
            assert not dl[n][~touched[groups]].any()


@pytest.mark.parametrize("teacher", ["flat", "two"])
def test_kl2_topk_full_k(teacher):
    """k = V: dl and dgl are kl2_loss's, the loss up to the tail term (the teacher's rounding)."""
    V, NG, N = 72, 8, 5
    rng = np.random.default_rng(7)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    gl, lg = rnd_scores(rng, N, NG, 2.0), rnd_scores(rng, N, V, 2.0)
    tl, tg = rnd_scores(rng, N, V, 2.0), (rnd_scores(rng, N, NG, 2.0) if teacher == "two" else None)
    tgt = rng.integers(0, V, N)
    tgt[1] = -1
    if tg is None:
        idx, a, St = IH.teacher_topk(tl, V)
        pt, lpt = H2.teacher_part_flat(idx, a, St)
    else:
        idx, lpt, pt = H2.teacher_topk2(tl, tg, groups, V)
    lf, dlf, dgf = H2.kl2_loss(lg, gl, tl, tg, tgt, groups)
    lk, dlk, dgk = H2.kl2_topk_loss(lg, gl, idx, pt, lpt, tgt, groups)
    assert np.array_equal(dlk, dlf) and np.array_equal(dgk, dgf)
    assert np.abs(lk - lf).max() <= 2


def test_kl2_topk_matches_flat_topk_one_group_per_token():
    """Sanity of the coarsening: the loss of a two-level student equals the flat top-k KL (kl_topk_loss) of its flat
    logits l'_v = log q(v) (the product's log as one softmax), to rounding."""
    V, NG, N = 60, 6, 4
    rng = np.random.default_rng(9)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    gl, lg = rnd_scores(rng, N, NG, 2.0), rnd_scores(rng, N, V, 2.0)
    tl = rnd_scores(rng, N, V, 3.0)
    tgt = np.arange(N)
    lq = np.zeros((N, V), np.int64)
    _, _, members = H2.check_groups(groups, V)
    qg, lqg = H2._soft(gl)
    qt, lqt = H2._soft(lg[:, members])
    lq[:, members] = lqg[..., None] + lqt
    for k in (3, 12):
        idx, a, St = IH.teacher_topk(tl, k)
        pt, lpt = H2.teacher_part_flat(idx, a, St)
        lk = H2.kl2_topk_loss(lg, gl, idx, pt, lpt, tgt, groups)[0]
        lf = IH.kl_topk_loss(lq, tl, tgt, k)[0]
        assert np.abs(lk - lf).max() <= 8


# ---------------------------------------------------------------- the trainer

def kd_topk(d, teacher, k, steps=3):
    """kd_setup's teacher (flat or two-level) and the spec's lines and state of `steps` steps with teacher_topk=k."""
    from test_hybrid_trit_e import write_state
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    fp = np.load(d / "params.npy")
    par = IH.from_float(cfg, fp, groups=groups)
    rng = np.random.default_rng(3)
    flat = IH.Cfg(*[int(x) for x in cfg.vec()[:8]])
    if teacher == "flat":
        tpar = IH.from_float(flat, fp * (1 + rng.normal(0, 0.3, len(fp))))
    else:
        tpar = dict(par)
        tpar["grp"] = rng.integers(-32512, 32513, par["grp"].shape)
    t = write_state(tpar, d / "teacher")
    np.save(t / "cfg.npy", (flat if teacher == "flat" else cfg).vec())
    if teacher != "flat":
        np.save(t / "groups.npy", groups)
    tr = IH.Trainer(cfg, par, seed=0, steps=10, warmup=2, groups=groups, teacher=tpar, teacher_flat=teacher == "flat",
                    teacher_topk=k)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return t, lines, tr.state()


@pytest.mark.parametrize("teacher", ["flat", "two"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_topk_interpreter(tmp_path, device, teacher):
    """teacher_topk=6 into a two-level student, a flat and a two-level teacher: the tensor code (cpu) and the kernels'
    simulation (gpu) bit for bit the spec, masked targets included."""
    d = make_dir(tmp_path / "m", seed=8, masked=True)
    t, lines, state = kd_topk(d, teacher, 6, steps=2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2", "0", str(IH.LR), f"teacher={t}",
               "teacher_topk=6"], {"TERN_DEVICE": device})
    assert "top 6 tokens" in out
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("teacher", ["flat", "two"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("k", [1, 10, 72])
def test_topk_compiled(tmp_path, exe, device, teacher, k):
    d = make_dir(tmp_path / "m", seed=9, masked=True)
    t, lines, state = kd_topk(d, teacher, k)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), f"teacher={t}", f"teacher_topk={k}"],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("teacher", ["flat", "two"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_topk_cache(tmp_path, exe, device, teacher):
    """teacher_cache=DIR with a two-level student: a run with the teacher writes its part of every step, a run from the
    cache alone (no teacher=) == the spec; the files are the same from the CPU and the GPU; other windows are refused;
    a two-level teacher's cache has p in tp.npy."""
    d = make_dir(tmp_path / "m", seed=11, masked=True)
    t, lines, state = kd_topk(d, teacher, 8)
    cache = tmp_path / "cache"
    base = [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), "teacher_topk=8", f"teacher_cache={cache}"]
    run(CAP + base + [f"teacher={t}", "out=a"], {"TERN_DEVICE": device})
    assert len(list(cache.glob("step_*.ts.npy"))) == 3
    assert len(list(cache.glob("step_*.tp.npy"))) == (3 if teacher == "two" else 0)
    out = run(CAP + base + ["out=b"], {"TERN_DEVICE": device})
    assert "from the cache" in out
    assert lines_of(out) == lines
    check_state(state, d / "b")
    other = tmp_path / "cache2"
    run(CAP + base[:-1] + [f"teacher_cache={other}", f"teacher={t}", "out=c"],
        {"TERN_DEVICE": "cpu" if device == "gpu" else "gpu"})
    for f in sorted(cache.iterdir()):
        assert f.read_bytes() == (other / f.name).read_bytes(), f.name
    toks = np.load(d / "tok.npy")
    np.save(d / "tok.npy", np.roll(toks, 1, axis=1))
    r = subprocess.run(CAP + base + ["out=e"], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE=device))
    assert r.returncode != 0 and "other tokens" in r.stderr + r.stdout


CFG_WIDE = [1280, 32, 1, 2, 6, 1, 2, 24, 127, 0, 32, 20]   # 20 groups of 64: rows of 1280, 3 threadgroups of groups


@needs_metal
@pytest.mark.parametrize("teacher", ["flat", "two"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("k", [40, 256])
def test_topk_compiled_wide(tmp_path, exe, device, teacher, k):
    """A vocabulary of 1280 in 20 groups (several chunks per thread in tk_sel / tk_sel2, two simdgroups' lanes per group),
    k up to 256: bit for bit the spec."""
    d = make_dir(tmp_path / "m", cfg=CFG_WIDE, seed=13, masked=True)
    t, lines, state = kd_topk(d, teacher, k, steps=2)
    out = run(CAP + [str(exe), "steps", str(d), "2", "10", "2", "0", str(IH.LR), f"teacher={t}", f"teacher_topk={k}"],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("teacher", ["flat", "two"])
def test_topk_loss_falls(tmp_path, exe, teacher):
    """60 steps of top-8 distillation into a tiny two-level student (3 windows, 4x the default lr): the KL falls by 10x
    or more."""
    d = make_dir(tmp_path / "m", seed=8)
    t, _, _ = kd_topk(d, teacher, 8, steps=1)
    out = run(CAP + [str(exe), "steps", str(d), "60", "60", "5", "0", str(4 * IH.LR), f"teacher={t}", "teacher_topk=8"],
              {"TERN_DEVICE": "gpu"})
    loss = [int(ln.split()[3]) for ln in lines_of(out)]
    assert len(loss) == 60
    assert sum(loss[-6:]) * 10 < sum(loss[:6])
