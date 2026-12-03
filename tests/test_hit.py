"""Integer Hierarchical Diffusion Transformer (examples/hit_int.tern, docs/hit.md): the tern program against its numpy
spec (hit/intref.py) bit for bit, interpreted and compiled, in all three modes; the spec's merge tree, grouping, data
and noise; and, where JAX is installed, the grouping backward against autodiff of its float twin (hit/gradcheck.py)."""

import subprocess
import sys

import numpy as np
import pytest

from hit import intref as R
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hit_int.tern"
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)
SMALL = dict(B=4, IMG=8, D=16, H=2, F=32, DG=8, NT=8, ncal=1)
TEXT = "examples/hit_summary.tern"          # a small text corpus for the text mode


def args_of(steps, every, neval, **kw):
    return [f"steps={steps}", f"every={every}", f"neval={neval}"] + [f"{k}={v}" for k, v in kw.items()]


def run_tern(args, exe=None):
    cmd = [exe] if exe else [sys.executable, "-m", "tern", str(PROG)]
    r = subprocess.run(cmd + args, capture_output=True, text=True, cwd=ROOT, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def run_spec(steps, every, neval, **kw):
    lines = []
    R.run(R.Config(**kw), steps, every, neval, log=lines.append)
    return lines


@pytest.mark.parametrize("kw", [
    dict(SMALL, mode=1),
    dict(SMALL, mode=1, r=4, lam=60, NM=1, ND=2),             # stronger compression, no compression loss
    dict(SMALL, mode=0),                                    # no grouping: every block at full resolution
    dict(SMALL, mode=2),                                    # the fixed grid grouping
    dict(SMALL, mode=1, pred=1),                            # velocity prediction
    dict(SMALL, mode=0, pred=2, levels=1, tadd=1),           # EDM preconditioning, per-level losses, time on every token
    dict(SMALL, mode=1, disc=1),                            # masked discrete diffusion, its sampler
    dict(SMALL, mode=2, disc=1, ZS=8),
    dict(SMALL, mode=1, disc=1, wq=1, alibi=65536, posfix=1, alpha=16384, nsteps=4),   # the hybrid's weights
    dict(SMALL, mode=0, pred=2, wq=1, lr=8388608),
    dict(SMALL, mode=0, pred=1, wq=1, sched=1, start=2, total=10, warmup=3),    # the schedule, a later start
    dict(SMALL, mode=1, text=1, corpus=TEXT),                                     # bytes of a text file
    dict(SMALL, mode=0, text=1, corpus=TEXT, wq=1, levels=1, alibi=65536, posfix=1),
    dict(SMALL, mode=2, text=1, corpus=TEXT),
    dict(SMALL, mode=1, loop=3, wq=1, pred=1),                                    # looped middle blocks
    dict(SMALL, mode=0, loop=2, text=1, corpus=TEXT),
    dict(SMALL, mode=3),                                                          # prototype grouping (e-means)
    dict(SMALL, mode=3, KP=8, pa=2, wq=1, pred=1, loop=2),
    dict(SMALL, mode=3, text=1, corpus=TEXT, KP=16),
])
def test_matches_spec(kw):
    want = run_spec(3, 3, 1, **kw)
    assert run_tern(args_of(3, 3, 1, **kw)) == want
    assert want[-1].startswith("sample") or want[-1].startswith("|")


@native
def test_compiled_matches_interpreter(tmp_path):
    exe = str(tmp_path / "hit_int")
    build(PROG.read_text(), exe, str(PROG))
    for kw in (dict(mode=1), dict(mode=2), dict(mode=1, disc=1), dict(mode=1, text=1, corpus=TEXT), dict(mode=3)):
        args = args_of(3, 3, 1, **dict(SMALL, **kw))
        assert run_tern(args, exe=exe) == run_tern(args)


def average_linkage(S):
    """the reference merge tree of one example (Q23 floor means, ties: the first pair in row-major order)."""
    N = len(S)
    clusters = {i: [i] for i in range(N)}
    out = []
    for _ in range(N - 1):
        best = None
        for a in sorted(clusters):
            for b in sorted(clusters):
                if a < b:
                    tot = sum(int(S[i, j]) for i in clusters[a] for j in clusters[b])
                    m = (tot << 8) // (len(clusters[a]) * len(clusters[b]))
                    if best is None or m > best[0]:
                        best = (m, a, b)
        m, a, b = best
        out.append((m, sorted(clusters[a]), sorted(clusters[b])))
        clusters[a] = clusters[a] + clusters.pop(b)
    return out


def test_merge_tree_is_average_linkage():
    rng = np.random.default_rng(0)
    q = rng.integers(-128, 129, (3, 12, 6))
    S = np.einsum("bid,bjd->bij", q, q)
    net = R.IntHiT(R.Config(**SMALL))
    hts, U, V, labh = net.cluster(S, None)
    for b in range(3):
        ref = average_linkage(S[b])
        assert [m for m, _, _ in ref] == hts[b].tolist()
        assert [u for _, u, _ in ref] == [np.nonzero(U[b, m])[0].tolist() for m in range(11)]
        assert [v for _, _, v in ref] == [np.nonzero(V[b, m])[0].tolist() for m in range(11)]
        assert (np.diff(hts[b]) <= 0).all()                                 # heights never increase
    # a threshold keeps exactly the merges at or above it
    tau = int(hts[0, 5])
    _, _, _, labh = net.cluster(S, tau)
    assert len(np.unique(labh[0])) == 12 - int((hts[0] >= tau).sum())
    for b in range(3):
        for i in range(12):
            assert labh[b, i] <= i and labh[b, labh[b, i]] == labh[b, i]     # labels are cluster minima


def test_grouping_pools_and_calibrates():
    c = R.Config(**SMALL)
    net = R.IntHiT(c)
    net.calibrate(1)
    xt, cls, j, x, _ = net.train_batch(1000)
    s, valid = net.embed(xt, j, cls)
    H = net.blocks_fwd(range(c.NE), s, valid, [])[:, 2:]
    gt = net.group_fwd(H)
    A, Mem, gv = gt["A"], gt["Mem"], gt["gv"]
    assert (np.abs(A.sum(-1) - 32768) <= A.shape[-1]).all()                  # Q15 rows
    assert (A[~np.broadcast_to(gv[:, None, :], A.shape)] == 0).all()        # no weight on padding groups
    assert (Mem.sum(-1) == 1).all() and (Mem.sum(1)[gv] > 0).all()
    assert (gt["Kb"] == gv.sum(1)).all()
    # the calibrated threshold keeps about N / r groups per example on the calibration batch
    xt, cls, j, _, _ = net.train_batch(8000000)
    s, valid = net.embed(xt, j, cls)
    S, _ = net.affinity(net.blocks_fwd(range(c.NE), s, valid, [])[:, 2:])
    _, _, _, labh = net.cluster(S, net.tau)
    groups = sum(len(np.unique(l)) for l in labh)
    assert abs(groups - c.B * c.N // c.r) <= c.B


def test_prototypes():
    """mode 3: the prototypes stay unit length, revival moves mass from the heaviest to the dead ones, every token is
    in the group of its nearest prototype."""
    c = R.Config(**dict(SMALL, mode=3))
    net = R.IntHiT(c)
    net.init_protos()
    for t in range(6):
        net.step(1000 + 4 * t)
    n = np.sqrt((net.PQ.astype(float) ** 2).sum(1)) / 2 ** 23
    assert (np.abs(n - 1) < 1e-3).all()
    PN = np.array([1000, 5, 400, 900, 0, 1000] + [500] * (c.KP - 6), np.int64)
    net.PN = PN.copy()
    P0 = net.PQ.copy()
    net.proto_revive()                                     # dead: 1 and 4 (below a tenth of the mean)
    assert net.PN[[0, 1, 4, 5]].tolist() == [500, 500, 500, 500] and (net.PQ[1] != P0[1]).any()
    assert ((net.PQ[0] + net.PQ[1]) // 2 == P0[0]).all() or (np.abs(net.PQ[0] + net.PQ[1] - 2 * P0[0]) <= 1).all()
    xt, cls, j = net.train_batch(1000)[:3]
    s, valid = net.embed(xt, j, cls)
    gt = net.group_fwd(net.blocks_fwd(range(c.NE), s, valid, [])[:, 2:])
    qn = gt["ac"][3]
    near = (qn @ R.rshr(net.PQ, 16).T).argmax(-1)
    assert (near == gt["lab"]).all()
    for b in range(c.B):                                   # one group per prototype used
        assert gt["Kb"][b] == len(np.unique(near[b]))


@pytest.mark.parametrize("mode", [1, 3])
def test_resume_is_exact(tmp_path, mode):
    """wq: 2 steps, a checkpoint, 2 more from it == 4 steps (the step-4 evaluation and the samples)."""
    kw = dict(SMALL, mode=mode, disc=1, wq=1, sched=1, total=4)
    keep = lambda lines: [l for l in lines if l.startswith(("step 4", "sample"))]
    whole = keep(run_tern(args_of(4, 2, 1, **kw)))
    ck = str(tmp_path / "ck")
    run_tern(args_of(2, 2, 1, **kw) + [f"save={ck}"])
    resumed = keep(run_tern(args_of(2, 2, 1, **kw) + ["start=2", f"load={ck}"]))
    assert resumed == whole and len(whole) > 1


def test_discrete_masking_and_sampler():
    c = R.Config(**dict(SMALL, disc=1))
    net = R.IntHiT(c)
    xin, cls, j, idx, lab, msk = net.train_batch(1000)
    assert (msk.sum(1) == net.masked_count(j)).all()                     # exactly the level's count is masked
    v = xin.reshape(c.B, c.N, c.PP, R.NPAL + 1) // 64
    assert (v.sum(-1) == 1).all() and (v[..., R.NPAL] == msk[:, :, None]).all()
    img = R.unpatchify(idx[..., None], c.PS, 1)[..., 0]
    assert (R.PAL[img] == R.images(c.B, c.IMG, c.seed, 1000)[0]).all()  # the indices are the image's colours
    out = net.disc_sample(5, 1)
    assert out.shape == (c.B, c.IMG, c.IMG) and out.min() >= 0 and out.max() < R.NPAL


def test_text_data(tmp_path):
    f = tmp_path / "t.txt"
    f.write_bytes(b"ab\n\nlonger than four\nx\xc3\xa9")
    L = R.text_lines(str(f), 4)
    assert L.tolist() == [[97, 98, 10, 10], [10] * 4, list(b"long"), [120, 195, 169, 10]]
    assert R.byte_class(np.array([32, 10, 97, 90, 48, 95, 200, 33, 123])).tolist() == [0, 0, 1, 1, 1, 1, 1, 2, 2]
    for v in range(-128, 128):                                              # the trit code is balanced ternary
        assert sum(int(t) * 3 ** k for k, t in enumerate(R.trit_code(np.array(v), 6))) == v
    p = np.array([1, 2, 3, 1000, 1 << 24])
    assert (np.abs(R.log2q10(p) / 1024 - np.log2(p)) < 2 / 1024).all()


def test_data():
    img, cls, lab = R.images(64, 16, 3, 1)
    assert img.shape == (64, 16, 16, 3) and set(np.unique(cls)) == {0, 1, 2, 3}
    for b in range(64):
        pix = img[b].reshape(-1, 3)
        assert all(in_palette(p) for p in pix)                               # palette colours only
        assert (lab[b] > 0).any()                                           # at least one object pixel
    p = R.patchify(img, 2)
    assert (R.unpatchify(p, 2, 3) == img).all()
    n = R.noise((200, 100), 3, 2)
    assert abs(n.mean()) < 1 and abs(n.std() - 64) < 1


def in_palette(p):
    return any((p == q).all() for q in R.PAL)


def test_backward_matches_autodiff():
    pytest.importorskip("jax")
    from hit import gradcheck

    for lam, up in ((60, True), (4, False)):
        out = gradcheck.check(R.Config(B=4, lam=lam), up, log=lambda s: None)
        assert min(v for k, v in out.items() if up or k != "skip") > 0.99, out
