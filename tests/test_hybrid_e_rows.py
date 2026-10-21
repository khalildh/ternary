"""E's per-step work on the batch's rows (docs/integer_hybrid.md "E's per-step cost"): the two-level trainer's GPU path
writes E's gradient only on the rows a step touches (egrow: the target groups' rows and the input tokens'; the
embedding's gradient through first positions, eslot / escatter_rows / egrad_rows on the flat head), the rule reads no
gradient of the other rows and keeps E's members-order copies itself (no eperm per step), and the half copies are
written only where a weight changed. The same integers as before: bit for bit the spec (tern/intref_hybrid.py), on
batches that leave most groups and some input tokens' rows untouched, clipped and unclipped steps, in the interpreter
(tensor code and the kernels' simulation) and compiled (CPU and Metal). elazy=1, the lazy rule (a semantic change: an
untouched row of E is not stepped): the same paths against Trainer(elazy=1), and different from the exact rule."""

import sys

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH

from test_hybrid_int import PROG, check_state, exe, lines_of, needs_metal, run  # noqa: F401

CFG = [72, 32, 2, 2, 6, 1, 2, 20, 127, 0, 32, 24]   # 24 groups of 3; N = 40
CAP = ["perl", "-e", "alarm 300; exec @ARGV"]


def make_dir(d, seed=0, batches=3, cfg=CFG):
    """Random float parameters; targets from groups 0-4 (a fifth masked), inputs from groups 3-8: most of E's rows
    untouched by a step, some touched only as inputs."""
    d.mkdir(parents=True, exist_ok=True)
    V, D, NL, H, F, _, B, T = cfg[:8]
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    np.save(d / "cfg.npy", np.array(cfg, dtype=np.int64))
    np.save(d / "params.npy", np.concatenate(parts).astype(np.float32))
    groups = H2.balanced_groups(V, cfg[11], rng.permutation(V))
    np.save(d / "groups.npy", groups)
    allowed = np.flatnonzero(groups < 5)
    tok = rng.choice(np.flatnonzero((groups >= 3) & (groups < 9)), size=(batches, B * T))
    tgt = rng.choice(allowed, size=(batches, B * T)).astype(np.int64)
    tgt[:, ::5] = -1
    np.save(d / "tok.npy", tok.astype(np.int64))
    np.save(d / "tgt.npy", tgt)
    return d


def reference(d, steps, total, warmup, clip=1, elazy=0):
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy"), groups=groups), seed=0, steps=total,
                    warmup=warmup, groups=groups, clip=clip, elazy=elazy)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        tok, tgt = toks[s % len(toks)], tgts[s % len(tgts)]
        if s == 0:
            assert tr.touched(tok, tgt).sum() < cfg.V // 2
        i = tr.step(tok, tgt)
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


def args(clip, elazy):
    return ["0", str(IH.LR), f"clip={clip}", f"elazy={elazy}"]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("clip,elazy", [(1, 0), (0, 0), (1, 1)])
def test_interpreter(tmp_path, device, clip, elazy):
    d = make_dir(tmp_path / "m", seed=1)
    lines, state = reference(d, 3, 10, 2, clip, elazy)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2", *args(clip, elazy)],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    if clip == 1:
        assert "gmul 65536" not in lines[0]                  # (a clipped step)
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("clip,elazy", [(1, 0), (0, 0), (1, 1), (0, 1)])
def test_compiled(tmp_path, exe, device, clip, elazy):
    d = make_dir(tmp_path / "m", seed=2)
    lines, state = reference(d, 4, 10, 2, clip, elazy)
    out = run(CAP + [str(exe), "steps", str(d), "4", "10", "2", *args(clip, elazy)], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_rule_rows_of_576(tmp_path, exe):
    """F = 24: the cube's rows of F^2 = 576 values take the rule's 128-thread kernel (rule16m), bit for bit."""
    d = make_dir(tmp_path / "m", seed=4, cfg=CFG[:4] + [24] + CFG[5:])
    lines, state = reference(d, 3, 10, 2)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_lazy_is_a_different_rule(tmp_path):
    """elazy=1 leaves an untouched row of E exactly as it was (the exact rule moves such rows: momentum, weight
    decay)."""
    d = make_dir(tmp_path / "m", seed=3)
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    for lz in (0, 1):
        tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy"), groups=groups), seed=0, steps=10, warmup=2,
                        groups=groups, elazy=lz)
        tr.step(toks[0], tgts[0])
        before, m0, e0 = tr.st["E"].P.copy(), tr.st["E"].m.copy(), tr.st["E"].e.copy()
        rows = tr.touched(toks[1], tgts[1])
        tr.step(toks[1], tgts[1])
        moved = (tr.st["E"].P != before).any(axis=1) | (tr.st["E"].m != m0).any(axis=1) | (tr.st["E"].e != e0)
        assert moved[rows].any() and (~rows).any()
        assert moved[~rows].any() == (lz == 0)


# ---------------------------------------------------------------- trit E (etrit=1) on the gathered head
#
# With trit E the GPU path takes egrow too on the steps whose trit step is in the batch (etrit_row, from the update's
# second step on): etrit_row reads no gradient of a row with RF = 0 (g = 0) but still steps it. The same integers as
# the full table (dw_convg + rowsq + etrit_row on all of E.G).

def trit_reference(d, steps, total, warmup, clip=1):
    from test_hybrid_trit_e import OPTS
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    tr = IH.Trainer(cfg, par, seed=0, steps=total, warmup=warmup, groups=groups, clip=clip, etrit=1, **OPTS)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        tok, tgt = toks[s % len(toks)], tgts[s % len(tgts)]
        if s == 0:
            assert tr.touched(tok, tgt).sum() < cfg.V // 2
        i = tr.step(tok, tgt)
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state(), tr


def trit_args(clip, extra=()):
    from test_hybrid_trit_e import ARGS
    return ["0", str(IH.LR), f"clip={clip}", *ARGS, *extra]


def test_trit_untouched_rows_move(tmp_path):
    """The trit update moves E's untouched rows (their accumulators decay and take their rounding draw): the fast
    path must still step them, on g = 0."""
    d = make_dir(tmp_path / "m", seed=5)
    _, _, tr = trit_reference(d, 1, 10, 2)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    rows = tr.touched(toks[1], tgts[1])
    V = IH.Cfg.load(d).V
    a0 = tr.state()["E.tacc"].reshape(V, -1).copy()
    tr.step(toks[1], tgts[1])
    a1 = tr.state()["E.tacc"].reshape(V, -1)
    assert (~rows).any() and (a1 != a0)[~rows].any()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("clip", [1, 0])
def test_trit_interpreter(tmp_path, device, clip):
    """gpu: the kernels' simulation, egrow + etrit_row on RF from the update's second step on."""
    d = make_dir(tmp_path / "m", seed=6)
    lines, state, _ = trit_reference(d, 3, 10, 2, clip)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2", *trit_args(clip)],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu", "gpu-cpustep"])
@pytest.mark.parametrize("clip", [1, 0])
def test_trit_compiled(tmp_path, exe, device, clip):
    """gpu-cpustep (etrit_gpu=0): E's step on the CPU after each batch, on the full gradient table (no egrow)."""
    d = make_dir(tmp_path / "m", seed=7)
    lines, state, _ = trit_reference(d, 5, 10, 2, clip)
    extra = ["etrit_gpu=0"] if device == "gpu-cpustep" else []
    out = run(CAP + [str(exe), "steps", str(d), "5", "10", "2", *trit_args(clip, extra)],
              {"TERN_DEVICE": device.split("-")[0]})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
