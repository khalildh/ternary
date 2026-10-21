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
