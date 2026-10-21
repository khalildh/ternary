"""The two-level output head in the integer hybrid trainer (examples/hybrid_int_train.tern head=two groups=FILE;
hybrid_int_model.tern xent2, hybrid_int_kernels.tern xent2) against its spec tern/intref_head2.py through
tern/intref_hybrid.py Trainer(groups=): the step lines and the final state (the group scorer "grp" included) bit for bit
in the interpreter (tensor code, and the simulated gpu kernels) and compiled (CPU and Metal); train mode with head=two:
the map and the scorer in every checkpoint, from= a flat checkpoint (the scorer initialized from E), a resume and eval
that reproduce the run's own numbers."""

import sys

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH

from test_hybrid_int import PROG, check_state, exe, lines_of, needs_metal, run  # noqa: F401

CFG = [72, 32, 2, 2, 6, 1, 2, 20, 127, 0, 32, 8]   # V D NL H F KVQ B T CQ DI D0 NG: 8 groups of 9


def make_dir(d, cfg=CFG, batches=3, seed=0, masked=False):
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
    np.save(d / "groups.npy", H2.balanced_groups(V, cfg[11], rng.permutation(V)))
    w = rng.integers(0, V, size=(batches, B * T + 1))
    tgt = w[:, 1:].astype(np.int64)
    if masked:
        tgt[:, ::5] = -1
    np.save(d / "tok.npy", w[:, :-1].astype(np.int64))
    np.save(d / "tgt.npy", tgt)
    return d


def reference(d, steps, total, warmup):
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy"), groups=groups), seed=0, steps=total,
                    warmup=warmup, groups=groups)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_matches_reference(tmp_path, device):
    """The tensor code and the gpu kernels' simulation (races, barriers, exact matrix sums checked); with masked targets."""
    d = make_dir(tmp_path / "m", seed=1, masked=device == "cpu")
    lines, state = reference(d, 2, 10, 2)
    assert "grp" in state
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
    assert np.array_equal(np.load(d / "tern" / "groups.npy"), np.load(d / "groups.npy"))


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_matches_reference(tmp_path, exe, device):
    d = make_dir(tmp_path / "m", seed=2, masked=device == "gpu")
    lines, state = reference(d, 3, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_train_from_flat_resume_eval(tmp_path, exe):
    """train mode: a flat run, then head=two groups= from its checkpoint (the scorer initialized from E's rows: as the
    spec's init_grp), stopped and resumed bit for bit like an unstopped run, eval reproducing a logged val loss."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(6)
    rng.integers(0, 72, 20000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 72, 3000).astype(np.uint16).tofile(data / "valid.bin")
    gf = tmp_path / "groups.npy"
    np.save(gf, H2.balanced_groups(72, 8, rng.permutation(72)))
    shape = ["vocab=72", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=128", f"data={data}"]
    env = {"TERN_DEVICE": "gpu"}
    cap = ["perl", "-e", "alarm 300; exec @ARGV", str(exe)]
    base = tmp_path / "base"
    run(cap + ["train", str(base), "tokens=320"] + shape + common, env)
    ck = base / "step_00005"
    opts = [f"from={ck}", "head=two", f"groups={gf}", "tokens=640", "ckpt_every=4"] + common
    a, b = tmp_path / "a", tmp_path / "b"
    out = run(cap + ["train", str(a)] + opts, env)
    assert "no group scorer, initialized" in out and "two-level head: 8 groups of 9" in out
    assert list(np.load(a / "cfg.npy")) == [72, 32, 2, 2, 6, 4, 2, 32, 127, 0, 32, 8]
    assert np.array_equal(np.load(a / "groups.npy"), np.load(gf))
    run(cap + ["train", str(b)] + opts + ["stop=4"], env)
    out = run(cap + ["train", str(b)] + opts, env)
    assert "resumed" in out
    for step in ("step_00008", "step_00010"):
        fa = sorted(p.name for p in (a / step).iterdir())
        assert "grp.npy" in fa and "groups.npy" in fa
        assert fa == sorted(p.name for p in (b / step).iterdir())
        for f in fa:
            assert (a / step / f).read_bytes() == (b / step / f).read_bytes(), (step, f)
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap + ["ev" + "al", str(a / "step_00010")] + common, env)
    assert float(out.split()[-1]) == float(val)


CFG_MIX = [72, 32, 2, 2, 6, 4, 2, 16, 127, 0, 32, 8]          # N 32 = 2 windows of 2 x dlen 8
MIX = ["mixed=2", "dlen=8", "dblock=4"]


def mixed_reference(d, steps, total, warmup):
    """The spec's lines and state of mixed=2 block diffusion (dlen 8, blocks of 4) with the two-level head."""
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy"), groups=groups), seed=0, steps=total,
                    warmup=warmup, groups=groups, mixed=2, dmode="bd3", dlen=8, dblock=4, dbatch=cfg.N // 16)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        tok, tgt = toks[s % len(toks)], tgts[s % len(tgts)]
        if tr.is_diff(s + 1):
            tok, tgt = tok[:cfg.N // 2], np.abs(tgt[:cfg.N // 2])
        i = tr.step(tok, tgt)
        assert i["diff"] == int(tr.is_diff(s + 1))
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mixed_interpreter(tmp_path, device):
    """Block diffusion (mixed=2) with the two-level head: the diffusion steps' loss over the masked positions is
    -log p(group) - log p(token | group), both levels' dlogits weighted by the row's weight; AR and diffusion steps
    bit for bit the spec (the tensor code; the gpu kernels' simulation)."""
    d = make_dir(tmp_path / "m", cfg=CFG_MIX, seed=5, masked=True)
    lines, state = mixed_reference(d, 4, 8, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + MIX,
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mixed_compiled(tmp_path, exe, device):
    d = make_dir(tmp_path / "m", cfg=CFG_MIX, seed=6, masked=True)
    lines, state = mixed_reference(d, 4, 8, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + MIX,
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


CFG_TILES = [1200, 160, 1, 2, 6, 1, 2, 48, 127, 0, 160, 2]   # 2 groups of 600: several tiles in every gathered GEMM


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_gathered_tiles_compiled(tmp_path, exe, device):
    """The gathered head (only the target groups' logits; hybrid_int_kernels.tern immg and its quantizers) with groups of
    600 tokens (5 column tiles), D 160 (2 dX column tiles, 5 dW row tiles) and ~45 rows per group (2 row tiles and
    padding), masked targets: bit for bit the spec."""
    d = make_dir(tmp_path / "m", cfg=CFG_TILES, seed=4, masked=True)
    lines, state = reference(d, 2, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
