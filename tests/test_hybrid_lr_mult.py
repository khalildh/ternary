"""Per-tensor lr multipliers in the integer hybrid trainer (examples/hybrid_int_train.tern lr_layers= lr_E= lr_grp=
lr_proj= lr_gains=; HM.LRM; spec tern/intref_hybrid.py lr_mults, Trainer(lr_mult=); docs/integer_hybrid.md "Per-layer
learning rates"): multipliers 1 reproduce the default bit for bit; a multiplier changes only the tensors it names; the
spec == the interpreter (tensor code, simulated gpu kernels) == compiled CPU / Metal, with the srm rule, trit E
(lr_E: its eta, gamma, row step) and the two-level head's group scorer (lr_grp); a train run keeps the options in
RUN/lr_mult.txt, logs the step a change took effect, and a resume with a new multiplier is deterministic."""

import shutil
import sys

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH

from test_hybrid_int import PROG, check_state, exe, lines_of, make_dir, needs_metal, run  # noqa: F401
import test_head2_train as T2
import test_hybrid_trit_e as TE

CAP = ["perl", "-e", "alarm 300; exec @ARGV"]
OPTS = ["lr_layers=1:0.5,0.C:3", "lr_E=0.25", "lr_gains=2"]
KW = dict(layers="1:0.5,0.C:3", E="0.25", gains="2")


def line(s, i):
    return (f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
            f"clips {i['clips']}")


def reference(d, steps, total, warmup, kw=None, etrit=False, groups=None):
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"), **({"groups": groups} if groups is not None else {}))
    extra = {}
    if etrit:
        par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
        extra = dict(TE.OPTS, etrit=1)
    if groups is not None:
        extra["groups"] = groups
    tr = IH.Trainer(cfg, par, seed=0, steps=total, warmup=warmup,
                    lr_mult=IH.lr_mults(cfg, **kw) if kw is not None else None, **extra)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = [line(s, tr.step(toks[s % len(toks)], tgts[s % len(tgts)])) for s in range(steps)]
    return lines, tr.state()


# ---------------------------------------------------------------- the spec

def test_spec_mults():
    """lr_mults: layer keys name every tensor of the layer, tensor keys one, factors fold as m q >> 16 in order."""
    cfg = IH.Cfg(70, 32, 2, 2, 6, 1, 2, 20)
    m = IH.lr_mults(cfg, layers="1:0.5,1.C:0.5,gf:3", E="0.25", gains="2")
    assert m["1.qkv"] == m["1.o"] == m["1.xy"] == 32768 and m["1.C"] == 16384
    assert m["1.ga"] == m["1.gm"] == 65536 and m["gf"] == 6 * 65536 and m["0.ga"] == 2 * 65536
    assert m["E"] == 16384 and m["0.qkv"] == 65536
    assert set(IH.lr_mults(cfg, layers="0:1", E="1").values()) == {65536}
    with pytest.raises(AssertionError):
        IH.lr_mults(cfg, layers="2:0.5")
    with pytest.raises(AssertionError):
        IH.lr_mults(cfg, grp="0.5")


def test_spec_only_named_tensors_change(tmp_path):
    """One step from the same parameters on the same batch (so the same gradients): with layer 1 at 0.5 only layer 1's
    tensors end differently; all multipliers 1 end exactly like no multipliers."""
    d = make_dir(tmp_path / "m", seed=3)
    cfg = IH.Cfg.load(d)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    outs = []
    for kw in (None, dict(layers="0:1,1:1"), dict(layers="1:0.5")):
        tr = IH.Trainer(cfg, par, steps=10, warmup=1, lr_mult=IH.lr_mults(cfg, **kw) if kw else None)
        tr.step(toks[0], tgts[0])
        outs.append(tr.state())
    base, ones, half = outs
    assert base.keys() == ones.keys()
    for k in base:
        assert np.array_equal(base[k], ones[k]), k
    changed = {k.split(".")[0] for k in base if not np.array_equal(base[k], half[k])}
    assert changed == {"1"}, changed
    assert not np.array_equal(base["1.C"], half["1.C"]) and not np.array_equal(base["1.ga"], half["1.ga"])


# ---------------------------------------------------------------- the trainer's paths

@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_matches_reference(tmp_path, device):
    """The tensor code and the gpu kernels' simulation == the spec with multipliers (3 steps, a 10-step schedule)."""
    d = make_dir(tmp_path / "m", seed=4)
    lines, state = reference(d, 3, 10, 2, KW)
    assert lines != reference(d, 3, 10, 2)[0]
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2", "0", str(IH.LR), *OPTS], {"TERN_DEVICE": device})
    assert "lr multipliers (Q16, x lr): E 16384, 0.C 196608, 1.qkv 32768" in out
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_matches_reference(tmp_path, exe, device):
    d = make_dir(tmp_path / "m", seed=5)
    lines, state = reference(d, 3, 10, 2, KW)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), *OPTS], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_ones_are_the_default(tmp_path, exe, device):
    """Multipliers of 1 given explicitly (through the fold: lr_layers=0:1,1:1) == the plain default, bit for bit."""
    d = make_dir(tmp_path / "m", seed=6)
    lines, state = reference(d, 3, 10, 2)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), "lr_layers=0:1,1:1", "lr_E=1", "lr_gains=1.0"],
              {"TERN_DEVICE": device})
    assert "lr multipliers" not in out
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_trit_e(tmp_path, exe, device):
    """lr_E with trit E (eta, gamma, row step x lr_E / the peak lr), CPU and the GPU batch's etrit_row."""
    d = make_dir(tmp_path / "m", seed=7)
    kw = dict(layers="0:0.5", E="0.5")
    lines, state = reference(d, 4, 10, 2, kw, etrit=True)
    assert lines != reference(d, 4, 10, 2, etrit=True)[0]
    out = run(CAP + [str(exe), "steps", str(d), "4", "10", "2", "0", str(IH.LR), *TE.ARGS, "lr_layers=0:0.5",
                     "lr_E=0.5"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_two_level_grp(tmp_path, exe, device):
    """lr_grp (the group scorer) and lr_E on a two-level head."""
    d = T2.make_dir(tmp_path / "m", seed=3)
    groups = np.load(d / "groups.npy")
    kw = dict(grp="0.25", E="1.5", layers="1.xy:0.5")
    lines, state = reference(d, 3, 10, 2, kw, groups=groups)
    out = run(CAP + [str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR), "lr_grp=0.25", "lr_E=1.5", "lr_layers=1.xy:0.5"],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_train_resume_with_new_multiplier(tmp_path, exe):
    """train mode: a run stopped at step 3 and resumed with lr_layers=1:0.5 (twice, from copies of the same state: the
    same files bit for bit), the change logged as `lr_mult 4 ...` and kept in RUN/lr_mult.txt; a later resume without
    the option keeps it (== one given it again), lr_layers=none clears it (logged)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(9)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=128",
            f"data={data}", "sched=wsd", "warmup_tokens=128", "ckpt_every=3"]
    env = {"TERN_DEVICE": "gpu"}
    cmd = CAP + [str(exe), "train"]
    a = tmp_path / "a"
    run(cmd + [str(a), "tokens=192"] + opts, env)                       # 3 steps
    assert not (a / "lr_mult.txt").exists()
    b, c = tmp_path / "b", tmp_path / "c"
    shutil.copytree(a, b)
    shutil.copytree(a, c)
    for r in (a, b):
        out = run(cmd + [str(r), "tokens=384", "lr_layers=1:0.5"] + opts, env)
        assert "resumed" in out and "lr_mult: from step 4: lr_layers=1:0.5" in out
        assert "lr multipliers (Q16, x lr): 1.qkv 32768" in out
    assert (a / "lr_mult.txt").read_text() == "lr_layers=1:0.5\n"
    assert "lr_mult 4 lr_layers=1:0.5" in (a / "log.txt").read_text().splitlines()
    for f in sorted(p.name for p in (a / "step_00006").iterdir()):
        assert (a / "step_00006" / f).read_bytes() == (b / "step_00006" / f).read_bytes(), f
    run(cmd + [str(c), "tokens=384"] + opts, env)                       # (no multiplier: a different state)
    assert not np.array_equal(np.load(a / "step_00006" / "1.C.npy"), np.load(c / "step_00006" / "1.C.npy"))
    out = run(cmd + [str(a), "tokens=576"] + opts, env)                 # kept
    assert "lr_mult: from" not in out and "1.qkv 32768" in out
    out = run(cmd + [str(b), "tokens=576", "lr_layers=1:0.5"] + opts, env)
    for f in sorted(p.name for p in (a / "step_00009").iterdir()):
        assert (a / "step_00009" / f).read_bytes() == (b / "step_00009" / f).read_bytes(), f
    out = run(cmd + [str(a), "tokens=768", "lr_layers=none"] + opts, env)
    assert "lr_mult: from step 10: none" in out and "lr multipliers" not in out
    assert (a / "lr_mult.txt").read_text() == ""
    assert "lr_mult 10 none" in (a / "log.txt").read_text().splitlines()
