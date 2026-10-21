"""Local / global attention (docs/integer_hybrid.md "Local / global attention"): a window W per (layer, head) (0:
global), a local head's query attending to the keys of its mask within W positions plus the first S (sinks); the
exact integer softmax over the kept keys (tern/intref_hybrid.py window_layout, mask_block, Trainer(window=)). The spec
against scripts/research/localglobal.py's windowed forward and against its own decoder; the trainer (CPU tensor code,
the kernels' simulation, compiled CPU and Metal; attn=stored and attn=recompute, YaRN, mixed=, qlevels) against the
spec bit for bit; a run keeps the layout in RUN/window.npy, read on a resume, by eval and by the decoders; grow carries
it."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_int_train.tern"
GEN = ROOT / "examples" / "hybrid_int_gen.tern"
on_metal = target.METAL
needs_metal = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from test_hybrid_int import make_dir, check_state, lines_of, run  # noqa: E402


def model(tmp_path, cfg, seed=31, batches=1):
    d = make_dir(tmp_path / "m", cfg=cfg, batches=batches, seed=seed)
    c = IH.Cfg.load(d)
    return d, c, IH.from_float(c, np.load(d / "params.npy"))


def trainer(d, total=10, warmup=2, **kw):
    cfg = IH.Cfg.load(d)
    return IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup, **kw)


def reference(d, steps, total, warmup, **kw):
    tr = trainer(d, total, warmup, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


# ---------------------------------------------------------------- the spec

def test_layout_and_split():
    """window_layout: window= with global layers, per-head arrays, the sinks first; all zero is no window."""
    v = IH.window_layout(3, 2, 8, glob=(1,), sinks=2)
    assert v.tolist() == [2, 8, 8, 0, 0, 8, 8]
    W, S = IH.window_split(v, 3, 2)
    assert S == 2 and W.tolist() == [[8, 8], [0, 0], [8, 8]]
    assert IH.window_split(IH.window_layout(3, 2, 0), 3, 2) is None
    assert IH.window_layout(2, 2, heads=[[1, 0], [0, 3]], sinks=0).tolist() == [0, 1, 0, 0, 3]
    with pytest.raises(AssertionError):
        IH.window_split([1, 2, 3], 3, 2)


def test_mask():
    """mask_block with windows: causal i - j < W or j < S per head; bd3 by positions t mod L; global heads keep the
    plain mask."""
    c = IH.Cfg(70, 32, 1, 2, 6, 4, 1, 12)
    lc = IH.with_window(c, [3, 0], 2)
    m = IH.mask_block(lc, 0, 12, 0, 12)
    i, j = np.arange(12)[:, None], np.arange(12)[None, :]
    assert np.array_equal(m[0], (j <= i) & ((i - j < 3) | (j < 2)))
    assert np.array_equal(m[1], j <= i)
    b = IH.with_window(c.with_mask("bd3", 2, T=12), [2, 0], 1)
    mb = IH.mask_block(b, 0, 12, 0, 12)
    base = IH.mask_block(c.with_mask("bd3", 2, T=12), 0, 12, 0, 12)
    p = np.arange(12) % 6
    assert np.array_equal(mb[0], base & ((np.abs(p[:, None] - p[None, :]) < 2) | (p[None, :] < 1)))
    assert np.array_equal(mb[1], base)


@pytest.mark.parametrize("sinks", [0, 2])
def test_forward_is_the_decoders(tmp_path, sinks):
    """Trainer(window=)'s logits: the reference decoder's step by step and its batched prefill; the first W
    positions as without windows; all-zero windows give today's integers."""
    d, cfg, par = model(tmp_path, [70, 32, 2, 2, 6, 4, 1, 40])
    tok = np.load(d / "tok.npy")[0]
    win = IH.window_layout(2, 2, heads=[[5, 0], [3, 7]], sinks=sinks)
    f0 = IH.Trainer(cfg, par).forward(tok, tok)["logits"]
    f1 = IH.Trainer(cfg, par, window=win).forward(tok, tok)["logits"]
    assert not np.array_equal(f0, f1) and np.array_equal(f0[:3], f1[:3])
    assert np.array_equal(IH.Trainer(cfg, par, window=IH.window_layout(2, 2, 0)).forward(tok, tok)["logits"], f0)
    assert np.array_equal(HD.train_logits(cfg, par, tok, window=win), f1)
    dec = HD.Decoder(cfg, par, tmax=40, window=win)
    assert np.array_equal(np.stack([dec.step(np.array([t]))[0] for t in tok]), f1)
    dec = HD.Decoder(cfg, par, tmax=40, window=win)
    assert np.array_equal(dec.prefill(tok.reshape(-1, 1), chunk=7)[0], f1[-1])


def test_spec_is_localglobal(tmp_path):
    """scripts/research/localglobal.py's windowed attention (wattend: the last W keys, no sinks) is the spec's with
    S = 0 (its sattend: the spec's mask per head, and IH.attend itself), so its measurements are the spec's."""
    import localglobal as LG
    d, cfg, par = model(tmp_path, [70, 32, 3, 2, 6, 4, 1, 48])
    w = np.random.default_rng(2).integers(0, 70, 49)
    local = {(0, 0), (0, 1), (2, 1)}
    try:
        LG.set_config(local, cfg, 9)
        a = LG.nll_of(w, cfg, par, 0, 0)
        LG.set_config(local, cfg, 9, sinks=0, spec=True)
        b = LG.nll_of(w, cfg, par, 0, 0)
        LG.IH.attend = lambda q, k, v, c: LG.sattend(q, k, v, c, whole=True)
        LG.STATE["layer"] = 0
        e = LG.nll_of(w, cfg, par, 0, 0)
        LG.set_config(set(), cfg, 9)
        base = LG.nll_of(w, cfg, par, 0, 0)
    finally:
        IH.attend = LG._ATTEND
    assert np.array_equal(a, b) and np.array_equal(a, e) and not np.array_equal(a, base)
    # and the Trainer's own forward with that layout
    tr = IH.Trainer(IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 48, cfg.CQ), par,
                    window=LG.layout(local, cfg.NL, cfg.H, 9, 0))
    lg = tr.forward(w[:-1], w[1:])["logits"].astype(np.float64) / 65536.0
    mx = lg.max(-1, keepdims=True)
    lp = lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))
    assert np.allclose(-lp[np.arange(48), w[1:]], a)


def test_recompute_is_stored_and_windows_train(tmp_path):
    """Windows change the step; attn=recompute equals stored with them (several chunks); mixed= (full and bd3
    diffusion steps) and qlevels run with them; the gradient of the first rows' loss ignores what lies outside."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 40], batches=2, seed=32)
    win = IH.window_layout(2, 2, heads=[[4, 0], [6, 9]], sinks=1)
    a = reference(d, 2, 10, 2)
    b = reference(d, 2, 10, 2, window=win)
    c = reference(d, 2, 10, 2, window=win, attn="recompute", attn_chunk=8)
    assert a[0] != b[0] and b[0] == c[0]
    for k in b[1]:
        assert np.array_equal(b[1][k], c[1][k]), k
    for kw in (dict(mixed=2), dict(mixed=1, dmode="bd3", dblock=4, dlen=40, dbatch=2), dict(qlevels=4)):
        x = reference(d, 2, 10, 2, window=win, **kw)
        y = reference(d, 2, 10, 2, window=win, attn="recompute", attn_chunk=8, **kw)
        assert x[0] == y[0] and x[0] != reference(d, 2, 10, 2, **kw)[0], kw


# ---------------------------------------------------------------- the trainer against the spec

def steps_cmd(pre, d, steps, extra):
    return pre + ["steps", str(d), str(steps), "10", "2", "0", str(IH.LR), f"window_heads={d / 'win.npy'}"] + extra


def windowed(tmp_path, cfg, heads, sinks, seed=34, batches=2):
    d = make_dir(tmp_path / "m", cfg=cfg, batches=batches, seed=seed)
    win = IH.window_layout(cfg[2], cfg[3], heads=heads, sinks=sinks)
    np.save(d / "win.npy", win)
    return d, win


def mixed_reference(d, steps, total, warmup, m, **kw):
    import test_hybrid_mixed as TM
    return TM.reference(d, steps, total, warmup, m=m, **kw)


INTERP = "interp"
# (device, cfg, windows per layer and head, sinks, extra options, spec options)
SIM = [
    ("cpu", [70, 32, 2, 2, 6, 4, 2, 40], [[4, 0], [6, 9]], 1, [], {}),
    ("cpu", [70, 32, 1, 2, 6, 1, 2, 40], [[7, 3]], 0, ["qlevels=4"], dict(qlevels=4)),
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], [[4, 0], [6, 9]], 1, [], {}),
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 160], [[33, 70]], 3, [], {}),
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 160], [[33, 70]], 3, ["attn=recompute", "attn_chunk=32"],
     dict(attn="recompute", attn_chunk=32)),
    ("gpu", [70, 32, 1, 2, 6, 1, 1, 64], [[9, 0]], 2, ["qlevels=1", "rope=yarn", "yarn=256", "yarn_base=16"],
     dict(qlevels=1, yarn=256, yarn_t0=16)),
]
SIM_IDS = ["cpu", "cpu-q4-kvq1-s0", "sim", "sim-T160-skip", "sim-T160-rc", "sim-yarn-q1"]


@pytest.mark.parametrize("device,cfg,heads,sinks,extra,kw", SIM, ids=SIM_IDS)
def test_interpreter_matches_reference(tmp_path, device, cfg, heads, sinks, extra, kw):
    """window_heads= in the tensor code and in the kernels' simulation (stored, recomputed past several 32-key
    slices, YaRN, quantized queries): 2 steps, the step lines and every state array equal the spec's."""
    d, win = windowed(tmp_path, cfg, heads, sinks)
    lines, state = reference(d, 2, 10, 2, window=win, **kw)
    out = run(steps_cmd([sys.executable, "-m", "tern", str(PROG)], d, 2, extra), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_mixed(tmp_path, device):
    """mixed=2 (block diffusion's bd3 mask, windows over RoPE positions t mod L) with windows: the spec's steps."""
    m = dict(mixed=2, dlen=8, dblock=4)
    d, win = windowed(tmp_path, [70, 32, 2, 2, 6, 4, 2, 16], [[3, 0], [5, 2]], 1)
    lines, state = mixed_reference(d, 4, 8, 2, m, window=win)
    assert lines != mixed_reference(d, 4, 8, 2, m)[0]
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR),
               f"window_heads={d / 'win.npy'}"] + [f"{k}={v}" for k, v in m.items()], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def cap(exe, t=300):
    return ["perl", "-e", f"alarm {t}; exec @ARGV", str(exe)]


COMPILED = [
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, [[4, 0], [6, 9]], 1, [], {}),
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, [[4, 0], [6, 9]], 1, ["attn=recompute", "attn_chunk=32"],
     dict(attn="recompute", attn_chunk=32)),
    ("cpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, [[4, 0], [6, 9]], 1, [], {}),
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 300], 2, [[40, 70]], 3, ["attn=recompute", "attn_chunk=64"],
     dict(attn="recompute", attn_chunk=64)),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 1100], 2, [[100, 0]], 1, [], {}),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 1100], 1, [[100, 300]], 1, ["attn=recompute", "attn_chunk=256", "qlevels=4"],
     dict(attn="recompute", attn_chunk=256, qlevels=4)),
]
COMPILED_IDS = ["gpu", "gpu-rc", "cpu", "T300-rc-skip", "T1100-DH96", "T1100-DH96-rc-q4"]


@needs_metal
@pytest.mark.parametrize("device,cfg,steps,heads,sinks,extra,kw", COMPILED, ids=COMPILED_IDS)
def test_compiled_matches_reference(tmp_path, exe, device, cfg, steps, heads, sinks, extra, kw):
    """Compiled, against the spec (step lines, every state array): stored and recomputed attention, the tiles and
    slices below the windows skipped (T 300, T 1100 with a head size of 96 and windows of 100 / 300 keys)."""
    d, win = windowed(tmp_path, cfg, heads, sinks, seed=35, batches=steps)
    lines, state = reference(d, steps, 10, 2, window=win, **kw)
    out = run(steps_cmd(cap(exe), d, steps, extra), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_mixed(tmp_path, exe, device):
    """mixed=2 with windows, compiled (CPU and Metal), T 64 (bd3 windows of 2 x 32 rows)."""
    m = dict(mixed=2, dlen=32, dblock=8)
    d, win = windowed(tmp_path, [70, 32, 2, 2, 6, 4, 1, 64], [[10, 0], [20, 7]], 2)
    lines, state = mixed_reference(d, 4, 8, 2, m, window=win)
    out = run(cap(exe) + ["steps", str(d), "4", "8", "2", "0", str(IH.LR), f"window_heads={d / 'win.npy'}"] +
              [f"{k}={v}" for k, v in m.items()], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
