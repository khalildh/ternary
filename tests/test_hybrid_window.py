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
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 160], [[33, 0]], 3, ["attn_grid=2"], {}),
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 160], [[33, 70]], 3, ["attn=recompute", "attn_chunk=32", "attn_grid=2"],
     dict(attn="recompute", attn_chunk=32)),
]
SIM_IDS = ["cpu", "cpu-q4-kvq1-s0", "sim", "sim-T160-skip", "sim-T160-rc", "sim-yarn-q1", "sim-T160-grid1",
           "sim-T160-rc-grid1"]


@pytest.mark.parametrize("device,cfg,heads,sinks,extra,kw", SIM, ids=SIM_IDS)
def test_interpreter_matches_reference(tmp_path, device, cfg, heads, sinks, extra, kw):
    """window_heads= in the tensor code and in the kernels' simulation (stored, recomputed past several 32-key
    slices, YaRN, quantized queries): 2 steps, the step lines and every state array equal the spec's."""
    d, win = windowed(tmp_path, cfg, heads, sinks)
    lines, state = reference(d, 2, 10, 2, window=win, **kw)
    out = run(steps_cmd([sys.executable, "-m", "tern", str(PROG)], d, 2, extra), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device,grid", [("cpu", 1), ("gpu", 1), ("gpu", 2)])
def test_interpreter_mixed(tmp_path, device, grid):
    """mixed=2 (block diffusion's bd3 mask, windows over RoPE positions t mod L) with windows: the spec's steps (on the
    GPU also with grids one tile wide, attn_grid=2: every threadgroup loops its row tile's key tiles)."""
    m = dict(mixed=2, dlen=8, dblock=4)
    d, win = windowed(tmp_path, [70, 32, 2, 2, 6, 4, 2, 16], [[3, 0], [5, 2]], 1)
    lines, state = mixed_reference(d, 4, 8, 2, m, window=win)
    assert lines != mixed_reference(d, 4, 8, 2, m)[0]
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR),
               f"window_heads={d / 'win.npy'}", f"attn_grid={grid}"] + [f"{k}={v}" for k, v in m.items()],
              {"TERN_DEVICE": device})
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
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 300], 2, [[40, 0]], 3, ["attn=recompute", "attn_chunk=64", "attn_grid=2"],
     dict(attn="recompute", attn_chunk=64)),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 1100], 1, [[100, 0]], 1, ["attn_grid=2"], {}),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 1100], 1, [[100, 0]], 1, ["attn_grid=0"], {}),
]
COMPILED_IDS = ["gpu", "gpu-rc", "cpu", "T300-rc-skip", "T1100-DH96", "T1100-DH96-rc-q4", "T300-rc-grid1",
                "T1100-grid1", "T1100-full-grid"]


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


# Grids sized to the windows (attn_grid=1, the default; docs/integer_hybrid.md "Local / global attention"), against
# the spec: the AR steps at T 256 (layer 0 a local head of 40 keys and a global one: a sized grid, the global head
# looping its tiles; layer 1 all global, a full grid) and block diffusion's at L 256 (bd3 windows of 512 rows, blocks
# of 16: every head's grid sized to the clean keys and the own block's), stored and recomputed, the doubled windows
# recomputed or stored; grids one tile wide (2) and full (0); with no window at all (every head global: runs/next6's
# layout) the same.
GRID_CFG = [70, 32, 2, 2, 6, 4, 2, 256]
LG = [[40, 0], [0, 0]]
GRIDS = [(LG, 1, "stored", "recompute"), (LG, 2, "stored", "stored"), (LG, 1, "recompute", "recompute"),
         (LG, 0, "recompute", "stored"), (None, 1, "stored", "recompute"), (None, 1, "recompute", "stored"),
         (None, 2, "recompute", "recompute")]
GRID_IDS = ["sized", "grid1-dstored", "sized-rc", "full-rc-dstored", "global", "global-rc-dstored", "global-grid1-rc"]


@needs_metal
@pytest.mark.parametrize("heads,grid,attn,dattn", GRIDS, ids=GRID_IDS)
def test_compiled_grids(tmp_path, exe, heads, grid, attn, dattn):
    """attn_grid= with and without windows, mixed=2, compiled on Metal: the spec's step lines and state arrays."""
    m = dict(mixed=2, dlen=256, dblock=16)
    if heads is None:
        d = make_dir(tmp_path / "m", cfg=GRID_CFG, batches=4, seed=36)
        win, extra = None, []
    else:
        d, win = windowed(tmp_path, GRID_CFG, heads, 2, seed=36, batches=4)
        extra = [f"window_heads={d / 'win.npy'}"]
    kw = dict(attn="recompute", attn_chunk=64) if attn == "recompute" else {}
    lines, state = mixed_reference(d, 4, 8, 2, m, window=win, **kw)
    out = run(cap(exe) + ["steps", str(d), "4", "8", "2", "0", str(IH.LR), f"attn_grid={grid}", f"dattn={dattn}"] +
              extra + [f"{k}={v}" for k, v in m.items()] + ([f"attn={attn}", "attn_chunk=64"] if kw else []),
              {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


# ---------------------------------------------------------------- the next phases' options together

# The next pretraining's options with windows: the two-level head, trit E, two-trit queries (qlevels=4), YaRN, block
# diffusion (mixed=2: the window on top of bd3's mask, the doubled windows recomputed or stored), per-layer lr
# (lr_layers), attn=recompute; T 96 with windows of 20 / 40 keys (the AR steps skip key slices below the windows).
NEXT = [72, 32, 2, 2, 6, 4, 2, 96, 127, 0, 32, 8]                 # V D NL H F KVQ B T CQ DI D0 NG: 8 groups of 9
NEXT_HEADS = [[20, 0], [40, 7]]


def next_reference(d, T, steps, total, warmup, win, attn="stored"):
    import test_hybrid_trit_e as TE
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    kw = dict(attn="recompute", attn_chunk=32) if attn == "recompute" else {}
    tr = IH.Trainer(cfg, par, seed=0, steps=total, warmup=warmup, groups=groups, mixed=2, dmode="bd3", dlen=T,
                    dblock=4, dbatch=cfg.N // (2 * T), qlevels=4, yarn=2 * T, yarn_t0=T, etrit=1, window=win,
                    lr_mult=IH.lr_mults(cfg, layers="1:0.5", E="0.5"), **TE.OPTS, **kw)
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


def next_opts(T, d, attn):
    from test_hybrid_trit_e import ARGS
    return (["mixed=2", f"dlen={T}", "dblock=4", "qlevels=4", "rope=yarn", f"yarn={2 * T}", f"yarn_base={T}",
             "lr_layers=1:0.5", "lr_E=0.5", f"window_heads={d / 'win.npy'}"] + ARGS
            + (["attn=recompute", "attn_chunk=32"] if attn == "recompute" else []))


def next_dir(tmp_path, cfg, seed):
    import test_head2_train as T2
    d = T2.make_dir(tmp_path / "m", cfg=cfg, seed=seed, masked=True)
    win = IH.window_layout(cfg[2], cfg[3], heads=NEXT_HEADS, sinks=1)
    np.save(d / "win.npy", win)
    return d, win


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_next_options(tmp_path, device):
    """The next phases' options with windows in the interpreter (tensor code; the kernels' simulation), T 32."""
    cfg = NEXT[:7] + [32] + NEXT[8:]
    d, win = next_dir(tmp_path, cfg, 9)
    lines, state = next_reference(d, 32, 2, 8, 2, win)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "8", "2", "0", str(IH.LR)]
              + next_opts(32, d, "stored"), {"TERN_DEVICE": device}, t=1800)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device,attn,dattn", [("cpu", "stored", "recompute"), ("gpu", "stored", "recompute"),
                                               ("gpu", "recompute", "recompute"), ("gpu", "recompute", "stored")])
def test_compiled_next_options(tmp_path, exe, device, attn, dattn):
    """The same compiled at T 96 (AR and diffusion steps), CPU and Metal, stored and recomputed attention, the doubled
    windows recomputed or in buffers sized for them; the windows matter (without them the integers differ)."""
    d, win = next_dir(tmp_path, NEXT, 10)
    lines, state = next_reference(d, 96, 4, 8, 2, win, attn)
    assert lines != next_reference(d, 96, 4, 8, 2, None, attn)[0]
    out = run(cap(exe) + ["steps", str(d), "4", "8", "2", "0", str(IH.LR)] + next_opts(96, d, attn)
              + [f"dattn={dattn}"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


# ---------------------------------------------------------------- grow carries the windows

def test_grow_keeps_windows(tmp_path):
    """grow on a run with window.npy: the grown model (more layers, new heads at a larger d_model) computes the
    source's logits with its windows (the spec's forward reads RUN/window.npy), the layout carried as documented
    (source layers theirs, new layers their source layer's or --new-window's, new heads the layer's largest)."""
    from grow import core as G
    import test_grow as TG
    src = TG.trained(tmp_path / "s", [70, 32, 2, 2, 6, 4, 2, 20], steps=2, seed=4)
    win = IH.window_layout(2, 2, heads=[[3, 0], [0, 0]], sinks=1)
    np.save(src.parent / "window.npy", win)
    tok = np.random.default_rng(6).integers(0, 70, (2, 20))
    ref = G.logits(src, tok)
    (src.parent / "window.npy").rename(src.parent / "w.npy")
    assert not np.array_equal(ref, G.logits(src, tok))           # (the windows matter)
    (src.parent / "w.npy").rename(src.parent / "window.npy")
    out = tmp_path / "g" / "step_00002"
    G.grow(str(src), str(out), plan="0,n,1,n0", dmodel=48)
    w2 = np.load(out.parent / "window.npy")
    assert w2.tolist() == [1, 3, 0, 3, 3, 0, 3, 0, 0, 0, 3, 0, 3]
    assert np.array_equal(G.logits(out, tok), ref)
    out2 = tmp_path / "g2" / "step_00002"
    G.grow(str(src), str(out2), layers=4, where="append", new_window="5")
    assert np.load(out2.parent / "window.npy").tolist() == [1, 3, 0, 0, 0, 5, 5, 5, 5]
    assert np.array_equal(G.logits(out2, tok), ref)
    cfg, par = HD.load_params(str(out2))
    dec = HD.Decoder(cfg, par, window=HD.window_of(str(out2)))
    assert np.array_equal(np.stack([dec.step([t])[0] for t in tok[0]]), ref[:20])


# ---------------------------------------------------------------- a run: train, resume, eval, decode

@needs_metal
def test_run_keeps_window_resume_eval_decode(tmp_path, exe):
    """train window=8 global=1 sinks=2 keeps window.npy; stopped and resumed (without the options: read back) it writes
    the same checkpoints as one not stopped; eval reproduces the logged val loss from window.npy (window=0 differs);
    the decoders (compiled, CPU and Metal; the chat's reference backend) read window.npy and equal the spec's decoder
    and its training forward; a fine-tune from= keeps it, window=0 drops it; window_heads= and local= layouts."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(36)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=256", f"data={data}", "tokens=640", "ckpt_every=4"]
    env = {"TERN_DEVICE": "gpu"}
    a, b = tmp_path / "a", tmp_path / "b"
    out = run(cap(exe) + ["train", str(a), "window=8", "global=1", "sinks=2"] + shape + common, env)
    assert "attention: 2 of 4 heads local (windows [8]), sinks 2" in out
    assert np.load(a / "window.npy").tolist() == [2, 8, 8, 0, 0]
    run(cap(exe) + ["train", str(b), "window=8", "global=1", "sinks=2", "stop=4"] + shape + common, env)
    out = run(cap(exe) + ["train", str(b)] + shape + common, env)
    assert "resumed" in out and "2 of 4 heads local" in out
    for f in sorted((a / "step_00010").iterdir()):
        assert f.read_bytes() == (b / "step_00010" / f.name).read_bytes(), f.name
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap(exe) + ["eval", str(a / "step_00010")] + common, env)
    assert float(out.split()[-1]) == float(val)
    out = run(cap(exe) + ["eval", str(a / "step_00010"), "window=0"] + common, env)
    assert float(out.split()[-1]) != float(val)
    # the spec's eval of the checkpoint with its windows
    ck = a / "step_00010"
    cfg, par = HD.load_params(str(ck))
    win = HD.window_of(str(ck))
    tr = IH.Trainer(cfg, par, window=win)
    tot, n = tr.evaluate(np.fromfile(data / "valid.bin", np.uint16).astype(np.int64), 256)
    assert abs(tot / 65536 / n - float(val)) < 1e-4
    # the decoders: window.npy read, == the spec's decoder and the training forward
    gen = tmp_path / "gen"
    build(GEN.read_text(), gen, GEN)
    toks = np.fromfile(data / "valid.bin", np.uint16)[:32].astype(np.int64)
    dec = HD.Decoder(cfg, par, tmax=32, window=win)
    want = np.stack([dec.step(np.array([t]))[0] for t in toks])
    c1 = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 32, cfg.CQ)
    assert np.array_equal(IH.Trainer(c1, par, window=win).forward(toks, toks)["logits"], want)
    for dev in ("gpu", "cpu"):
        pre = tmp_path / f"dec_{dev}"
        out = run(cap(gen) + [str(ck), "ids=" + ",".join(map(str, toks)), f"check={pre}"], {"TERN_DEVICE": dev})
        assert "(agree: true)" in out
        assert np.array_equal(np.load(f"{pre}_dec.npy"), want), dev
    from chat.engine import HybridRefBackend
    assert np.array_equal(HybridRefBackend(ck).window, win)
    # fine-tunes from the checkpoint: window.npy kept by default, dropped by window=0; other layouts
    ft = [f"from={ck}", "tokens=128", "ckpt_every=2", "eval_tokens=128", f"data={data}"]
    run(cap(exe) + ["train", str(tmp_path / "f1")] + ft, env)
    assert np.load(tmp_path / "f1" / "window.npy").tolist() == [2, 8, 8, 0, 0]
    run(cap(exe) + ["train", str(tmp_path / "f0"), "window=0"] + ft, env)
    assert not (tmp_path / "f0" / "window.npy").exists()
    run(cap(exe) + ["train", str(tmp_path / "f2"), "window=6", "local=0.1,1", "sinks=0"] + ft, env)
    assert np.load(tmp_path / "f2" / "window.npy").tolist() == [0, 0, 6, 6, 6]
    np.save(tmp_path / "wh.npy", np.array([5, 0, 0, 7], np.int64))
    run(cap(exe) + ["train", str(tmp_path / "f3"), f"window_heads={tmp_path / 'wh.npy'}"] + ft, env)
    assert np.load(tmp_path / "f3" / "window.npy").tolist() == [2, 5, 0, 0, 7]        # (the kept sinks)


@needs_metal
def test_crash_report_with_windows(tmp_path, exe):
    """The crash path with windows (tests/test_hybrid_int.py test_crash_report): a broken precondition in step 11 of a
    run with window=8 global=1 writes the report and the dump, window.npy untouched; eval of the dump reads the run's
    window.npy (window=0 differs); the resumed run (the layout read back) ends with a never-failed run's checkpoints."""
    from test_hybrid_int import crash_run
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(4)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "tokens=1280", "ckpt_every=8",
            "eval_tokens=128", f"data={data}", "window=8", "global=1"]
    env = {"TERN_DEVICE": "gpu"}
    cmd = cap(exe) + ["train"]
    b, rep = crash_run(tmp_path, cmd, opts, env, 11, 8)
    assert np.load(b / "window.npy").tolist() == [1, 8, 8, 0, 0]
    dump = b / "crash_00011"
    ev = run(cap(exe) + ["eval", str(dump), "eval_tokens=128", f"data={data}"], env)
    ev0 = run(cap(exe) + ["eval", str(dump), "eval_tokens=128", f"data={data}", "window=0"], env)
    assert float(ev.split()[-1]) != float(ev0.split()[-1])
    out = run(cmd + [str(b)] + opts, env)
    assert "resumed" in out and "at step 8" in out and "2 of 4 heads local" in out
    a = tmp_path / "a"
    run(cmd + [str(a)] + opts, env)
    for step in ("step_00016", "step_00020"):
        for f in sorted(p.name for p in (a / step).iterdir()):
            assert (a / step / f).read_bytes() == (b / step / f).read_bytes(), (step, f)


# ---------------------------------------------------------------- the decoders (compiled) on longer contexts

LONG = [(i * 37 + 11) % 70 for i in range(1100)]


def ckpt_with_window(tmp_path, heads, sinks, cfgv=(70, 32, 2, 2, 6, 4, 1, 16)):
    from test_hybrid_decode import make_ckpt
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ck = make_ckpt(run_dir, list(cfgv))
    win = IH.window_layout(cfgv[2], cfgv[3], heads=heads, sinks=sinks)
    np.save(run_dir / "window.npy", win)
    return ck, win


@pytest.fixture(scope="module")
def gen_exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(GEN.read_text(), p, GEN)
    return p


DEC = [("cpu", 300, []), ("gpu", 300, []), ("gpu", 300, ["split=4"]), ("gpu", 300, ["rows=33"]),
       ("gpu", 300, ["qlevels=4"]), ("gpu", 1100, ["tmax=1100"]), ("gpu", 1100, ["tmax=1100", "rows=33"])]


@needs_metal
@pytest.mark.parametrize("dev,n,extra", DEC, ids=["cpu", "mv", "split", "gpu-step", "q4-pf", "past1024", "past1024-r33"])
def test_decoder_matches_reference(tmp_path, gen_exe, dev, n, extra):
    """The compiled decoder with windows of 40 / 70 / 33 keys and 3 sinks (one head global) == the reference decoder
    step by step: the CPU's tensor code, dn_attn, attn_split (chunks below the window add 0), the GPU step's dec_attn,
    quantized queries (the pf_* kernels every step), past 1024 positions."""
    ck, win = ckpt_with_window(tmp_path, [[40, 0], [70, 33]], 3)
    toks = LONG[:n]
    ql = int(([e.split("=")[1] for e in extra if e.startswith("qlevels=")] or ["0"])[0])
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=max(n, 16), window=win, qlevels=ql)
    want = np.stack([dec.step([t])[0] for t in toks])
    pre = tmp_path / "dec"
    run(cap(gen_exe) + [str(ck), "ids=" + ",".join(map(str, toks)), f"check={pre}", f"tmax={max(n, 16)}"] + extra,
        {"TERN_DEVICE": dev})
    assert np.array_equal(np.load(f"{pre}_dec.npy"), want)


PREFILL = [["prefill=128"], ["prefill=128", "attn=recompute"], ["prefill=128", "attn=stored"],
           ["prefill=128", "attn=stored", "qk=mma"], ["prefill=128", "attn=stored", "qk=alu"], ["prefill=64", "rows=3"]]


@needs_metal
@pytest.mark.parametrize("extra", PREFILL, ids=["fast", "rc", "stored", "mma", "alu", "rows3"])
def test_prefill_matches_reference(tmp_path, gen_exe, extra):
    """The batched prefill (pf_* kernels: recomputed or stored scores, the matrix-unit and ALU score kernels; tiles
    below the windows skipped) with windows: the last position's logits == the reference decoder's."""
    ck, win = ckpt_with_window(tmp_path, [[40, 0], [70, 33]], 3)
    toks = LONG[:300]
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=300, window=win)
    for t in toks:
        want = dec.step([t])
    pre = tmp_path / "dump"
    run(cap(gen_exe) + [str(ck), "ids=" + ",".join(map(str, toks)), f"dump={pre}", "tmax=300"] + extra,
        {"TERN_DEVICE": "gpu"})
    got = np.load(f"{pre}_last.npy")
    for r in range(len(got)):
        assert np.array_equal(got[r], want[0]), r


@needs_metal
@pytest.mark.parametrize("extra", [["prefill=128"], ["prefill=256", "rows=3"], ["fast_mb=1"],
                                   ["prefill=128", "attn=recompute"]], ids=["c128", "c256-rows3", "c8-g1", "rc"])
def test_fast_prefill_windows(tmp_path, gen_exe, extra):
    """attn=fast past several key chunks (1100 positions) with windows of 40 / 70 / 33 keys and 3 sinks: the local
    heads' virtual chunks (the sinks' chunk, then their windows'), the global head's every chunk, one head per pass
    (fast_mb=1); the last position's logits == the reference decoder's (and attn=recompute's)."""
    ck, win = ckpt_with_window(tmp_path, [[40, 0], [70, 33]], 3)
    toks = LONG
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=1100, window=win)
    for t in toks:
        want = dec.step([t])
    pre = tmp_path / "dump"
    run(cap(gen_exe) + [str(ck), "ids=" + ",".join(map(str, toks)), f"dump={pre}", "tmax=1100"] + extra,
        {"TERN_DEVICE": "gpu"})
    got = np.load(f"{pre}_last.npy")
    for r in range(len(got)):
        assert np.array_equal(got[r], want[0]), r


@needs_metal
@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_diffusion_decoder_with_windows(tmp_path, gen_exe, dev):
    """Block diffusion (diffusion=1: blocks bidirectional over the cache, |p - j| < W within the block too) with
    windows: the compiled sampler's tokens == the reference generate_diffusion's."""
    ck, win = ckpt_with_window(tmp_path, [[5, 0], [3, 9]], 1, cfgv=(70, 32, 2, 2, 6, 4, 1, 64))
    prompt = LONG[:13]
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=64, window=win)
    want, _ = HD.generate_diffusion(dec, [prompt], 20, 8, 4, 0, 0, 1, stop=())
    dec0 = HD.Decoder(cfg, par, tmax=64)
    assert want != HD.generate_diffusion(dec0, [prompt], 20, 8, 4, 0, 0, 1, stop=())[0]
    out = run(cap(gen_exe) + [str(ck), "ids=" + ",".join(map(str, prompt)), "n=20", "diffusion=1", "dblock=8", "dsteps=4",
                              "temp=0", "out=ids", "stop=-1", "tmax=64"], {"TERN_DEVICE": dev})
    rows = [ln for ln in out.splitlines() if ln.startswith("[")]
    assert [[int(x) for x in ln.split("] ", 1)[1].split(",") if x] for ln in rows] == want
