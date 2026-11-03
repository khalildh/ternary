"""Two of Liquid AI's LFM3 architecture changes in the integer hybrid, both off by default (docs/integer_hybrid.md
"Positions on the global heads", "Per-head output gate"; docs/next_pretraining.md "LFM3's per-head gate and global-head
positions"):

- rope_glob=full|partial|none (+ rope_glob_theta=): the global heads' (window 0) RoPE tables, partial = the highest
  frequency half of the pairs rotated (base theta), the rest the identity; none = no rotation (NoPE). The spec, the
  tern trainer (CPU tensor code, the kernels' simulation) and the decoders (spec, tern CPU, kernels) bit for bit; a
  local head's numbers unchanged;
- gate=1: a per-head sigmoid output gate O_h <- rshr(O_h m_h, 15), m = 2 sigma(z) (Q15), z = lin(h, L.g); zero gates
  are the ungated model bit for bit; trained, the spec == the tern trainer; the gate's backward against a float64
  finite difference.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import intref_rope as RI

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_int_train.tern"
GEN = ROOT / "examples" / "hybrid_int_gen.tern"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid_decode import make_ckpt  # noqa: E402
from test_hybrid_int import make_dir, check_state, lines_of  # noqa: E402

TOKS = [(i * 37 + 11) % 70 for i in range(24)]
WIN = IH.window_layout(2, 2, heads=[[0, 4], [0, 0]], sinks=1)     # layer 0: one global, one local head; layer 1 global
RG = {"partial": IH.rope_glob_of("partial", 1000000), "none": IH.rope_glob_of("none"),
      "full6": IH.rope_glob_of("full", 1000000)}


def run(cmd, env=None, t=1800):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def interp(*args):
    return [sys.executable, "-m", "tern", *map(str, args)]


@pytest.fixture(scope="module")
def ck(tmp_path_factory):
    """A small random checkpoint (KVQ 4) with a local head in layer 0 (window.npy in its run)."""
    run_dir = tmp_path_factory.mktemp("lfm3")
    d = make_ckpt(run_dir, [70, 32, 2, 2, 6, 4, 1, 16])
    np.save(run_dir / "window.npy", WIN)
    return d


# ---------------------------------------------------------------- A: the tables

def test_tables():
    """partial: the first hd / 2 pairs follow the full progression with base theta (the full table's columns), the rest
    cos 16384, sin 0; none: the identity everywhere (YaRN too); the default base keeps today's constant."""
    DH, T = 16, 40
    full = RI.rope_tables(T, DH, base=1000000)[0]
    part = IH.glob_tables(T, DH, 0, 0, 1, RG["partial"])
    assert np.array_equal(part[0], part[1])
    assert np.array_equal(part[0][:, :4], full[:, :4])
    assert (part[0][:, 4:, 0] == 16384).all() and (part[0][:, 4:, 1] == 0).all()
    assert not np.array_equal(full, RI.rope_tables(T, DH)[0])
    none = IH.glob_tables(T, DH, 16, 64, 1, RG["none"])
    assert (none[0][..., 0] == 16384).all() and (none[0][..., 1] == 0).all() and np.array_equal(none[0], none[1])
    assert IH.glob_tables(T, DH, 0, 0, 1, IH.ROPE_GLOB_DEFAULT) is None
    # full at theta 10^6 with YaRN keeps q's temperature; ln of 10^6 from ln_int
    tk, tq = IH.glob_tables(T, DH, 16, 64, 1, RG["full6"])
    assert not np.array_equal(tk, tq)
    assert abs(RI.ln_base(1000000) / 2.0 ** 60 - np.log(1e6)) < 1e-15
    assert RI.ln_base(10000) == RI.LN10000


@pytest.mark.parametrize("mode", ["partial", "none", "full6"])
def test_spec_forward_and_decoder(ck, mode):
    """rope_glob changes the global heads only: the local head's q / k (layer 0, head 1) are today's; the decoder
    (step by step and the batched prefill) == the training forward."""
    cfg, par = HD.load_params(str(ck))
    rg = RG[mode]
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(TOKS), cfg.CQ)
    tok = np.array(TOKS)
    f0 = IH.Trainer(c, par, window=WIN).forward(tok, tok)
    f1 = IH.Trainer(c, par, window=WIN, rope_glob=rg).forward(tok, tok)
    DH = cfg.DH
    for key in ("q", "k"):
        a, b = f0["layers"][0][key], f1["layers"][0][key]
        assert np.array_equal(a[:, DH:], b[:, DH:])             # the local head
        assert not np.array_equal(a[:, :DH], b[:, :DH])         # the global one
    assert not np.array_equal(f0["logits"], f1["logits"])
    want = HD.train_logits(cfg, par, TOKS, window=WIN, rope_glob=rg)
    assert np.array_equal(want, f1["logits"])
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, rope_glob=rg)
    assert np.array_equal(np.stack([dec.step([t])[0] for t in TOKS]), want)
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, rope_glob=rg)
    assert np.array_equal(dec.prefill(np.array(TOKS)[:, None], chunk=7)[0], want[-1])


def test_spec_none_is_position_free():
    """rope_glob=none without windows: no head rotates, so q and k are the projections' (quantized) values."""
    rng = np.random.default_rng(0)
    cfg = IH.Cfg(70, 32, 1, 2, 6, 4, 1, 12)
    x = rng.integers(-(1 << 19), 1 << 19, (12, 32))
    tr = IH.Trainer(cfg, IH.from_float(cfg, rng.normal(0, 0.1, 70 * 32 + 32 * 2 + 3 * 32 * 32 + 32 * 32 + 12 * 32
                                                          + 36 * 32 + 32).astype(np.float32)), rope_glob=RG["none"])
    assert np.array_equal(IH.rope(x, cfg, tr.ltab(0)), x)
    assert np.array_equal(IH.rope_bwd(x, cfg, tr.ltab(0)), x)


# ---------------------------------------------------------------- A: the tern trainer against the spec

def spec_steps(d, steps, total=10, warmup=2, **kw):
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


def tern_steps(d, steps, device, extra, total=10, warmup=2):
    out = run(interp(PROG, "steps", d, steps, total, warmup, 0, IH.LR, *extra), {"TERN_DEVICE": device})
    return lines_of(out)


# (device, cfg, windows (None: every head global), tern options, spec options)
RG_TRAIN = [
    ("cpu", [70, 32, 2, 2, 6, 4, 2, 20], [[0, 4], [0, 0]], ["rope_glob=partial", "rope_glob_theta=1000000"],
     dict(rope_glob=RG["partial"])),
    ("cpu", [70, 32, 1, 2, 6, 1, 2, 20], None, ["rope_glob=none", "qlevels=4"], dict(rope_glob=RG["none"], qlevels=4)),
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 20], [[0, 4], [0, 0]], ["rope_glob=partial", "rope_glob_theta=1000000"],
     dict(rope_glob=RG["partial"])),
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 32], [[0, 5]], ["rope_glob=none", "rope=yarn", "yarn=64", "yarn_base=16"],
     dict(rope_glob=RG["none"], yarn=64, yarn_t0=16)),
    ("gpu", [70, 32, 1, 2, 6, 4, 1, 32], [[7, 0]], ["rope_glob=full", "rope_glob_theta=1000000", "rope=yarn",
                                                     "yarn=64", "yarn_base=16"],
     dict(rope_glob=RG["full6"], yarn=64, yarn_t0=16)),
]


@pytest.mark.parametrize("device,cfg,heads,extra,kw", RG_TRAIN,
                         ids=["cpu-partial", "cpu-none-q4", "sim-partial", "sim-none-yarn", "sim-full6-yarn"])
def test_rope_glob_trainer(tmp_path, device, cfg, heads, extra, kw):
    """rope_glob= in the tensor code and in the kernels' simulation: 2 steps, the step lines and every state array equal
    the spec's (which differ from the run without it)."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=2, seed=41)
    if heads is not None:
        win = IH.window_layout(cfg[2], cfg[3], heads=heads, sinks=1)
        np.save(d / "win.npy", win)
        extra = extra + [f"window_heads={d / 'win.npy'}"]
        kw = dict(kw, window=win)
    lines, state = spec_steps(d, 2, **kw)
    assert lines != spec_steps(d, 2, **{k: v for k, v in kw.items() if k != "rope_glob"})[0]
    assert tern_steps(d, 2, device, extra) == lines
    check_state(state, d / "tern")


# ---------------------------------------------------------------- A: the tern decoders against the spec

@pytest.fixture(scope="module", params=["partial", "none"])
def rgck(request, tmp_path_factory):
    """ck's model with rope_glob.npy (partial at 10^6, or none) and YaRN 64 over 16 (rope.npy) in its run."""
    run_dir = tmp_path_factory.mktemp("rg")
    d = make_ckpt(run_dir, [70, 32, 2, 2, 6, 4, 1, 16])
    np.save(run_dir / "window.npy", WIN)
    m, th = RG[request.param]
    np.save(run_dir / "rope_glob.npy", np.array([m, th], np.int64))
    np.save(run_dir / "rope.npy", np.array([16, 64], np.int64))
    return d


@pytest.mark.parametrize("dev,extra", [("cpu", []), ("gpu", []), ("gpu", ["split=4"]), ("gpu", ["rows=33"])],
                         ids=["cpu", "dn_attn", "attn_split", "dec_attn"])
def test_rope_glob_tern_decoder(rgck, tmp_path, dev, extra):
    """The tern decoder reads the run's rope_glob.npy: its steps (CPU; the matrix-vector step's dn_attn, attn_split,
    the GPU step's rope_tern + dec_attn) == the spec decoder's == the training forward (check=)."""
    toks = TOKS[:12]
    cfg, par = HD.load_params(str(rgck))
    assert cfg.rope_glob != IH.ROPE_GLOB_DEFAULT
    want = np.stack([d.step([t])[0] for d in [HD.Decoder(cfg, par, tmax=32, window=WIN)] for t in toks])
    assert not np.array_equal(want, np.stack([d.step([t])[0] for d in [HD.Decoder(
        cfg, par, tmax=32, window=WIN, rope_glob=IH.ROPE_GLOB_DEFAULT)] for t in toks]))
    pre = tmp_path / "c"
    out = run(interp(GEN, rgck, "ids=" + ",".join(map(str, toks)), f"check={pre}", "tmax=32", *extra),
              {"TERN_DEVICE": dev})
    assert "(agree: true)" in out, out
    got = np.load(f"{pre}_dec.npy")
    assert np.array_equal(got, want)


@pytest.mark.parametrize("extra", [["attn=stored"], ["attn=recompute"], ["qlevels=4"]], ids=["pf_pv", "pf_rcv", "ql4"])
def test_rope_glob_gpu_prefill(rgck, tmp_path, extra):
    """The batched prefill's pf_rope reads the global heads' rows: the last position's logits are the spec's."""
    cfg, par = HD.load_params(str(rgck))
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, qlevels=4 if "qlevels=4" in extra else 0)
    want = dec.prefill(np.array(TOKS[:20])[:, None], chunk=8)
    pre = tmp_path / "d"
    run(interp(GEN, rgck, "ids=" + ",".join(map(str, TOKS[:20])), f"dump={pre}", "tmax=32", "prefill=8", *extra),
        {"TERN_DEVICE": "gpu"})
    assert np.array_equal(np.load(f"{pre}_last.npy"), want)


# ---------------------------------------------------------------- B: the gate in the spec

def test_gate_mul():
    """m = 2 sigma(z) Q15: m(0) = 2^15 exactly, monotone, 0..2^16, within 4 units (6e-5) of the real sigmoid."""
    z = np.concatenate([np.arange(-(1 << 21), 1 << 21, 977), [0, 1, -1, IH.Z_MAX, -IH.Z_MAX]])
    m = IH.gate_mul(z)
    assert IH.gate_mul(np.array([0]))[0] == 1 << 15
    o = np.argsort(z, kind="stable")
    assert (np.diff(m[o]) >= 0).all() and m.min() >= 0 and m.max() <= 1 << 16
    real = 2.0 ** 16 / (1.0 + np.exp(-z / 2.0 ** 16))
    assert np.abs(m - real).max() <= 4           # (iexp: ~5e-5 relative)
    assert IH.gate_mul(np.array([IH.Z_MAX]))[0] == 1 << 16 and IH.gate_mul(np.array([-IH.Z_MAX]))[0] == 0


def test_gate_bwd_finite_difference():
    """gate_bwd's dz and dO against the float64 derivative of the real-valued gate f = sum dO' O 2 sigma(z): dz within
    the int path's rounding (relative 1e-3 of its scale), dO = dO' m exactly up to the rshr."""
    rng = np.random.default_rng(5)
    N, H, DH = 6, 3, 8
    O = rng.integers(-(1 << 18), 1 << 18, (N, H * DH))
    dOg = rng.integers(-(1 << 22), 1 << 22, (N, H * DH))
    z = rng.integers(-(3 << 16), 3 << 16, (N, H))
    m = IH.gate_mul(z)
    dO, dz = IH.gate_bwd(dOg, O, m, H)

    def f(zr):                       # the real gate's loss-proxy: sum dO' (Q24) O (Q16) 2 sigma(z)
        s = 2.0 / (1.0 + np.exp(-zr))
        return (dOg.reshape(N, H, DH) / 2.0 ** 24 * O.reshape(N, H, DH) / 2.0 ** 16 * s[:, :, None]).sum(-1)

    zr = z / 2.0 ** 16
    h = 1e-6
    fd = (f(zr + h) - f(zr - h)) / (2 * h)                      # d f / d z (real), per row and head
    got = dz / 2.0 ** 24
    assert np.allclose(got, fd, rtol=2e-3, atol=2e-3 * np.abs(fd).max()), (got, fd)
    assert np.sign(got[np.abs(fd) > 1e-3 * np.abs(fd).max()]).tolist() == \
        np.sign(fd[np.abs(fd) > 1e-3 * np.abs(fd).max()]).tolist()
    want = np.round(dOg.reshape(N, H, DH) * (m / 2.0 ** 15)[:, :, None]).reshape(N, -1)
    assert np.abs(dO - want).max() <= 1


def gated_par(cfg, par):
    return dict(par, **IH.init_gates(cfg))


def test_zero_gates_are_ungated(tmp_path):
    """gate=1 with zero gate matrices == the ungated model bit for bit: the forward (logits, loss) and, where the
    global clip does not bind, a training step's updates of every other tensor; the gates then get a gradient."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 20], batches=2, seed=43)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tok, tgt = np.load(d / "tok.npy")[0], np.load(d / "tgt.npy")[0]
    win = IH.window_layout(2, 2, heads=[[0, 4], [0, 0]], sinks=1)
    for kw in (dict(), dict(window=win, qlevels=4, attn="recompute", attn_chunk=8)):
        a = IH.Trainer(cfg, par, steps=10, warmup=2, clip=0, **kw)
        b = IH.Trainer(cfg, gated_par(cfg, par), steps=10, warmup=2, clip=0, **kw)
        assert b.gate and not a.gate
        fa, fb = a.forward(tok, tgt), b.forward(tok, tgt)
        assert np.array_equal(fa["logits"], fb["logits"]) and np.array_equal(fa["loss"], fb["loss"])
        ia, ib = a.step(tok, tgt), b.step(tok, tgt)
        assert ia["loss"] == ib["loss"]
        sa, sb = a.state(), b.state()
        for k in sa:
            assert np.array_equal(sa[k], sb[k]), k
        assert np.abs(b.last["G"]["0.g"]).max() > 0 and np.abs(b.params()["0.g"]).max() > 0
    # gated Cfg: from_float makes the zero gates, cfg.npy records them
    c2 = IH.Cfg(70, 32, 2, 2, 6, 4, 2, 20, GATE=1)
    assert c2.vec().tolist()[-1] == 1 and IH.Cfg(*c2.vec().tolist()).GATE == 1
    p2 = IH.from_float(c2, np.load(d / "params.npy"))
    assert (p2["1.g"] == 0).all() and p2["1.g"].shape == (2, 32)


def gated_dir(tmp_path, cfg, seed):
    """make_dir's model with GATE in cfg.npy (zero gates from from_float)."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=3, seed=seed)
    return d


def gated_spec(d, steps, **kw):
    cfg = IH.Cfg.load(d)
    cfg.GATE = 1
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=10, warmup=2, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


# (device, cfg, windows, tern options, spec options)
GATE_TRAIN = [
    ("cpu", [70, 32, 2, 2, 6, 4, 2, 20], None, [], {}),
    ("cpu", [70, 32, 2, 2, 6, 1, 2, 20], [[0, 4], [0, 0]], ["rope_glob=partial", "rope_glob_theta=1000000", "qlevels=4"],
     dict(rope_glob=RG["partial"], qlevels=4)),
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 20], None, [], {}),
    ("gpu", [70, 32, 2, 2, 6, 4, 1, 40], [[0, 9], [0, 0]], ["rope_glob=none", "attn=recompute", "attn_chunk=32"],
     dict(rope_glob=RG["none"], attn="recompute", attn_chunk=32)),
]


@pytest.mark.parametrize("device,cfg,heads,extra,kw", GATE_TRAIN,
                         ids=["cpu", "cpu-win-partial-q4", "sim", "sim-win-none-rc"])
def test_gate_trainer(tmp_path, device, cfg, heads, extra, kw):
    """gate=1 trained 3 steps (the gates move off zero after the first): the tern trainer's step lines and every state
    array (the gates' too) equal the spec's."""
    d = gated_dir(tmp_path, cfg, 44)
    if heads is not None:
        win = IH.window_layout(cfg[2], cfg[3], heads=heads, sinks=1)
        np.save(d / "win.npy", win)
        extra = extra + [f"window_heads={d / 'win.npy'}"]
        kw = dict(kw, window=win)
    lines, state = gated_spec(d, 3, **kw)
    assert np.abs(state["0.g"]).max() > 0
    assert tern_steps(d, 3, device, extra + ["gate=1"]) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def gck(tmp_path_factory):
    """A gated checkpoint (cfg.npy's GATE = 1, random gates), windows and rope_glob=partial in its run."""
    run_dir = tmp_path_factory.mktemp("gate")
    d = make_ckpt(run_dir, [70, 32, 2, 2, 6, 4, 1, 16])
    np.save(run_dir / "cfg.npy", np.array([70, 32, 2, 2, 6, 4, 1, 16, 127, 0, 32, 0, 0, 1], np.int64))
    rng = np.random.default_rng(9)
    for l in range(2):
        np.save(d / f"{l}.g.npy", rng.integers(-32512, 32513, (2, 32)).astype(np.int16))
        np.save(d / f"{l}.g.e.npy", np.full(2, 3 * IH.gate_e(32), np.int64))
    np.save(run_dir / "window.npy", WIN)
    np.save(run_dir / "rope_glob.npy", np.array(RG["partial"], np.int64))
    return d


@pytest.mark.parametrize("dev,extra", [("cpu", []), ("gpu", []), ("gpu", ["split=4"]), ("gpu", ["rows=33"])],
                         ids=["cpu", "mv", "attn_split", "gpu_step"])
def test_gate_tern_decoder(gck, tmp_path, dev, extra):
    """The tern decoder of a gated model (CPU; the matrix-vector step: dn_lin's z, gate_fwd; the GPU step: the gate's
    GEMM) == the spec decoder == the training forward (check=)."""
    toks = TOKS[:12]
    cfg, par = HD.load_params(str(gck))
    assert cfg.GATE == 1 and "1.g" in par
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN)
    want = np.stack([dec.step([t])[0] for t in toks])
    pre = tmp_path / "c"
    out = run(interp(GEN, gck, "ids=" + ",".join(map(str, toks)), f"check={pre}", "tmax=32", *extra),
              {"TERN_DEVICE": dev})
    assert "(agree: true)" in out, out
    assert np.array_equal(np.load(f"{pre}_dec.npy"), want)


def test_gate_gpu_prefill(gck, tmp_path):
    """The batched prefill (pf_rows: the gate's GEMM and gate_fwd on the chunk's rows) of a gated model."""
    cfg, par = HD.load_params(str(gck))
    want = HD.Decoder(cfg, par, tmax=32, window=WIN).prefill(np.array(TOKS[:20])[:, None], chunk=8)
    pre = tmp_path / "d"
    run(interp(GEN, gck, "ids=" + ",".join(map(str, TOKS[:20])), f"dump={pre}", "tmax=32", "prefill=8"),
        {"TERN_DEVICE": "gpu"})
    assert np.array_equal(np.load(f"{pre}_last.npy"), want)


def test_gate_decoder_is_the_forward(ck):
    """A gated model (random gates) and rope_glob: the spec decoder (steps, prefill) == the training forward."""
    cfg, par = HD.load_params(str(ck))
    rng = np.random.default_rng(8)
    par = gated_par(cfg, par)
    for l in range(cfg.NL):
        par[f"{l}.g"] = rng.integers(-32512, 32513, (cfg.H, cfg.D))
    want = HD.train_logits(cfg, par, TOKS, window=WIN, rope_glob=RG["partial"])
    ungated = {k: v for k, v in par.items() if not (k.endswith(".g") or k.endswith(".g.e"))}
    assert not np.array_equal(want, HD.train_logits(cfg, ungated, TOKS, window=WIN, rope_glob=RG["partial"]))
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, rope_glob=RG["partial"])
    assert np.array_equal(np.stack([dec.step([t])[0] for t in TOKS]), want)
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, rope_glob=RG["partial"])
    assert np.array_equal(dec.prefill(np.array(TOKS)[:, None], chunk=7)[0], want[-1])


# ---------------------------------------------------------------- both: mixed=, runs, files

@pytest.mark.parametrize("device,lrec", [("cpu", []), ("gpu", []), ("gpu", ["layer_recompute=1"])],
                         ids=["cpu", "gpu", "gpu-layer-recompute"])
def test_mixed_gate_rope_glob(tmp_path, device, lrec):
    """mixed=2 (block diffusion's bd3 steps, RoPE at t mod L) with gate=1 and rope_glob=partial and windows: the tensor
    code and the kernels' simulation == the spec, 4 steps; and with the layers' activations recomputed in the backward
    (layer_recompute=1: the same integers, the saturation counts included)."""
    import test_hybrid_mixed as TM
    m = dict(mixed=2, dlen=8, dblock=4)
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 16], batches=3, seed=45)
    win = IH.window_layout(2, 2, heads=[[0, 5], [0, 0]], sinks=1)
    np.save(d / "win.npy", win)
    cfg = IH.Cfg.load(d)
    cfg.GATE = 1
    np.save(d / "cfg.npy", cfg.vec())
    lines, state = TM.reference(d, 4, 8, 2, m=m, window=win, rope_glob=RG["partial"])
    assert np.abs(state["1.g"]).max() > 0
    out = run(interp(PROG, "steps", d, 4, 8, 2, 0, IH.LR, f"window_heads={d / 'win.npy'}", "rope_glob=partial",
                     "rope_glob_theta=1000000", *[f"{k}={v}" for k, v in m.items()], *lrec), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def train_data(tmp_path, n=6000):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(4)
    rng.integers(0, 70, n).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 1000).astype(np.uint16).tofile(data / "valid.bin")
    return data


TRAIN_OPTS = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=16", "tokens=384",
              "ckpt_every=4", "eval_tokens=64"]


def test_resume_and_files(tmp_path):
    """train with gate=1 rope_glob=partial (and windows): RUN/cfg.npy's GATE, RUN/rope_glob.npy, the gate matrices in
    the checkpoints; a run stopped and resumed writes the same checkpoints byte for byte; the spec decoder reads the
    checkpoint (its gates, its rope_glob) and agrees with the spec's training forward."""
    data = train_data(tmp_path)
    opts = TRAIN_OPTS + [f"data={data}", "gate=1", "rope_glob=partial", "rope_glob_theta=1000000", "window=5",
                         "global=1"]
    a, b = tmp_path / "a", tmp_path / "b"
    env = {"TERN_DEVICE": "cpu"}
    cmd = interp(PROG, "train")
    run(cmd + [a] + opts, env)
    assert np.load(a / "cfg.npy").tolist()[12:] == [0, 1]
    assert np.load(a / "rope_glob.npy").tolist() == [1, 1000000]
    run(cmd + [b] + opts + ["stop=4"], env)
    out = run(cmd + [b] + [o for o in opts if not o.startswith(("gate=", "rope_glob"))], env)
    assert "resumed" in out
    last = sorted(p.name for p in a.glob("step_*"))[-1]
    fa = sorted(p.name for p in (a / last).iterdir())
    assert "0.g.npy" in fa and "1.g.e.npy" in fa
    assert fa == sorted(p.name for p in (b / last).iterdir())
    for f in fa:
        assert (a / last / f).read_bytes() == (b / last / f).read_bytes(), f
    cfg, par = HD.load_params(str(a / last))
    assert cfg.GATE == 1 and cfg.rope_glob == RG["partial"] and cfg.window is not None
    assert np.abs(par["0.g"]).max() > 0
    want = HD.train_logits(cfg, par, TOKS[:10], window=cfg.window)
    dec = HD.Decoder(cfg, par, tmax=16, window=cfg.window)
    assert np.array_equal(np.stack([dec.step([t])[0] for t in TOKS[:10]]), want)


def test_retrofit_from(tmp_path):
    """from=CKPT gate=1 on an ungated checkpoint: zero gates, so the first step's loss is the plain from= run's (the
    same forward); its validation after the step differs (the gates train)."""
    data = train_data(tmp_path)
    src = tmp_path / "src"
    env = {"TERN_DEVICE": "cpu"}
    run(interp(PROG, "train", src, *TRAIN_OPTS, f"data={data}"), env)
    ck = sorted(src.glob("step_*"))[-1]
    common = [f"data={data}", f"from={ck}", "tokens=32", "ckpt_every=1", "eval_tokens=64"]   # (one step)
    run(interp(PROG, "train", tmp_path / "plain", *common), env)
    out = run(interp(PROG, "train", tmp_path / "gated", *common, "gate=1"), env)
    assert "no output gates, zero gates" in out
    la = (tmp_path / "plain" / "log.txt").read_text().splitlines()
    lb = (tmp_path / "gated" / "log.txt").read_text().splitlines()
    first = lambda ls: [ln.split()[:4] for ln in ls if ln.startswith("train 1 ")]  # noqa: E731
    assert first(la) and first(la) == first(lb), (la[:4], lb[:4])          # (step 1's loss: the forward's)
    assert la != lb                                                          # (then the gates have moved)
    assert np.load(tmp_path / "gated" / "cfg.npy").tolist()[12:] == [0, 1]


def test_grow_gated(tmp_path):
    """grow on a gated model (trained 3 spec steps: nonzero gates) with rope_glob and windows: more layers (zero gates),
    a wider d_model (new heads' gate rows zero, the old rows' new columns sampled): the source's logits bit for bit;
    rope_glob.npy and cfg's GATE carried."""
    sys.path.insert(0, str(ROOT))
    from grow import core as G
    import test_grow as TG
    rng = np.random.default_rng(12)
    cfgv = [70, 32, 2, 2, 6, 4, 2, 20]
    c = IH.Cfg(*cfgv, GATE=1)
    win = IH.window_layout(2, 2, heads=[[0, 3], [0, 0]], sinks=1)
    tr = IH.Trainer(c, IH.from_float(c, TG.float_params(cfgv, rng)), seed=1, steps=20, warmup=2,
                    rope_glob=RG["partial"], window=win)
    for _ in range(3):
        w = rng.integers(0, c.V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    src = tmp_path / "run" / "step_00003"
    G.save_trainer(tr, src)
    np.save(src.parent / "window.npy", win)
    assert np.load(src.parent / "rope_glob.npy").tolist() == list(RG["partial"])
    assert np.abs(np.load(src / "0.g.npy")).max() > 0
    tok = np.random.default_rng(6).integers(0, 70, (2, 20))
    ref = G.logits(src, tok)
    np.save(src.parent / "rope_glob.npy", np.array([0, 10000], np.int64))     # (rope_glob matters)
    assert not np.array_equal(ref, G.logits(src, tok))
    np.save(src.parent / "rope_glob.npy", np.array(RG["partial"], np.int64))
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), plan="0,n,1,n0", dmodel=48)
    assert np.load(out.parent / "cfg.npy").tolist()[12:] == [0, 1] and (out.parent / "rope_glob.npy").exists()
    assert np.load(out / "1.g.npy").shape == (3, 48) and not np.load(out / "1.g.npy")[2].any()
    assert np.array_equal(G.logits(out, tok), ref)
    cfg2, par2 = HD.load_params(str(out))
    dec = HD.Decoder(cfg2, par2, window=cfg2.window)
    assert np.array_equal(np.stack([dec.step([t])[0] for t in tok[0]]), ref[:20])


def test_lens_forwards(gck):
    """lens/'s rebuilt forward (patching's HybridRef; head_survey, dla, weak, dictionaries, bilinear the same way) on a gated rope_glob model: the
    training forward's logits (its windows, rope_glob, gates)."""
    from lens import patching as LP
    cfg, par = HD.load_params(str(gck))
    want = HD.train_logits(cfg, par, TOKS[:16], window=cfg.window)
    lg, _ = LP.HybridRef(cfg, par).forward(np.array([TOKS[:16]]))
    assert np.array_equal(lg.reshape(16, -1), want)


def test_long_context_forwards(tmp_path):
    """scripts/research/localwindow.py's lean forward and ctx256k.py's (the long-context eval of the A/B) on a gated
    two-level model with rope_glob=partial and windows: the training forward's residual stream."""
    sys.path.insert(0, str(ROOT / "scripts" / "research"))
    import localwindow as LW
    import ctx256k as CK
    from tern import intref_head2 as H2
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfgv = [72, 32, 2, 2, 6, 4, 1, 16, 127, 0, 32, 8, 0, 1]
    c = IH.Cfg(*cfgv)
    rng = np.random.default_rng(13)
    import test_grow as TG
    groups = H2.balanced_groups(72, 8, rng.permutation(72))
    par = IH.from_float(c, TG.float_params(cfgv, rng), groups=groups)
    for l in range(2):
        par[f"{l}.g"] = rng.integers(-32512, 32513, (2, 32))
    d = run_dir / "step_00001"
    d.mkdir()
    np.save(run_dir / "cfg.npy", np.array(cfgv, np.int64))
    np.save(run_dir / "groups.npy", groups)
    np.save(run_dir / "window.npy", WIN)
    np.save(run_dir / "rope_glob.npy", np.array(RG["partial"], np.int64))
    for n, _, _ in IH.mat_names(c):
        np.save(d / f"{n}.npy", np.asarray(par[n], np.int16))
        np.save(d / f"{n}.e.npy", np.asarray(par[n + ".e"], np.int64))
    for n in IH.gain_names(c):
        np.save(d / f"{n}.npy", np.asarray(par[n], np.int64))
    tok = np.array(TOKS[:16]) % 72
    cfg, par = HD.load_params(str(d))
    want = IH.Trainer(IH.Cfg(*cfgv[:6], 1, 16, *cfgv[8:]), par, window=WIN, rope_glob=RG["partial"],
                      groups=groups).forward(tok, tok)["x"]
    m = LW.Model(str(d))
    assert np.array_equal(m.final(tok, IH.window_split(WIN, 2, 2)), want)
    lm = CK.LongModel(str(d), threads=1)
    assert np.array_equal(lm.final(tok), want)


def test_slim_round_trip(gck, tmp_path):
    """slim_ckpt pack / unpack of a gated checkpoint with rope_glob: the gate matrices packed, rope_glob.npy carried, the
    spec decoder's logits of the unpacked checkpoint the original's."""
    script = ROOT / "scripts" / "slim_ckpt.py"
    out = tmp_path / "slim"
    for args in (["pack", gck, out, "--archive", "none", "--interp"], ["unpack", out, tmp_path / "full", "--interp"]):
        r = subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, cwd=ROOT,
                           timeout=900)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert (out / "step_00001" / "0.g.w8.npy").exists() and (out / "rope_glob.npy").exists()
    full = tmp_path / "full" / "step_00001"
    cfg, par = HD.load_params(str(gck))
    cfg2, par2 = HD.load_params(str(full))
    assert cfg2.GATE == 1 and cfg2.rope_glob == cfg.rope_glob
    assert np.array_equal(HD.train_logits(cfg, par, TOKS[:12]), HD.train_logits(cfg2, par2, TOKS[:12]))
