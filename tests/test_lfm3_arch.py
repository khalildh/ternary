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
