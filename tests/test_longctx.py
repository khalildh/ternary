"""Decoding the integer hybrid far past its trained length, exactly (docs/integer_hybrid.md "Long contexts", "Integer
RoPE tables"; docs/long_context.md):

- pbits=N: the global heads' attention probabilities in QN (local heads Q15): 15 keeps every integer, N > 15 the spec
  decoder == the training forward with the same N == the tern decoder on the CPU and in the gpu kernels' simulation
  (dn_attn, attn_split, dec_attn, the batched prefill's stored and recomputed attention), and less of a row's mass is
  lost to rounding;
- the integer RoPE / YaRN tables (tern/intref_rope.py, tern/std/ropeint.tern): the tern module's integers are the
  spec's, they agree with libm's (here) at every table an existing checkpoint uses and but for rare near-ties past
  them; the decoders / trainer use them by default and libm's only when asked (rope_int=0 or a run's ropeint.npy =
  [0]);
- YaRN past the checkpoint's length: L = T past L (IH.yarn_at), the tables within L unchanged;
- the next6-l8 checkpoint's integers under default options unchanged (tests/l8_fingerprint.py; skipped without it).
"""

import math
import os
import subprocess
import sys
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import intref_rope as RI

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "examples" / "hybrid_int_gen.tern"
TRAIN = ROOT / "examples" / "hybrid_int_train.tern"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid_decode import make_ckpt  # noqa: E402

TOKS = [(i * 37 + 11) % 70 for i in range(24)]
WIN = IH.window_layout(2, 2, heads=[[0, 4], [3, 0]], sinks=1)     # one local head per layer (W 4, 3), one global


def run(cmd, env=None, t=900):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def interp(*args):
    return [sys.executable, "-m", "tern", *map(str, args)]


@pytest.fixture(scope="module")
def ck(tmp_path_factory):
    """A small random checkpoint (KVQ 4) with local / global heads (window.npy in its run)."""
    run_dir = tmp_path_factory.mktemp("lc")
    d = make_ckpt(run_dir, [70, 32, 2, 2, 6, 4, 1, 16])
    np.save(run_dir / "window.npy", WIN)
    return d


# ---------------------------------------------------------------- pbits: the spec

def test_pbits_auto():
    assert [IH.pbits_auto(T) for T in (1, 1024, 1025, 2048, 8192, 16384, 262144, 1 << 22)] == \
        [15, 15, 16, 16, 18, 19, 23, 24]


def test_pbits_15_is_the_trained_attention():
    rng = np.random.default_rng(0)
    cfg = IH.Cfg(70, 48, 1, 2, 6, 4, 2, 70)
    big = (1 << 20) - 1
    q = rng.integers(-big, big + 1, (cfg.N, cfg.D))
    k = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    v = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    assert np.array_equal(IH.attend(q, k, v, IH.with_pbits(cfg, 15)), IH.attend(q, k, v, cfg))
    c20 = IH.with_pbits(cfg, 20)
    assert np.array_equal(IH.attend_3pass(q, k, v, c20, block=16), IH.attend(q, k, v, c20))
    assert not np.array_equal(IH.attend(q, k, v, c20), IH.attend(q, k, v, cfg))
    with pytest.raises(AssertionError):
        IH.attn_bwd(q, k, v, q, c20)                # inference only
    with pytest.raises(AssertionError):
        IH.with_pbits(cfg, IH.PBITS_MAX + 1)


@pytest.mark.parametrize("pb", [15, 19, 26])
def test_pbits_decoder_is_the_forward(ck, pb):
    """The spec decoder (step by step and the batched prefill) == the training forward with the same pbits, local
    heads at Q15 in both."""
    cfg, par = HD.load_params(str(ck))
    want = HD.train_logits(cfg, par, TOKS, window=WIN, pbits=pb)
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, pbits=pb)
    assert np.array_equal(np.stack([dec.step([t])[0] for t in TOKS]), want)
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, pbits=pb)
    assert np.array_equal(dec.prefill(np.array(TOKS)[:, None], chunk=7)[0], want[-1])
    if pb != 15:
        assert not np.array_equal(want, HD.train_logits(cfg, par, TOKS, window=WIN))


def test_pbits_shrink_the_mass_error():
    """A row of T keys with scores spread over e^-6 (a flat global head at long range): the probabilities' rounding
    loses |sum p - 2^N| / 2^N of the mass and moves O = sum p v / 2^N off the unrounded softmax's; at pbits_auto(T)
    both errors are smaller than at Q15 by about 2^(N - 15)."""
    rng = np.random.default_rng(1)
    for T in (4096, 16384, 65536):
        S = rng.integers(-6 << 16, 1, (8, T))
        e = R.iexp(S - S.max(axis=1, keepdims=True))
        Ss = e.sum(axis=1, keepdims=True)
        v = rng.integers(-(1 << 20), 1 << 20, T)
        exact = (e.astype(np.float64) / Ss) @ v
        errs = {}
        for N in (15, IH.pbits_auto(T)):
            p = IH.qprobs(e, Ss, N)
            mass = np.abs(p.sum(axis=1) - (1 << N)).max() / 2.0 ** N
            out = np.abs((p @ v) / 2.0 ** N - exact).max() / np.abs(v).max()
            errs[N] = (mass, out)
        N = IH.pbits_auto(T)
        assert N > 15
        assert errs[N][0] * 2 ** (N - 15) / 4 < errs[15][0] and errs[N][1] * 2 ** (N - 15) / 4 < errs[15][1], (T, errs)


# ---------------------------------------------------------------- pbits: the tern decoder (CPU, gpu kernels' simulation)

def gen_check(ck, tmp_path, dev, extra, toks=TOKS):
    pre = tmp_path / "c"
    out = run(interp(GEN, ck, "ids=" + ",".join(map(str, toks)), f"check={pre}", "tmax=32", *extra),
              {"TERN_DEVICE": dev})
    assert "(agree: true)" in out, out
    return np.load(f"{pre}_dec.npy"), out


# (dev, extra): the CPU's tensor code; GPU: the matrix-vector step's dn_attn, its attn_split (split=4), the GPU step's
# dec_attn (33 rows)
@pytest.mark.parametrize("dev,extra", [("cpu", []), ("gpu", []), ("gpu", ["split=4"]), ("gpu", ["rows=33"])],
                         ids=["cpu", "dn_attn", "attn_split", "dec_attn"])
@pytest.mark.parametrize("pb", ["15", "21"])
def test_pbits_tern_decoder(ck, tmp_path, dev, extra, pb):
    toks = TOKS if dev == "cpu" else TOKS[:12]
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, pbits=int(pb))
    want = np.stack([dec.step([t])[0] for t in toks])
    got, out = gen_check(ck, tmp_path, dev, [f"pbits={pb}", *extra], toks)
    assert np.array_equal(got[:, :] if "rows=33" not in extra else got, want)
    assert f"pbits={pb}" in out and "rope=plain rope_tables=int" in out


# the batched prefill's kernels: stored scores (pf_sc, pf_sm, pf_pv), recomputed (pf_rcs, pf_rcv: matrix units, p s'
# in pieces), quantized queries (pf_sct, ...): the last position's logits after the prompt in chunks of 8
@pytest.mark.parametrize("extra", [["attn=stored"], ["attn=recompute"], ["qlevels=4"]], ids=["pf_pv", "pf_rcv", "ql4"])
@pytest.mark.parametrize("pb", [15, 22])
def test_pbits_gpu_prefill(ck, tmp_path, extra, pb):
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, pbits=pb, qlevels=4 if "qlevels=4" in extra else 0)
    want = dec.prefill(np.array(TOKS[:20])[:, None], chunk=8)
    pre = tmp_path / "d"
    run(interp(GEN, ck, "ids=" + ",".join(map(str, TOKS[:20])), f"dump={pre}", "tmax=32", "prefill=8", f"pbits={pb}",
               *extra), {"TERN_DEVICE": "gpu"})
    assert np.array_equal(np.load(f"{pre}_last.npy"), want)


def test_pbits_auto_option(ck, tmp_path):
    """pbits=auto: pbits_auto(tmax) (tmax 32: 15), and a bad value stops the decoder."""
    _, out = gen_check(ck, tmp_path, "cpu", ["pbits=auto"], TOKS[:4])
    assert "pbits=15" in out
    r = subprocess.run(interp(GEN, ck, "ids=1,2", "check=" + str(tmp_path / "x"), "pbits=27"), capture_output=True,
                       text=True, cwd=ROOT, env=dict(os.environ, TERN_DEVICE="cpu"))
    assert r.returncode != 0 and "pbits=27: 15..26" in r.stderr


# ---------------------------------------------------------------- integer RoPE tables

def test_rope_int_constants():
    getcontext().prec = 50
    pi = Decimal(0)
    for k in range(60):             # BBP
        pi += (Decimal(4) / (8 * k + 1) - Decimal(2) / (8 * k + 4) - Decimal(1) / (8 * k + 5) - Decimal(1) / (8 * k + 6)) \
            / Decimal(16) ** k
    two = Decimal(2)
    assert RI.LN2 == int((two.ln() * two ** 60).to_integral_value())
    assert RI.LN10000 == int((Decimal(10000).ln() * two ** 60).to_integral_value())
    assert RI.INV2PI == int((two ** 60 / (2 * pi)).to_integral_value())
    assert RI.TP35 == int((2 * pi * two ** 35).to_integral_value())
    assert RI.TP48 == int((2 * pi * two ** 48).to_integral_value())
    # the per-frequency steps against exact values
    for DH in (16, 96):
        for j, ph in enumerate(RI.phis(DH)):
            want = (-(Decimal(2 * j) / DH) * Decimal(10000).ln()).exp() / (2 * pi) * two ** 60
            assert abs(ph - want) < 64, (DH, j)
    assert abs(RI.mag(1024, 8192) - ((Decimal(8).ln() / 10 + 1) ** 2) * two ** 40) < 4
    CT, ST = RI.sector_tables()
    for k in (0, 1, 511, 1024, 1500, 4095):
        assert abs(CT[k] - math.cos(2 * math.pi * k / 4096) * 2.0 ** 40) < 2
        assert abs(ST[k] - math.sin(2 * math.pi * k / 4096) * 2.0 ** 40) < 2


@pytest.mark.parametrize("T,DH,T0,L", [(4096, 96, 0, 0), (8192, 96, 1024, 8192), (2048, 16, 16, 2048)])
def test_rope_int_matches_libm(T, DH, T0, L):
    """The integer tables == libm's (tern/intref_hybrid.py rope_tables_libm) here entry for entry (at 256K positions 2
    of 25M q entries differ by one: scripts/research/ropeint_diff.py); the default tables are the integer ones."""
    ik, iq = RI.rope_tables(T, DH, T0, L)
    lk, lq = IH.rope_tables_libm(T, DH, T0, L)
    assert np.array_equal(ik, lk) and np.array_equal(iq, lq)
    assert np.array_equal(IH.rope_tables(T, DH, T0, L)[1], iq) and np.array_equal(IH.rope_tables(T, DH, T0, L, 0)[1], lq)
    if L == 0:
        assert np.array_equal(IH.rope_table(T, DH), ik) and np.array_equal(IH.rope_table(T, DH, 0), lk)


def test_checkpoint_tables_integer_equals_libm():
    """Every table the existing checkpoints use (plain to 32K, YaRN 4096 / 1024 and 8192 / 1024 to 2 L; DH 16 .. 128):
    this machine's libm == the integer tables entry for entry (scripts/research/ropeint_diff.py --checkpoints, which
    the Mac the checkpoints were trained on must pass too)."""
    sys.path.insert(0, str(ROOT / "scripts" / "research"))
    import ropeint_diff
    assert ropeint_diff.checkpoints() == 0


@pytest.mark.parametrize("T,DH,T0,L", [(40, 16, 0, 0), (4100, 96, 1024, 8192), (300, 64, 16, 300)])
def test_rope_int_tern_is_the_spec(tmp_path, T, DH, T0, L):
    """tern/std/ropeint.tern computes the spec's integers (the tables over a chunk boundary, the frequencies, the
    magnitude, the hash)."""
    prog = tmp_path / "ri.tern"
    prog.write_text(f"""import ropeint
let (tk, tq) = ropeint.tables({T}, {DH}, {T0}, {L})
save_tensor("{tmp_path}/k.npy", tk)
save_tensor("{tmp_path}/q.npy", tq)
save_tensor("{tmp_path}/f.npy", ropeint.phis({DH}, {T0}, {L}))
print(ropeint.mag({T0}, {L}), ropeint.hash(tk, tq))
""")
    out = run(interp(prog)).split()
    tk, tq = RI.rope_tables(T, DH, T0, L)
    assert np.array_equal(np.load(tmp_path / "k.npy"), tk) and np.array_equal(np.load(tmp_path / "q.npy"), tq)
    assert np.load(tmp_path / "f.npy").tolist() == RI.phis(DH, T0, L)
    assert [int(x) for x in out] == [RI.mag(T0, L), RI.table_hash(tk, tq)]


@pytest.fixture(scope="module")
def yck(tmp_path_factory):
    """A YaRN fine-tune's checkpoint: rope.npy = [16, 64] in its run."""
    run_dir = tmp_path_factory.mktemp("ly")
    d = make_ckpt(run_dir, [70, 32, 2, 2, 6, 4, 1, 16])
    np.save(run_dir / "rope.npy", np.array([16, 64], np.int64))
    return d


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_rope_int_decoder(yck, tmp_path, dev):
    """The tern decoder's tables are the integer ones by default (the printed hash is the spec's), its logits the spec
    decoder's (ropeint=1, the default); a run's ropeint.npy = [0] selects libm's, and rope_int=1 overrides it."""
    cfg, par = HD.load_params(str(yck))
    assert cfg.ropeint == 1 and cfg.yarn == (64, 16)
    want = np.stack([d.step([t])[0] for d in [HD.Decoder(cfg, par, tmax=32, ropeint=1)] for t in TOKS[:12]])
    pre = tmp_path / "r"
    out = run(interp(GEN, yck, "ids=" + ",".join(map(str, TOKS[:12])), f"check={pre}", "tmax=32"),
              {"TERN_DEVICE": dev})
    assert np.array_equal(np.load(f"{pre}_dec.npy"), want)
    tk, tq = RI.rope_tables(32, cfg.DH, 16, 64)
    assert f"rope=yarn:64/16 rope_tables=int rope_hash={RI.table_hash(tk, tq)} pbits=15" in out, out
    lk, lq = IH.rope_tables_libm(32, cfg.DH, 16, 64)
    np.save(yck.parent / "ropeint.npy", np.array([0], np.int64))
    try:
        assert HD.load_params(str(yck))[0].ropeint == 0
        out = run(interp(GEN, yck, "ids=1,2", f"check={pre}", "tmax=32"), {"TERN_DEVICE": "cpu"})
        assert f"rope_tables=libm rope_hash={RI.table_hash(lk, lq)}" in out
        out = run(interp(GEN, yck, "ids=1,2", f"check={pre}", "tmax=32", "rope_int=1"), {"TERN_DEVICE": "cpu"})
        assert "rope_tables=int" in out
    finally:
        os.remove(yck.parent / "ropeint.npy")


@pytest.mark.parametrize("ri", [1, 0])
def test_rope_int_trainer(tmp_path, ri):
    """hybrid_int_train (CPU, with YaRN; the integer tables, the default, and rope_int=0) == the spec Trainer with the
    same ropeint: the step lines and every state array."""
    from test_hybrid_int import check_state, lines_of, make_dir
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=2, seed=13)
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=10, warmup=2, yarn=160,
                    yarn_t0=10, ropeint=ri)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(2):
        i = tr.step(toks[s], tgts[s])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    out = run(interp(TRAIN, "steps", d, 2, 10, 2, 0, IH.LR, "rope=yarn", "yarn=160", "yarn_base=10",
                     *([] if ri else ["rope_int=0"])), {"TERN_DEVICE": "cpu"})
    assert lines_of(out) == lines
    check_state(tr.state(), d / "tern")


# ---------------------------------------------------------------- YaRN past the checkpoint's length

def test_yarn_at():
    assert IH.yarn_at((8192, 1024), 4096) == (8192, 1024) and IH.yarn_at((8192, 1024), 8192) == (8192, 1024)
    assert IH.yarn_at((8192, 1024), 16384) == (16384, 1024) and IH.yarn_at((0, 0), 16384) == (0, 0)


def test_yarn_default_past_l(yck):
    """The checkpoint's tables at T <= L are its own (L = 64) bit for bit; past L YaRN for L = T over the same T0, in
    ckpt_tables and the reference decoder's default (an explicit yarn= wins)."""
    cfg, par = HD.load_params(str(yck))
    for T in (32, 64):
        own = IH.rope_tables(T, cfg.DH, 16, 64)
        assert all(np.array_equal(a, b) for a, b in zip(IH.ckpt_tables(cfg, T), own))
        assert np.array_equal(HD.Decoder(cfg, par, tmax=T).tableq, own[1])
    st = IH.rope_tables(96, cfg.DH, 16, 96)
    assert all(np.array_equal(a, b) for a, b in zip(IH.ckpt_tables(cfg, 96), st))
    assert np.array_equal(HD.Decoder(cfg, par, tmax=96).tableq, st[1])
    assert np.array_equal(HD.Decoder(cfg, par, tmax=96, yarn=64, yarn_t0=16).tableq, IH.rope_tables(96, cfg.DH, 16, 64)[1])
    assert not np.array_equal(st[1][:64], IH.rope_tables(64, cfg.DH, 16, 64)[1])
    assert IH.yarn_kw(cfg, 96) == {"yarn": 96, "yarn_t0": 16, "ropeint": 1}
    assert IH.yarn_kw(cfg) == {"yarn": 64, "yarn_t0": 16, "ropeint": 1}


def test_yarn_default_past_l_gen(yck, tmp_path):
    """hybrid_int_gen: tmax <= L the checkpoint's tables (rope=yarn:64/16); tmax > L YaRN for L = tmax with a note
    (rope=yarn:96/16:stretched), == the reference decoder's default; yarn=64 keeps L."""
    cfg, par = HD.load_params(str(yck))
    toks = TOKS[:6]
    pre = tmp_path / "y"
    out = run(interp(GEN, yck, "ids=" + ",".join(map(str, toks)), f"check={pre}", "tmax=64"), {"TERN_DEVICE": "cpu"})
    assert "rope=yarn:64/16 rope_tables=int" in out and "note:" not in out
    out = run(interp(GEN, yck, "ids=" + ",".join(map(str, toks)), f"check={pre}", "tmax=96"), {"TERN_DEVICE": "cpu"})
    assert "note: tmax=96 is past the checkpoint's YaRN length 64" in out and "rope=yarn:96/16:stretched" in out
    dec = HD.Decoder(cfg, par, tmax=96)
    assert np.array_equal(np.load(f"{pre}_dec.npy"), np.stack([dec.step([t])[0] for t in toks]))
    out = run(interp(GEN, yck, "ids=1,2", f"check={pre}", "tmax=96", "yarn=64"), {"TERN_DEVICE": "cpu"})
    assert "rope=yarn:64/16 " in out and "note:" not in out


# ---------------------------------------------------------------- the next6-l8 checkpoint unchanged

L8 = os.environ.get("TERN_L8_CKPT", "/home/user/ternary/runs/next6-l8-final-full/step_03973")
# recorded on the base commit (f589b90, before pbits / the integer tables / the YaRN default) by tests/l8_fingerprint.py
L8_WANT = {"logits": 672325180, "gl": 1862895698, "argmax": 95, "tk": 2019472956, "tq": 1398491945,
           "table": [-20397, -12469, -4299, 23517, -21012, 11402, 1549, -23856]}


@pytest.mark.skipif(not Path(L8).is_dir(), reason="the next6-l8 checkpoint is not here (TERN_L8_CKPT)")
def test_l8_checkpoint_unchanged():
    """The real L8 checkpoint (12 layers, d768, 36 global + 60 local heads, qlevels 4, YaRN 8192 over 1024) under
    default options: its decoder's logits and group scores after 300 tokens and its RoPE tables are the base commit's."""
    import l8_fingerprint
    assert l8_fingerprint.fingerprint(L8) == L8_WANT


# ---------------------------------------------------------------- compiled, Metal (a Mac: skipped elsewhere)

@pytest.fixture(scope="module")
def gen_exe(tmp_path_factory):
    from tern import target
    from tern.compiler import build
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(GEN.read_text(), str(p), str(GEN))
    return p


@pytest.mark.parametrize("dev,extra", [("cpu", []), ("gpu", []), ("gpu", ["split=4"]), ("gpu", ["rows=33"]),
                                       ("gpu", ["rope_int=0"])],
                         ids=["cpu", "dn_attn", "attn_split", "dec_attn", "rope_int"])
def test_compiled_pbits(gen_exe, ck, tmp_path, dev, extra):
    """Compiled (the Metal kernels on the device): pbits=21 step by step == the spec decoder."""
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, pbits=21, ropeint=0 if "rope_int=0" in extra else 1)
    want = np.stack([dec.step([t])[0] for t in TOKS])
    pre = tmp_path / "c"
    out = run([str(gen_exe), str(ck), "ids=" + ",".join(map(str, TOKS)), f"check={pre}", "tmax=32", "pbits=21", *extra],
              {"TERN_DEVICE": dev})
    assert "(agree: true)" in out, out
    assert np.array_equal(np.load(f"{pre}_dec.npy"), want)


@pytest.mark.parametrize("extra", [["attn=stored"], ["attn=recompute"], ["qlevels=4"]], ids=["pf_pv", "pf_rcv", "ql4"])
def test_compiled_pbits_prefill(gen_exe, ck, tmp_path, extra):
    """Compiled, the batched prefill's kernels on the device with pbits=22 == the spec decoder's last logits."""
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, tmax=32, window=WIN, pbits=22, qlevels=4 if "qlevels=4" in extra else 0)
    want = dec.prefill(np.array(TOKS[:20])[:, None], chunk=8)
    pre = tmp_path / "d"
    run([str(gen_exe), str(ck), "ids=" + ",".join(map(str, TOKS[:20])), f"dump={pre}", "tmax=32", "prefill=8",
         "pbits=22", *extra], {"TERN_DEVICE": "gpu"})
    assert np.array_equal(np.load(f"{pre}_last.npy"), want)


def test_hf_release_rope_table_is_the_integer_one():
    """scripts/hf_release/inthybrid.py (standalone numpy) carries the integer plain table inline: the spec's."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("inthybrid", ROOT / "scripts" / "hf_release" / "inthybrid.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for T, DH in ((5000, 96), (300, 16), (1100, 64)):
        assert np.array_equal(m.rope_table(T, DH), RI.rope_tables(T, DH)[0])
