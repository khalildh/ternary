"""Quantized queries trained in (docs/integer_hybrid.md "Trit queries"): the trainer's qlevels=L (4: two trits, 1:
ternary) quantizes q after RoPE per head vector as K is, in the forward of every path, and trains it straight through
(the backward reads q^ where it read q; dq^ is taken as dq). The spec (tern/intref_hybrid.py Trainer(qlevels=L)): its
forward is the decoder's with qlevels=L, its gradient the straight-through one; the trainer (CPU tensor code, the
kernels' simulation, compiled CPU and Metal; attn=stored and attn=recompute) against the spec bit for bit; a run keeps
L in RUN/qlevels.npy, read on a resume, by eval and by the decoder."""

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
from test_hybrid_int import make_dir, check_state, lines_of, run  # noqa: E402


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

@pytest.mark.parametrize("ql", [4, 1])
def test_forward_is_the_decoders(tmp_path, ql):
    """Trainer(qlevels=L)'s forward: its tape holds q^ = q_quant(rope(q)), and its logits are the reference
    decoder's with qlevels=L, position by position (and differ from int32 q's)."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 1, 24], batches=1, seed=21)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tok = np.load(d / "tok.npy")[0]
    tr = IH.Trainer(cfg, par, qlevels=ql)
    f = tr.forward(tok, tok)
    q = f["layers"][0]["q"].reshape(cfg.N, cfg.H, cfg.DH)
    if ql > 1:      # q^ = s_q n_q, n_q in -L..L
        s = (np.abs(q).max(axis=-1, keepdims=True) + ql // 2) // ql
        assert (np.abs(q) <= ql * s).all() and (q % np.maximum(s, 1) == 0).all()
    else:
        assert all(len(set(np.abs(v[v != 0]).tolist())) <= 1 for v in q.reshape(-1, cfg.DH))
    assert not np.array_equal(f["logits"], IH.Trainer(cfg, par).forward(tok, tok)["logits"])
    assert np.array_equal(f["logits"], HD.train_logits(cfg, par, tok, qlevels=ql))
    dec = HD.Decoder(cfg, par, tmax=24, qlevels=ql)
    got = np.stack([dec.step(np.array([t]))[0] for t in tok])
    assert np.array_equal(got, f["logits"])


def test_backward_is_straight_through(tmp_path):
    """The gradient with qlevels=L is the attention backward at q^ passed through the quantizer unmasked: the qkv
    gradient's q part is rope_bwd(dq^) (recomputed here from the tape), and it tracks int32 q's gradient (cosine
    over all matrices: two trits close, ternary further; 13 levels closest)."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 24], batches=1, seed=22)
    cfg = IH.Cfg.load(d)
    tok, tgt = np.load(d / "tok.npy")[0], np.load(d / "tgt.npy")[0]
    tr = trainer(d, qlevels=4)
    f = tr.forward(tok, tgt)
    G = tr.backward(f, tok, 1)
    L = f["layers"][0]
    dO = IH.lin_dx(*_dx_at_attention(tr, f, tok))
    dq, dk, dv = IH.attn_bwd(L["q"], L["k"], L["v"], dO, cfg)
    dq = IH.rope_bwd(dq, cfg, tr.tableq)
    dqkv = np.concatenate([dq, IH.rope_bwd(dk, cfg, tr.table), dv], axis=-1)
    se = tr.seed + (1 << 32)
    want = IH.lin_dw(dqkv, L["ha"], L["hq"], 24, se, IH.CTR_STRIDE * 1 + 0 + 1)
    assert np.array_equal(G["0.qkv"], want)

    def grads(ql):
        t = trainer(d, qlevels=ql)
        return t.backward(t.forward(tok, tgt), tok, 1)

    def cos(a, b):
        a = np.concatenate([a[n].reshape(-1) for n, _, _ in IH.mat_names(cfg)]).astype(float)
        b = np.concatenate([b[n].reshape(-1) for n, _, _ in IH.mat_names(cfg)]).astype(float)
        return a @ b / np.sqrt((a @ a) * (b @ b))

    g0 = grads(0)
    c13, c4, c1 = cos(grads(13), g0), cos(G, g0), cos(grads(1), g0)
    assert c13 > 0.999 and c4 > 0.99 and c1 > 0.9, (c13, c4, c1)


def _dx_at_attention(tr, f, tok):
    """(dx, e, W8, seed, ctr) of the last layer's lin_dx through o: the backward's dx at the attention's output."""
    cfg = tr.cfg
    se = tr.seed + (1 << 32)
    ctr = lambda j, w: IH.CTR_STRIDE * 1 + 2 * j + w  # noqa: E731
    jh = 4 * cfg.NL
    dh = IH.lin_dx(f["dlogits"], tr.e("E"), tr.W8("E"), se, ctr(jh, 0))
    dx, _ = IH.B.inorm_bwd(f["x"], tr.g("gf"), dh, cfg.D0)
    L = f["layers"][0]
    S = IH.sqd(cfg.D0)
    dxy = IH.lin_dx(dx, tr.e("0.C"), tr.W8("0.C"), se, ctr(3, 0), cube_sqd=S)
    dp = IH.codes_bwd(dxy, L["c8"], L["ac"], L["p"], L["n"], cfg)
    dhm = IH.lin_dx(dp, tr.e("0.xy"), tr.W8("0.xy"), se, ctr(2, 0))
    dxb, _ = IH.B.inorm_bwd(L["xm"], tr.g("0.gm"), dhm, cfg.D0)
    dx = IH.satc(dx + dxb)
    return dx, tr.e("0.o"), tr.W8("0.o"), se, ctr(1, 0)


def test_qlevels_trains_and_recompute_is_stored(tmp_path):
    """qlevels=4 steps differently from int32 q, recompute equals stored with it, and qlevels=0 is the default."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=2, seed=23)
    a = reference(d, 2, 10, 2)
    z = reference(d, 2, 10, 2, qlevels=0)
    b = reference(d, 2, 10, 2, qlevels=4)
    c = reference(d, 2, 10, 2, qlevels=4, attn="recompute", attn_chunk=32)
    assert a[0] == z[0] and a[0] != b[0] and b[0] == c[0]
    for k in b[1]:
        assert np.array_equal(b[1][k], c[1][k]), k


# ---------------------------------------------------------------- the trainer in the interpreter

def steps_cmd(d, steps, extra):
    return [sys.executable, "-m", "tern", str(PROG), "steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + extra


SIM = [("cpu", [70, 32, 1, 2, 6, 4, 2, 40], ["qlevels=4"], dict(qlevels=4)),
       ("cpu", [70, 32, 1, 2, 6, 1, 2, 40], ["qlevels=1"], dict(qlevels=1)),
       ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], ["qlevels=4"], dict(qlevels=4)),
       ("gpu", [70, 32, 1, 2, 6, 4, 2, 40], ["qlevels=4", "attn=recompute", "attn_chunk=32"],
        dict(qlevels=4, attn="recompute")),
       ("gpu", [70, 32, 1, 2, 6, 1, 1, 64], ["qlevels=1", "rope=yarn", "yarn=256", "yarn_base=16"],
        dict(qlevels=1, yarn=256, yarn_t0=16))]


@pytest.mark.parametrize("device,cfg,extra,kw", SIM, ids=["cpu-q4", "cpu-q1-kvq1", "sim-q4", "sim-q4-rc", "sim-q1-yarn"])
def test_interpreter_matches_reference(tmp_path, device, cfg, extra, kw):
    """qlevels= in the tensor code and in the kernels' simulation (stored, recomputed, with YaRN): 2 steps, the step
    lines and every state array equal the spec's."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=2, seed=24)
    lines, state = reference(d, 2, 10, 2, **kw)
    out = run(steps_cmd(d, 2, extra), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


# ---------------------------------------------------------------- compiled (CPU and Metal)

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
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, ["qlevels=4"], dict(qlevels=4)),
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, ["qlevels=4", "attn=recompute", "attn_chunk=32"],
     dict(qlevels=4, attn="recompute")),
    ("gpu", [70, 32, 2, 2, 6, 1, 4, 96], 2, ["qlevels=1", "attn=recompute"], dict(qlevels=1, attn="recompute")),
    ("cpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, ["qlevels=4"], dict(qlevels=4)),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 1100], 2, ["qlevels=4"], dict(qlevels=4)),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 1100], 1, ["qlevels=4", "attn=recompute", "attn_chunk=256"],
     dict(qlevels=4, attn="recompute")),
]


@needs_metal
@pytest.mark.parametrize("device,cfg,steps,extra,kw", COMPILED,
                         ids=["q4", "q4-rc", "q1-rc-kvq1", "cpu-q4", "T1100-DH96-q4", "T1100-DH96-q4-rc"])
def test_compiled_matches_reference(tmp_path, exe, device, cfg, steps, extra, kw):
    """Compiled, against the spec (step lines, every state array): two-trit and ternary queries, stored and
    recomputed attention, a head size of 96 (the d768 model's) past 1024 positions."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=steps, seed=25)
    lines, state = reference(d, steps, 10, 2, **kw)
    out = run(cap(exe) + ["steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + extra, {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_run_keeps_qlevels_resume_eval_decode(tmp_path, exe):
    """train qlevels=4 keeps qlevels.npy = [4]; stopped and resumed (without the option: read back) it writes the
    same checkpoints as one not stopped; eval reproduces the logged val loss (its q^ from qlevels.npy); the decoder
    reads qlevels.npy and equals the reference decoder with qlevels=4 and the trainer's forward; a fine-tune from= the
    checkpoint keeps it, qlevels=0 drops it."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(26)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=256", f"data={data}", "tokens=640", "ckpt_every=4"]
    env = {"TERN_DEVICE": "gpu"}
    a, b = tmp_path / "a", tmp_path / "b"
    out = run(cap(exe) + ["train", str(a), "qlevels=4"] + shape + common, env)
    assert "queries: quantized per head vector, levels -4..4" in out
    assert np.load(a / "qlevels.npy").tolist() == [4]
    run(cap(exe) + ["train", str(b), "qlevels=4", "stop=4"] + shape + common, env)
    out = run(cap(exe) + ["train", str(b)] + shape + common, env)
    assert "resumed" in out and "levels -4..4" in out
    for f in sorted((a / "step_00010").iterdir()):
        assert f.read_bytes() == (b / "step_00010" / f.name).read_bytes(), f.name
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap(exe) + ["eval", str(a / "step_00010")] + common, env)
    assert float(out.split()[-1]) == float(val)
    out = run(cap(exe) + ["eval", str(a / "step_00010"), "qlevels=0"] + common, env)
    assert float(out.split()[-1]) != float(val)
    # the decoder: q quantized from qlevels.npy
    gen = tmp_path / "gen"
    build(GEN.read_text(), gen, GEN)
    toks = np.fromfile(data / "valid.bin", np.uint16)[:32].astype(np.int64)
    cfg = IH.Cfg.load(a)
    par = {}
    for n, _, _ in IH.mat_names(cfg):
        par[n], par[n + ".e"] = np.load(a / "step_00010" / f"{n}.npy").astype(np.int64), \
            np.load(a / "step_00010" / f"{n}.e.npy")
    for n in IH.gain_names(cfg):
        par[n] = np.load(a / "step_00010" / f"{n}.npy")
    dec = HD.Decoder(cfg, par, tmax=32, qlevels=4)
    want = np.stack([dec.step(np.array([t]))[0] for t in toks])
    c1 = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 32, cfg.CQ)
    assert np.array_equal(IH.Trainer(c1, par, qlevels=4).forward(toks, toks)["logits"], want)
    for dev in ("gpu", "cpu"):
        pre = tmp_path / f"dec_{dev}"
        run(cap(gen) + [str(a / "step_00010"), "ids=" + ",".join(map(str, toks)), f"check={pre}"],
            {"TERN_DEVICE": dev})
        assert np.array_equal(np.load(f"{pre}_dec.npy"), want), dev
    # fine-tunes from the checkpoint: qlevels.npy kept by default, dropped by qlevels=0
    ft = [f"from={a / 'step_00010'}", "tokens=128", "ckpt_every=2", "eval_tokens=128", f"data={data}"]
    run(cap(exe) + ["train", str(tmp_path / "f4")] + ft, env)
    assert np.load(tmp_path / "f4" / "qlevels.npy").tolist() == [4]
    run(cap(exe) + ["train", str(tmp_path / "f0"), "qlevels=0"] + ft, env)
    assert not (tmp_path / "f0" / "qlevels.npy").exists()
