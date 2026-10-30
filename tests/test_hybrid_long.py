"""Long windows for the integer hybrid trainer (docs/integer_hybrid.md "Long windows"): the bounds past T = 1024
(dK^'s column sums in exact blocks), the recomputed attention of the training step (attn=recompute: the forward keeps
each row's m and Ss, the backward recomputes the probabilities by chunks of query rows) equal to the stored one bit for
bit, and YaRN's RoPE in the trainer (rope=yarn yarn=L: the decoder's q / k tables). The spec, the interpreter's
simulation of the gpu kernels and the compiled trainer (CPU and GPU) against each other."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_int_train.tern"
on_metal = target.METAL
needs_metal = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid_int import make_dir, check_state, lines_of, run  # noqa: E402


def reference(d, steps, total, warmup, **kw):
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


# ---------------------------------------------------------------- the spec

def test_bounds_admit_long_windows():
    """Windows up to 32768 tokens, N = B T <= 2^15 (the next pretraining's 32k stage: 3^11 two-level, 32768 x 1);
    the flat head only while its (N, V) logits stay at N V <= 2^31."""
    IH.Cfg(32768, 768, 12, 8, 80, 4, 4, 4096)
    IH.Cfg(32768, 768, 12, 8, 80, 4, 2, 8192)
    IH.Cfg(32768, 768, 12, 8, 80, 4, 4, 8192)
    IH.Cfg(32768, 768, 12, 8, 80, 4, 1, 32768)
    IH.Cfg(3 ** 11, 768, 12, 8, 80, 4, 1, 32768, CQ=45, NG=243)
    for bad in ([32768, 768, 12, 8, 80, 4, 1, 32769], [32768, 768, 12, 8, 80, 4, 2, 32768],   # T, N = B T
                [32768, 768, 12, 8, 80, 4, 8, 8192], [131072, 768, 12, 8, 80, 4, 1, 32768]):  # N; flat N V
        with pytest.raises(AssertionError):
            IH.Cfg(*bad)


def test_dw_bound_at_n_32768():
    """The bounds that grow with N and T, at N = T = 2^15 and D = 1024 (the docstring's proofs): the cube's dW product
    z = G M' (G <= 127 127^2 N, M' = rshr(2^22 sqd(D), 14)) below 2^63, the int8 dW sums in int32, the attention's
    row mass, O, rd and dV^ in their formats."""
    N = T = 1 << 15
    Mc = ((1 << 22) * IH.sqd(1024) + (1 << 13)) >> 14
    assert 127 * 127 ** 2 * N * Mc < 1 << 63
    assert 127 ** 2 * N < 1 << 31
    mass = (1 << 15) + T // 2
    assert mass * (1 << 20) < 1 << 36 and (1 << 31) * mass < 1 << 47 and (1 << 46) * T < 1 << 63


def test_rshr_sum_exact():
    """rshr_sum is the true rshr of the sum (Python ints) for parts whose sum leaves int64, and rshr for one part."""
    rng = np.random.default_rng(1)
    parts = [rng.integers(-(1 << 62) + 1, 1 << 62, 64) for _ in range(8)]
    parts[0][:8] = (1 << 62) - 1                                # a sum past 2^63
    for s in (12, 15):
        got = IH.rshr_sum(parts, s)
        want = [(sum(int(p[i]) for p in parts) + (1 << (s - 1))) >> s for i in range(64)]
        assert [int(x) for x in got] == want
        assert np.array_equal(IH.rshr_sum(parts[:1], s), R.rshr(parts[0], s))


def test_dk_column_sum_past_int64():
    """dK^ at T = 4096 and DH = 2 with every dS'_ij and q_i near its bound: the first column sums leave int64
    (2^63.6), the blocked sum is the exact one (then saturated, counted)."""
    T, DH = 4096, 2
    dS = np.full((1, 1, T, T), 3 << 30, np.int64) * np.tril(np.ones((T, T), np.int64))
    qh = np.full((1, 1, T, DH), (1 << 20) - 1, np.int64)
    got = IH.colsum_dk(dS, qh)
    for j in (0, 1000, 4095):
        want = ((T - j) * (3 << 30) * ((1 << 20) - 1) + 2048) >> 12
        assert int(got[0, 0, j, 0]) == want
    assert int(got[0, 0, 0, 0]) > 1 << 51


@pytest.mark.parametrize("cfg,chunk", [([70, 32, 2, 2, 6, 4, 2, 40], 16), ([70, 32, 1, 2, 6, 1, 1, 100], 32),
                                       ([70, 16, 1, 2, 4, 4, 1, 1100], 256)], ids=["T40", "T100-kvq1", "T1100"])
def test_recompute_equals_stored_spec(tmp_path, cfg, chunk):
    """Trainer(attn="recompute") == Trainer(attn="stored"): 3 steps, every step line and every state array, with
    chunks of query rows that split the window (and past 1024 positions)."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=2, seed=11)
    a = reference(d, 3, 10, 2)
    b = reference(d, 3, 10, 2, attn="recompute", attn_chunk=chunk)
    assert a[0] == b[0]
    for k in a[1]:
        assert np.array_equal(a[1][k], b[1][k]), k


def test_recompute_backward_equals_random():
    """attn_bwd_recompute == attn_bwd on random wide q / k / v / dO (the clamps' range), any chunk size."""
    rng = np.random.default_rng(3)
    cfg = IH.Cfg(70, 48, 1, 2, 6, 4, 2, 70)
    big = (1 << 20) - 1
    q = rng.integers(-big, big + 1, (cfg.N, cfg.D))
    k = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    v = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    dO = rng.integers(-(1 << 31) + 1, 1 << 31, (cfg.N, cfg.D))
    want = IH.attn_bwd(q, k, v, dO, cfg)
    O, mx, Ss = IH.attend_3pass(q, k, v, cfg, stats=True)
    assert np.array_equal(O, IH.attend(q, k, v, cfg))
    for chunk in (1, 7, 32, 70, 256):
        got = IH.attn_bwd_recompute(q, k, v, dO, mx, Ss, cfg, chunk)
        for g, w in zip(got, want):
            assert np.array_equal(g, w), chunk


def test_yarn_tables_are_the_decoders(tmp_path):
    """Trainer(yarn=L, yarn_t0=T0): k's table and q's (the temperature) are the decoder's for the model trained on T0
    positions (intref_hybrid_decode rope_tables), and q's differs from k's."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 1, 64], batches=1)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tr = IH.Trainer(cfg, par, yarn=64, yarn_t0=16)
    tk, tq = HD.rope_tables(64, cfg.DH, 16, 64)
    assert np.array_equal(tr.table, tk) and np.array_equal(tr.tableq, tq) and not np.array_equal(tk, tq)
    plain = IH.Trainer(cfg, par)
    assert np.array_equal(plain.table, IH.rope_table(64, cfg.DH)) and plain.tableq is plain.table


def test_yarn_changes_the_step(tmp_path):
    """rope=yarn trains differently from plain RoPE (the tables reach the forward and the backward), and recompute
    with YaRN equals stored with YaRN."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=2, seed=12)
    a = reference(d, 2, 10, 2)
    b = reference(d, 2, 10, 2, yarn=160, yarn_t0=10)
    c = reference(d, 2, 10, 2, yarn=160, yarn_t0=10, attn="recompute", attn_chunk=32)
    assert a[0] != b[0] and b[0] == c[0]
    for k in b[1]:
        assert np.array_equal(b[1][k], c[1][k]), k


# ---------------------------------------------------------------- the trainer (interpreter: tensor code, kernels' simulation)

def steps_cmd(d, steps, extra):
    return [sys.executable, "-m", "tern", str(PROG), "steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + extra


SIM = [("gpu", [70, 32, 2, 2, 6, 4, 2, 40], ["attn=recompute", "attn_chunk=32"], dict(attn="recompute")),
       ("gpu", [70, 32, 1, 2, 6, 1, 1, 100], ["attn=recompute", "attn_chunk=64", "rope=yarn", "yarn=400", "yarn_base=25"],
        dict(attn="recompute", yarn=400, yarn_t0=25)),
       ("gpu", [70, 32, 1, 2, 6, 4, 2, 40], ["rope=yarn", "yarn=160", "yarn_base=10"], dict(yarn=160, yarn_t0=10)),
       ("cpu", [70, 32, 1, 2, 6, 4, 2, 40], ["rope=yarn", "yarn=160", "yarn_base=10"], dict(yarn=160, yarn_t0=10)),
       ("cpu", [70, 32, 1, 2, 6, 4, 2, 40], ["attn=recompute"], {})]


@pytest.mark.parametrize("device,cfg,extra,kw", SIM, ids=["sim-rc", "sim-rc-yarn-kvq1", "sim-yarn", "cpu-yarn", "cpu-rc"])
def test_interpreter_matches_reference(tmp_path, device, cfg, extra, kw):
    """attn=recompute in the kernels' simulation (chunks of 32 / 64 query rows: two to four chunks, a short last one;
    it stops on races, divergent barriers and inexact matrix sums) and rope=yarn (both paths) against the spec, 2 steps:
    the step lines and every state array. (The CPU path ignores attn=recompute: it computes the same integers.)"""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=2, seed=13)
    lines, state = reference(d, 2, 10, 2, **kw)
    out = run(steps_cmd(d, 2, extra), {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("extra,kw", [([], {}), (["attn=recompute", "attn_chunk=256"], dict(attn="recompute"))],
                         ids=["stored", "recompute"])
def test_interpreter_past_1024(tmp_path, extra, kw):
    """1100 positions in the kernels' simulation: the stored attention's dK^ / dV^ sums fold every 1024 queries, the
    recomputed one adds five chunks' parts (attn_fin)."""
    d = make_dir(tmp_path / "m", cfg=[70, 16, 1, 2, 4, 4, 1, 1100], batches=1, seed=14)
    lines, state = reference(d, 1, 10, 2, **kw)
    out = run(steps_cmd(d, 1, extra), {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_decoder_yarn_base_is_the_trainers(tmp_path):
    """The reference decoder with yarn_t0 (a YaRN fine-tune's rope.npy: the model trained on T0 positions, its window
    now T) computes the trainer's forward with Trainer(yarn=L, yarn_t0=T0), position by position."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 1, 48], batches=1, seed=15)
    cfg = IH.Cfg.load(d)
    par = IH.from_float(cfg, np.load(d / "params.npy"))
    tok = np.load(d / "tok.npy")[0]
    want = IH.Trainer(cfg, par, yarn=96, yarn_t0=12).forward(tok, tok)["logits"]
    assert not np.array_equal(want, IH.Trainer(cfg, par).forward(tok, tok)["logits"])
    dec = HD.Decoder(cfg, par, tmax=48, yarn=96, yarn_t0=12)
    got = np.stack([dec.step(np.array([t]))[0] for t in tok])
    assert np.array_equal(got, want)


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
    ("gpu", [70, 32, 2, 2, 6, 4, 2, 40], 3, ["attn=recompute", "attn_chunk=32"], dict(attn="recompute")),
    ("gpu", [70, 32, 2, 2, 6, 1, 4, 96], 3, ["attn=recompute"], dict(attn="recompute")),
    ("gpu", [70, 16, 1, 2, 4, 4, 1, 1100], 2, [], {}),
    ("gpu", [70, 16, 1, 2, 4, 4, 1, 1100], 2, ["attn=recompute", "attn_chunk=256"], dict(attn="recompute")),
    ("cpu", [70, 16, 1, 2, 4, 4, 1, 1100], 2, [], {}),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 2048], 2, ["attn=recompute", "rope=yarn", "yarn=8192", "yarn_base=1024"],
     dict(attn="recompute", yarn=8192, yarn_t0=1024)),
    ("gpu", [200, 192, 1, 2, 8, 4, 1, 2048], 1, ["rope=yarn", "yarn=8192", "yarn_base=1024"],
     dict(yarn=8192, yarn_t0=1024)),
    ("cpu", [70, 32, 1, 2, 6, 4, 2, 64], 2, ["rope=yarn", "yarn=256", "yarn_base=16"], dict(yarn=256, yarn_t0=16)),
    ("gpu", [70, 16, 1, 2, 4, 4, 2, 9216], 1, ["attn=recompute"], dict(attn="recompute")),
    ("gpu", [70, 16, 1, 2, 4, 4, 4, 8192], 1, ["attn=recompute"], dict(attn="recompute")),
    ("gpu", [70, 32, 3, 2, 6, 4, 2, 40], 3, ["layer_recompute=1"], {}),
    ("gpu", [70, 32, 3, 2, 6, 4, 2, 96], 3, ["layer_recompute=1", "attn=recompute", "attn_chunk=32"],
     dict(attn="recompute")),
]


@needs_metal
@pytest.mark.parametrize("device,cfg,steps,extra,kw", COMPILED,
                         ids=["rc-chunks", "rc-auto-kvq1", "T1100", "T1100-rc", "T1100-cpu", "T2048-DH96-rc-yarn",
                              "T2048-DH96-yarn", "cpu-yarn", "T9216-N18432-rc", "N32768-rc", "layer-recompute",
                              "layer-recompute-rc"])
def test_compiled_matches_reference(tmp_path, exe, device, cfg, steps, extra, kw):
    """Compiled, against the spec (step lines, every state array): the recomputed attention in chunks (32 rows: two
    chunks; auto: one), past 1024 positions stored (GPU, CPU) and recomputed, a head size of 96 (the d768 model's) at
    2048 positions with YaRN for 8192 over 1024 (the d768 fine-tune's tables), YaRN on the CPU, and past the old bounds
    (T 8192, N 16384): 2 x 9216 and 4 x 8192 (N = 2^15) recomputed (the 32k stage's bounds, T <= 32768, N <= 2^15);
    layer_recompute=1 (3 layers, stored and recomputed attention: the backward reruns the layers' forward)."""
    d = make_dir(tmp_path / "m", cfg=cfg, batches=steps, seed=16)
    lines, state = reference(d, steps, 10, 2, **kw)
    out = run(cap(exe) + ["steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + extra,
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


GEN = ROOT / "examples" / "hybrid_int_gen.tern"


@needs_metal
def test_yarn_finetune_resume_eval_decode(tmp_path, exe):
    """train: a base run at seq 16, then a YaRN fine-tune from its checkpoint at seq 64 (rope=yarn: T0 = the base's
    16, L = 64; attn=recompute) keeps rope.npy = [16, 64]; stopped and resumed (rope.npy read back) it writes the same
    checkpoints as one not stopped; eval reproduces the logged val loss with the run's tables; the decoder reads
    rope.npy and equals the reference decoder with yarn_t0 (and the trainer's forward)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(17)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=16"]
    common = ["eval_tokens=256", f"data={data}"]
    env = {"TERN_DEVICE": "gpu"}
    base, a, b = tmp_path / "base", tmp_path / "a", tmp_path / "b"
    run(cap(exe) + ["train", str(base), "tokens=320"] + shape + common, env)
    ck = base / "step_00010"
    ft = [f"from={ck}", "seq=64", "batch=1", "rope=yarn", "attn=recompute", "attn_chunk=32", "tokens=640",
          "ckpt_every=4"] + common
    out = run(cap(exe) + ["train", str(a)] + ft, env)
    assert "RoPE: YaRN for 64 positions of a model trained on 16" in out and "chunks of 32 query rows" in out
    assert np.load(a / "rope.npy").tolist() == [16, 64] and np.load(a / "cfg.npy").tolist()[6:8] == [1, 64]
    run(cap(exe) + ["train", str(b)] + ft + ["stop=4"], env)
    out = run(cap(exe) + ["train", str(b), "attn=recompute", "tokens=640", "ckpt_every=4"] + common, env)
    assert "resumed" in out and "RoPE: YaRN for 64 positions of a model trained on 16" in out
    for f in sorted((a / "step_00010").iterdir()):
        assert f.read_bytes() == (b / "step_00010" / f.name).read_bytes(), f.name
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap(exe) + ["eval", str(a / "step_00010")] + common, env)
    assert float(out.split()[-1]) == float(val)
    # the decoder: its tables from rope.npy
    gen = tmp_path / "gen"
    build(GEN.read_text(), gen, GEN)
    toks = np.fromfile(data / "valid.bin", np.uint16)[:40].astype(np.int64)
    pre = tmp_path / "dec"
    out = run(cap(gen) + [str(a / "step_00010"), "ids=" + ",".join(map(str, toks)), f"check={pre}"], env)
    got = np.load(f"{pre}_dec.npy")
    cfg = IH.Cfg.load(a)
    par = {}
    for n, _, _ in IH.mat_names(cfg):
        par[n], par[n + ".e"] = np.load(a / "step_00010" / f"{n}.npy").astype(np.int64), \
            np.load(a / "step_00010" / f"{n}.e.npy")
    for n in IH.gain_names(cfg):
        par[n] = np.load(a / "step_00010" / f"{n}.npy")
    dec = HD.Decoder(cfg, par, tmax=64, yarn=64, yarn_t0=16)
    want = np.stack([dec.step(np.array([t]))[0] for t in toks])
    assert np.array_equal(got, want)
    c1 = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 40, cfg.CQ)
    fw = IH.Trainer(c1, par, yarn=64, yarn_t0=16)
    assert np.array_equal(fw.forward(toks, toks)["logits"], want)
