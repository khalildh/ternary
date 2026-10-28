"""Incremental decoding of the integer hybrid (examples/hybrid_int_decode.tern, hybrid_int_gen.tern) against its spec
tern/intref_hybrid_decode.py on small shapes: the decoder's logits (one token at a time, ternary K / V cache) equal the
training forward's logits position by position, bit for bit, in the reference, the interpreter (tensor code, and the
simulation of the gpu kernels), and compiled on the CPU and the GPU; the integer sampler draws the same tokens; the
chat backends of a hybrid checkpoint agree."""

import os
import subprocess

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT, RUNS

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
on_metal = target.METAL
SMALL = [70, 32, 2, 2, 6, 1, 1, 16]   # V D NL H F KVQ B T
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]


@pytest.fixture(scope="module", params=[(1, 70, 127), (4, 70, 127), (4, 9000, 45)], ids=["kvq1", "kvq4", "cq45_v9000"])
def ckpt(tmp_path_factory, request):
    """RUN/cfg.npy and RUN/step_00001 with the integer parameters of a random float model (as the trainer saves);
    K / V ternary (KVQ 1) or two-trit (KVQ 4: levels -4..4); the third: codes of 45 levels (codeq, cfg.npy's 9th
    entry) and a vocabulary past 8192."""
    kvq, V, cq = request.param
    cfgv = [V] + SMALL[1:5] + [kvq] + SMALL[6:] + ([cq] if cq != 127 else [])
    return make_ckpt(tmp_path_factory.mktemp("hyb"), cfgv)


def make_ckpt(run, cfgv):
    """A random float model's integer parameters as the trainer saves them, config cfgv (V D NL H F KVQ B T [CQ])."""
    V, D, NL, H, F = cfgv[:5]
    T = cfgv[7]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


def run(cmd, env=None, t=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


def test_reference_decoder_is_the_training_forward(ckpt):
    cfg, par = HD.load_params(str(ckpt))
    full = HD.train_logits(cfg, par, PROMPT)
    dec = HD.Decoder(cfg, par, rows=2)
    rows = np.stack([dec.step([t, t]) for t in PROMPT])          # (T, rows, V)
    assert np.array_equal(rows[:, 0], full) and np.array_equal(rows[:, 1], full)
    assert len(np.unique(full)) > 100                           # not degenerate
    # the cache really holds levels -L..L (L = 1: trits) and one scale per head vector
    L = cfg.KVQ
    assert set(np.unique(dec.KT)) <= set(range(-L, L + 1)) and np.abs(dec.KT).max() == L and dec.KS.max() > 0


def check(cmd, ckpt, tmp_path, dev, tag, rows=1):
    pre = tmp_path / tag
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", f"rows={rows}"],
              env={"TERN_DEVICE": dev})
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ckpt))
    ref = HD.train_logits(cfg, par, PROMPT)
    for k in ("dec", "train"):
        assert np.array_equal(np.load(f"{pre}_{k}.npy"), ref), (tag, k)


# GPU below 33 rows: the matrix-vector step (dn_* kernels; 1 row, or groups of 4 rows: 6 = 4 + 2)
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("cpu", 3), ("gpu", 1), ("gpu", 3), ("gpu", 6)])
def test_interpreter(ckpt, tmp_path, dev, rows):
    check(["uv", "run", "python", "-m", "tern", str(PROG)], ckpt, tmp_path, dev, f"interp_{dev}", rows)


# 33 rows: the trainer's kernels (matrix-unit GEMMs); below, the matrix-vector step
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("gpu", 1), ("gpu", 5), ("gpu", 6), ("gpu", 9), ("gpu", 17), ("gpu", 33)])
def test_compiled(exe, ckpt, tmp_path, dev, rows):
    check([str(exe)], ckpt, tmp_path, dev, f"comp_{dev}", rows)


# a prompt past 256 positions (RoPE beyond the window T): the GPU attention's threads take several cached positions
# each; the decoder's logits == the training forward's. Interpreted 270 positions (tmax 300; from 265 positions the
# attention split into chunks, split=264: two chunks in the kernels' simulation), compiled 1000 (tmax 1024, dn_attn's
# most positions)
@pytest.mark.parametrize("how", ["interp", "compiled"])
def test_long_context(ckpt, tmp_path, request, how):
    if how == "interp" and request.node.callspec.id != "kvq4-interp":
        pytest.skip("interpreted on the kvq4 checkpoint only (~45 s)")
    n, tmax = (270, 300) if how == "interp" else (1000, 1024)
    toks = [(i * 37 + 11) % 70 for i in range(n)]
    cmd = ["uv", "run", "python", "-m", "tern", str(PROG)] if how == "interp" else [str(request.getfixturevalue("exe"))]
    pre = tmp_path / "long"
    extra = ["split=264"] if how == "interp" else []
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, toks)), f"tmax={tmax}", f"check={pre}", "rows=1", *extra],
              env={"TERN_DEVICE": "gpu"})
    assert "decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ckpt))
    assert np.array_equal(np.load(f"{pre}_dec.npy"), HD.train_logits(cfg, par, toks))


LONG = [(i * 37 + 11) % 70 for i in range(1100)]
_ref_cache = {}


def ref_dec(ckpt, toks, tmax, yarn=0):
    """The reference decoder's logits (T, V) of row 0 (tmax positions; yarn: YaRN's RoPE for that target length)."""
    key = (str(ckpt), tuple(toks), tmax, yarn)
    if key not in _ref_cache:
        cfg, par = HD.load_params(str(ckpt))
        dec = HD.Decoder(cfg, par, tmax=tmax, yarn=yarn)
        _ref_cache[key] = np.stack([dec.step([t])[0] for t in toks])
    return _ref_cache[key]


def dec_logits(cmd, ckpt, tmp_path, dev, toks, extra):
    pre = tmp_path / "dec"
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, toks)), f"check={pre}", *extra], env={"TERN_DEVICE": dev})
    assert "(agree: true)" in out, out
    return np.load(f"{pre}_dec.npy")


# past 1024 positions (dn_attn's threadgroup memory; the training forward is bounded to T <= 1024, so the reference
# decoder is the oracle): the GPU attention split into chunks of 256 positions (attn_split) in the matrix-vector step
# (1 and 6 rows) and the GPU step (33 rows: the cache as words, attn_split at every position); the CPU's tensor code
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("gpu", 1), ("gpu", 6), ("gpu", 33)])
def test_past_1024(exe, ckpt, tmp_path, dev, rows):
    got = dec_logits([str(exe)], ckpt, tmp_path, dev, LONG, ["tmax=1200", f"rows={rows}"])
    assert np.array_equal(got, ref_dec(ckpt, LONG, 1200))


# the split attention at short contexts (split=N: from N + 1 positions), against the training forward: one chunk
# (split=4), up to three (split=1, 600 positions)
@pytest.mark.parametrize("n,split,rows", [(12, 4, 1), (12, 4, 5), (600, 1, 1)])
def test_split_attention(exe, ckpt, tmp_path, n, split, rows):
    toks = LONG[:n]
    pre = tmp_path / "sp"
    out = run([str(exe), str(ckpt), "ids=" + ",".join(map(str, toks)), f"tmax={max(n, 16)}", f"check={pre}",
               f"rows={rows}", f"split={split}"], env={"TERN_DEVICE": "gpu"})
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out


# YaRN's RoPE (rope=yarn yarn=64: 4 x the window T = 16): q and k tables of their own (tern/intref_hybrid_decode.py
# rope_tables), == the reference decoder on the CPU, the matrix-vector step (dn_attn; split=8: attn_split), the GPU
# step (33 rows: rope_tern with q's table); the default table is unchanged (test_compiled)
@pytest.mark.parametrize("dev,extra", [("cpu", []), ("gpu", []), ("gpu", ["split=8"]), ("gpu", ["rows=33"])])
def test_yarn(exe, ckpt, tmp_path, dev, extra):
    toks = LONG[:40]
    want = ref_dec(ckpt, toks, 64, yarn=64)
    assert not np.array_equal(want, ref_dec(ckpt, toks, 64))
    got = dec_logits([str(exe)], ckpt, tmp_path, dev, toks, ["tmax=64", "rope=yarn", "yarn=64", *extra])
    assert np.array_equal(got, want)


def test_yarn_interpreter(ckpt, tmp_path, request):
    if request.node.callspec.id != "kvq4":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    toks = LONG[:20]
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    for dev, extra in (("cpu", []), ("gpu", ["split=8"])):
        got = dec_logits(interp, ckpt, tmp_path, dev, toks, ["tmax=32", "rope=yarn", "yarn=32", *extra])
        assert np.array_equal(got, ref_dec(ckpt, toks, 32, yarn=32)), dev


def test_yarn_table():
    """YaRN's tables at the d768 checkpoints' shape (DH 96, T 1024): the reference's (ctxlen.py's numpy expressions)."""
    import math
    DH, T0 = 96, 1024
    for L in (2048, 4096):
        hd = DH // 2
        th = np.array([math.exp(-float(2 * j) / DH * math.log(10000.0)) for j in range(hd)])
        s = L / T0
        r = T0 / (2 * math.pi / th)
        g = np.clip((r - 1) / (32 - 1), 0, 1)
        th = (1 - g) * th / s + g * th
        mag = (0.1 * math.log(s) + 1) ** 2
        tk, tq = HD.rope_tables(L, DH, T0, L)
        for p in (0, 1, 7, 1023, 1024, L - 1):
            a = float(p) * th
            assert [round(math.cos(x) * 16384.0) for x in a] == list(tk[p, :, 0])
            assert [round(math.sin(x) * 16384.0) for x in a] == list(tk[p, :, 1])
            assert [round(math.cos(x) * 16384.0 * mag) for x in a] == list(tq[p, :, 0])
            assert [round(math.sin(x) * 16384.0 * mag) for x in a] == list(tq[p, :, 1])
    assert np.array_equal(HD.rope_tables(64, DH, T0)[1], IH.rope_table(64, DH))


def ref_logprobs(lg, toks):
    """score='s definition on logits (n, V) Q16 of toks[:-1]: log p of toks[1:] (float64: exact l - m, exp / log of
    the platform libm, the sum a left fold in index order) and the integers [l_y, max l]."""
    import math
    lp, li = [], []
    for t in range(len(toks) - 1):
        l = lg[t].astype(np.int64)
        m, ly = int(l.max()), int(l[toks[t + 1]])
        z = np.array([math.exp(float(x) * 2.0 ** -16) for x in (l - m)])
        lp.append(float(ly - m) * 2.0 ** -16 - math.log(np.cumsum(z)[-1]))
        li.append([ly, m])
    return np.array(lp), np.array(li, dtype=np.int64)


# score=PREFIX: per position the log-probability of the prompt's next token from the decoder's integer logits ==
# ref_logprobs on the reference decoder's logits, bit for bit (the CPU, the GPU matrix-vector step and its split
# attention, the GPU step, YaRN; the prompt from idsfile=); the interpreter on one checkpoint
@pytest.mark.parametrize("dev,extra", [("cpu", []), ("gpu", []), ("gpu", ["rows=33"]), ("gpu", ["split=8"]),
                                       ("gpu", ["rope=yarn", "yarn=64"]), ("gpu", ["tmax=39"]), ("interp", [])])
def test_score(ckpt, tmp_path, request, dev, extra):
    toks = LONG[:40]
    if dev == "interp":
        if request.node.callspec.id != "kvq4-interp-extra6":
            pytest.skip("interpreted on the kvq4 checkpoint only")
        cmd, dev, toks = ["uv", "run", "python", "-m", "tern", str(PROG)], "gpu", LONG[:12]
    else:
        cmd = [str(request.getfixturevalue("exe"))]
    np.save(tmp_path / "ids.npy", np.array(toks, dtype=np.int64))
    pre = tmp_path / "sc"
    out = run([*cmd, str(ckpt), f"idsfile={tmp_path / 'ids.npy'}", f"score={pre}", *extra, "tmax=64"],
              env={"TERN_DEVICE": dev})
    lp, li = np.load(f"{pre}.npy"), np.load(f"{pre}_int.npy")
    want_lp, want_li = ref_logprobs(ref_dec(ckpt, toks, 64, yarn=64 if "rope=yarn" in extra else 0), toks)
    assert lp.dtype == np.float64 and lp.shape == (len(toks) - 1,)
    assert np.array_equal(li, want_li) and np.array_equal(lp, want_lp)
    line = [x for x in out.splitlines() if x.startswith(f"score {len(toks) - 1} positions: sum log p ")]
    assert line and np.isclose(float(line[0].split()[6].rstrip(",")), lp.sum(), rtol=1e-12, atol=0), out


REAL = RUNS / "mix-d768-l12-v3-decay100m" / "step_268556"


# a real checkpoint (d768, V 32768; skipped without it): score= over 300 positions == ref_logprobs on the same
# decoder's logits (check=), plain RoPE and YaRN
@pytest.mark.real_checkpoint
@pytest.mark.parametrize("rope", ["plain", "yarn"])
def test_score_real(exe, tmp_path, rope):
    if not REAL.exists():
        pytest.skip(f"no checkpoint {REAL}")
    toks = [0] + [(i * 7919 + 13) % 32000 + 1 for i in range(300)]
    ids, ex = "ids=" + ",".join(map(str, toks)), ["tmax=2048", f"rope={rope}"]
    run([str(exe), str(REAL), ids, f"check={tmp_path / 'c'}", *ex], env={"TERN_DEVICE": "gpu"})
    run([str(exe), str(REAL), ids, f"score={tmp_path / 's'}", *ex], env={"TERN_DEVICE": "gpu"})
    want_lp, want_li = ref_logprobs(np.load(tmp_path / "c_dec.npy"), toks)
    assert np.array_equal(np.load(tmp_path / "s_int.npy"), want_li)
    assert np.array_equal(np.load(tmp_path / "s.npy"), want_lp)


KCHECK = ROOT / "tests" / "hybrid_decode_kernels_check.tern"
KCHECK_OUT = "lin true true true true\ncube true true true true\nsample 80 true\nsample32k true\n"
KENV = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}


# the decoder's kernels on shapes the small models don't reach (long rows, a large F), the GPU sampler on ties
def test_decode_kernels_simulated():
    assert run(["uv", "run", "python", "-m", "tern", str(KCHECK)], KENV) == KCHECK_OUT


def test_decode_kernels_compiled(tmp_path):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    exe = tmp_path / "kcheck"
    run(["uv", "run", "python", "-m", "tern.compiler", str(KCHECK), "-o", str(exe)], KENV)
    assert run([str(exe)], KENV) == KCHECK_OUT


def ref_tokens(ckpt, n, temp, top_k, seed, rows):
    cfg, par = HD.load_params(str(ckpt))
    return HD.generate(HD.Decoder(cfg, par, rows=rows), [PROMPT[:4]] * rows, n, temp, top_k, seed)


def streamed(cmd, ckpt, dev, n, temp, top_k, seed, rows):
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT[:4])), f"n={n}", f"temp={temp}", f"topk={top_k}",
               f"seed={seed}", f"rows={rows}", "stream=1", "stop=-1"], env={"TERN_DEVICE": dev})
    return [int(ln.split()[1]) for ln in out.splitlines() if ln.startswith("t ")]


def test_sampler(ckpt, exe):
    # 12 new tokens fill the context (4 + 12 = T): the last one is drawn from the last position's logits
    tq = HD.q16("4.0")
    assert tq == 262144 and HD.q16("1.5") == 98304 and HD.q16("0.8") == 52429 and HD.q16(".05") == 3277
    ref = ref_tokens(ckpt, 12, tq, 5, 11, 3)
    assert len(set(ref[0])) > 3 and ref[0] != ref[1]
    greedy = ref_tokens(ckpt, 12, 0, 0, 0, 1)
    assert greedy[0] == ref_tokens(ckpt, 12, 0, 7, 99, 1)[0]
    for dev in ("cpu", "gpu"):             # gpu: the sampler on the GPU (dn_sample), several steps per batch
        assert streamed([str(exe)], ckpt, dev, 12, "4.0", 5, 11, 3) == ref[0], dev
        assert streamed([str(exe)], ckpt, dev, 12, "0", 0, 0, 1) == greedy[0], dev
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    assert streamed(interp, ckpt, "cpu", 12, "4.0", 5, 11, 3) == ref[0]
    assert streamed(interp, ckpt, "gpu", 12, "4.0", 5, 11, 3) == ref[0]


def test_chat_backends(ckpt, exe):
    from chat.engine import HybridBackend, HybridRefBackend, open_backend
    from chat.sampling import Params
    assert isinstance(open_backend("ref", ckpt), HybridRefBackend)
    p = Params(max_new=8, temp=4.0, top_k=10, seed=5, stop=())
    toks = lambda b: [e["id"] for e in b.generate(PROMPT[:6], p) if e["type"] == "token"]  # noqa: E731
    ref = toks(HybridRefBackend(ckpt))
    assert ref and toks(HybridBackend(ckpt, compiled=True, binary=exe)) == ref


def test_inspector_trace(ckpt):
    """The chat inspector's trace of a hybrid checkpoint (the training forward with its tape) has the decoder's
    logits, position by position, and its architecture lists every matrix."""
    from lens import inspector as I
    from chat.engine import HybridRefBackend
    b = HybridRefBackend(ckpt)
    tr = I.trace(b, PROMPT)
    dec = HD.Decoder(b.cfg, b.par)
    want = np.stack([dec.step([t])[0] for t in PROMPT])
    assert np.array_equal(np.rint(tr.logits * 65536).astype(np.int64), want)
    assert np.array_equal(tr.lens[-1], tr.logits)
    assert all(np.allclose(a.sum(-1), 1, atol=1e-3) for a in tr.attn)
    arch = I.architecture(b)
    names = {t["name"] for L in arch["layers"] for blk in L["blocks"] for t in blk["tensors"]}
    assert {n for n, _, _ in IH.mat_names(b.cfg) if n != "E"} <= names


# ---------------------------------------------------------------- quantized queries, the batched prefill

def test_reference_trit_queries(ckpt):
    """qlevels=L (tern/intref_hybrid.py q_quant: q after RoPE quantized per head vector as K is with KVQ = L): the
    decoder's scores s_q s_j (n_q . n_j) give the training forward's logits with q_quant's q, position by position;
    the default (0) is the model as trained; the reference prefill (chunks of rows at once) == step by step."""
    cfg, par = HD.load_params(str(ckpt))
    plain = HD.train_logits(cfg, par, PROMPT)
    for ql in (1, 4):
        full = HD.train_logits(cfg, par, PROMPT, qlevels=ql)
        assert not np.array_equal(full, plain)
        dec = HD.Decoder(cfg, par, rows=2, qlevels=ql)
        rows = np.stack([dec.step([t, t]) for t in PROMPT])
        assert np.array_equal(rows[:, 0], full) and np.array_equal(rows[:, 1], full)
        for chunk in (1, 5, 16):
            d2 = HD.Decoder(cfg, par, rows=2, qlevels=ql)
            assert np.array_equal(d2.prefill([[t, t] for t in PROMPT], chunk), rows[-1])
            for a, b in ((d2.KT, dec.KT), (d2.VT, dec.VT), (d2.KS, dec.KS), (d2.VS, dec.VS)):
                assert np.array_equal(a, b)


def ref_full(ckpt, toks, tmax, rows, ql):
    """The reference decoder after toks (step by step): (row 0's logits per position, the last logits, the decoder)."""
    key = ("full", str(ckpt), tuple(toks), tmax, rows, ql)
    if key not in _ref_cache:
        cfg, par = HD.load_params(str(ckpt))
        dec = HD.Decoder(cfg, par, rows=rows, tmax=tmax, qlevels=ql)
        lg = [dec.step([t] * rows) for t in toks]
        _ref_cache[key] = (np.stack([x[0] for x in lg]), lg[-1], dec)
    return _ref_cache[key]


# quantized queries (qlevels=4: two trits, 1: ternary) compiled: the CPU's tensor code, the matrix-vector step and the
# GPU step (33 rows) with pf_* attention; past the split threshold (1100 positions) on the GPU
@pytest.mark.parametrize("dev,rows,ql,n", [("cpu", 1, 4, 40), ("gpu", 1, 4, 40), ("gpu", 6, 1, 40), ("gpu", 33, 4, 40),
                                          ("gpu", 1, 4, 1100), ("gpu", 33, 1, 1100)])
def test_trit_queries(exe, ckpt, tmp_path, dev, rows, ql, n):
    toks = LONG[:n]
    tmax = 64 if n <= 64 else 1200
    got = dec_logits([str(exe)], ckpt, tmp_path, dev, toks, [f"tmax={tmax}", f"rows={rows}", f"qlevels={ql}"])
    assert np.array_equal(got, ref_full(ckpt, toks, tmax, rows, ql)[0])


def dump_matches(cmd, ckpt, tmp_path, toks, tmax, rows, ql, extra):
    """Feed toks (dump=): the last logits and the whole cache == the reference decoder's after them."""
    pre = tmp_path / "dump"
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, toks)), f"tmax={tmax}", f"rows={rows}", f"qlevels={ql}",
               f"dump={pre}", *extra], env={"TERN_DEVICE": "gpu"})
    assert f"dump {len(toks)} positions" in out, out
    _, last, dec = ref_full(ckpt, toks, tmax, rows, ql)
    assert np.array_equal(np.load(f"{pre}_last.npy"), last)
    n, D = len(toks), dec.cfg.D
    for l in range(dec.cfg.NL):
        for part, T_, S_ in (("k", dec.KT, dec.KS), ("v", dec.VT, dec.VS)):
            w = np.load(f"{pre}_{part}w{l}.npy")       # the cache as words: little-endian bytes the levels
            lev = w.view(np.int8).reshape(n, rows, D) if w.size else np.load(f"{pre}_{part}c{l}.npy")
            assert np.array_equal(lev, T_[l, :n].reshape(n, rows, D)), (part, l)
            assert np.array_equal(np.load(f"{pre}_{part}s{l}.npy"), S_[l, :n]), (part, l)


# the batched prefill (chunks of prefill=N positions through the trainer's GEMMs and pf_*): the last logits and the
# cache == step by step (the reference), int32 q and two-trit q, the score kernels (pf_sct, pf_sc: qk=alu, pf_scm: qk=mma);
# 1 and 6 rows (the matrix-vector step after it), 33 rows past 1024 positions (the GPU step with words); prefill=0
# (step by step)
@pytest.mark.parametrize("n,rows,ql,extra", [(40, 1, 0, ["prefill=16"]), (40, 6, 4, ["prefill=7"]),
                                             (40, 1, 4, ["prefill=0"]), (300, 1, 4, ["prefill=64", "qk=alu"]),
                                             (1100, 1, 0, []), (1100, 1, 4, ["prefill=100"]),
                                             (1100, 33, 0, ["prefill=64"]), (300, 1, 0, ["prefill=64", "qk=mma"]),
                                             (1100, 1, 4, ["qk=mma"]), (1100, 6, 1, ["prefill=50", "qk=mma"])])
def test_batched_prefill(exe, ckpt, tmp_path, n, rows, ql, extra):
    toks = LONG[:n]
    dump_matches([str(exe)], ckpt, tmp_path, toks, 64 if n <= 64 else 1200, rows, ql, extra)


def test_batched_prefill_interpreter(ckpt, tmp_path, request):
    """The pf_* kernels in the interpreter's simulation (races, barriers, the matrix units' exactness): 2 rows, chunks
    of 8 (and 4), int32 and two-trit q, each score kernel (pf_scm from 8 positions)."""
    if request.node.callspec.id != "kvq4":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    for ql, qk in ((0, "alu"), (4, "packed"), (0, "mma"), (4, "mma")):
        dump_matches(interp, ckpt, tmp_path, PROMPT, 16, 2, ql, ["prefill=8", f"qk={qk}"])


# the recomputed attention (attn=recompute: pf_rcs / pf_rcv, the scores never stored; docs/integer_hybrid.md
# "Recomputed attention"): the last logits and the whole cache == step by step (the reference), int32 and quantized q,
# 1 / 6 / 33 rows, chunks below 8 positions (the stored path) mixed in, past the split threshold and several key chunks
# (1100 positions), pf_rcv's elements in blocks (rcw=8: two blocks of DH 16)
@pytest.mark.parametrize("n,rows,ql,extra", [(40, 1, 0, ["prefill=16"]), (40, 6, 4, ["prefill=9"]),
                                             (300, 1, 4, ["prefill=64"]), (300, 1, 0, ["rcw=8"]),
                                             (1100, 1, 0, []), (1100, 1, 4, ["prefill=100"]),
                                             (1100, 33, 0, ["prefill=64"]), (1100, 6, 1, ["prefill=50", "rcw=8"])])
def test_recomputed_prefill(exe, ckpt, tmp_path, n, rows, ql, extra):
    toks = LONG[:n]
    dump_matches([str(exe)], ckpt, tmp_path, toks, 64 if n <= 64 else 1200, rows, ql, ["attn=recompute", *extra])


def test_recomputed_prefill_interpreter(ckpt, tmp_path, request):
    """pf_rcs / pf_rcv in the interpreter's simulation (races, barriers, the matrix units' exactness): 2 rows, a chunk
    of 8 then 4 (the stored path), int32 and two-trit q, one and two element blocks; 270 positions (two key chunks)."""
    if request.node.callspec.id != "kvq4":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    for ql, cw in ((0, 16), (4, 8)):
        dump_matches(interp, ckpt, tmp_path, PROMPT, 16, 2, ql, ["prefill=8", "attn=recompute", f"rcw={cw}"])
    # two key chunks (270 positions: chunks of 200 and 70)
    dump_matches(interp, ckpt, tmp_path, LONG[:270], 300, 1, 0, ["prefill=200", "attn=recompute"])


# The packed cache (kvpack=1, the default on the GPU: 4-bit levels, 8 per int32 word) == the words of 4 int8 levels
# (kvpack=0) == the reference: every position's logits (the matrix-vector step's dn_attn and, past split / 1024,
# attn_split; 33 rows the GPU step's attn_split), the batched prefill's last logits and whole cache (pf_rope, the score
# kernels, pf_pv / the recomputed attention read the packed words), and the sampled tokens
@pytest.mark.parametrize("rows,n,extra", [(1, 40, []), (6, 40, ["split=8"]), (1, 1100, []), (33, 1100, []),
                                          (1, 40, ["qlevels=4"])])
def test_packed_cache(exe, ckpt, tmp_path, rows, n, extra):
    toks = LONG[:n]
    tmax = 64 if n <= 64 else 1200
    ql = int(extra[0].split("=")[1]) if extra and extra[0].startswith("qlevels") else 0
    want = ref_full(ckpt, toks, tmax, rows, ql)[0]
    for kp in ("1", "0"):
        got = dec_logits([str(exe)], ckpt, tmp_path, "gpu", toks, [f"tmax={tmax}", f"rows={rows}", f"kvpack={kp}",
                                                                   *extra])
        assert np.array_equal(got, want), kp


@pytest.mark.parametrize("n,rows,ql,extra", [(40, 1, 0, ["prefill=16", "attn=stored", "qk=alu"]),
                                             (40, 6, 4, ["prefill=9", "attn=stored", "qk=packed"]),
                                             (300, 1, 0, ["prefill=64", "attn=stored", "qk=mma"]),
                                             (300, 1, 4, ["prefill=64"]), (1100, 6, 1, ["prefill=50", "rcw=8"])])
def test_packed_cache_prefill(exe, ckpt, tmp_path, n, rows, ql, extra):
    toks = LONG[:n]
    for kp in ("1", "0"):
        dump_matches([str(exe)], ckpt, tmp_path, toks, 64 if n <= 64 else 1200, rows, ql, [f"kvpack={kp}", *extra])


def test_packed_cache_sampler(ckpt, exe):
    ref = ref_tokens(ckpt, 12, HD.q16("4.0"), 5, 11, 3)
    for kp in ("1", "0"):
        out = run([str(exe), str(ckpt), "ids=" + ",".join(map(str, PROMPT[:4])), "n=12", "temp=4.0", "topk=5", "seed=11",
                   "rows=3", "stop=-1", "out=ids", f"kvpack={kp}"], env={"TERN_DEVICE": "gpu"})
        got = [[int(x) for x in ln.split()[1].split(",")] for ln in out.splitlines() if ln.startswith("[")]
        assert got == ref, kp


# the fused norms / quantization of the matrix-vector step (fuse=: bits 1 qkv, 2 o, 4 xy; dn_nlin) == the reference,
# 1 row and groups of 4 rows (6 = 4 + 2), in the dn_attn and the attn_split ranges
@pytest.mark.parametrize("fuse", ["0", "1", "2", "4", "7"])
@pytest.mark.parametrize("rows,extra", [(1, []), (6, ["split=8"])])
def test_fused_step(exe, ckpt, tmp_path, fuse, rows, extra):
    toks = LONG[:40]
    got = dec_logits([str(exe)], ckpt, tmp_path, "gpu", toks, ["tmax=64", f"rows={rows}", f"fuse={fuse}", *extra])
    assert np.array_equal(got, ref_full(ckpt, toks, 64, rows, 0)[0])


def test_packed_fused_interpreter(ckpt, tmp_path, request):
    """The packed cache and dn_nlin in the interpreter's simulation of the kernels (races, divergent barriers): every
    fusion, the unpacked words, dn_attn and attn_split (split=8), 1 and 5 rows."""
    if request.node.callspec.id != "kvq4":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    toks = LONG[:12]
    for rows, extra in ((1, ["fuse=7"]), (5, ["fuse=7", "split=8"]), (1, ["kvpack=0", "fuse=0"])):
        got = dec_logits(interp, ckpt, tmp_path, "gpu", toks, ["tmax=16", f"rows={rows}", *extra])
        assert np.array_equal(got, ref_full(ckpt, toks, 16, rows, 0)[0]), extra


def test_unpacked_odd_words(exe, tmp_path):
    """A head dim of 12 (3 words of 4 levels: not packed, and attn_split's dn_apv takes the last word alone) on the GPU,
    dn_attn and attn_split (split=8), 1 and 5 rows, compiled and in the interpreter: == the reference decoder."""
    (tmp_path / "odd").mkdir()
    ck = make_ckpt(tmp_path / "odd", [70, 24, 2, 2, 6, 4, 1, 16])
    toks = LONG[:30]
    cfg, par = HD.load_params(str(ck))
    dec = HD.Decoder(cfg, par, rows=1, tmax=32)
    want = np.stack([dec.step([t])[0] for t in toks])
    for extra in ([], ["split=8"], ["split=8", "rows=5"]):
        got = dec_logits([str(exe)], ck, tmp_path, "gpu", toks, ["tmax=32", *extra])
        assert np.array_equal(got, want), extra
    # the kernels' simulation (races, shuffles over inactive lanes)
    got = dec_logits(["uv", "run", "python", "-m", "tern", str(PROG)], ck, tmp_path, "gpu", toks[:12],
                     ["tmax=32", "split=8"])
    assert np.array_equal(got, want[:12])


# attn=fast (the default batched prefill: the scores computed once and kept as int32, per head class; examples/
# hybrid_int_kernels.tern ps_*): the last logits and the whole cache == step by step (the reference); several key
# chunks (1100 positions), 1 / 6 / 33 rows, int32, two-trit and ternary q, chunks below 8 positions (the stored
# path) mixed in, the buffers' cap (fast_mb=1: the chunk halved to 8 positions, one head per pass)
@pytest.mark.parametrize("n,rows,ql,extra", [(40, 1, 0, ["prefill=16"]), (40, 6, 4, ["prefill=9"]),
                                             (300, 1, 4, ["prefill=64"]), (1100, 1, 0, ["prefill=256"]),
                                             (1100, 1, 4, ["prefill=100"]), (1100, 33, 0, ["prefill=64"]),
                                             (1100, 1, 0, ["fast_mb=1"]), (1100, 6, 1, ["prefill=50"])])
def test_fast_prefill(exe, ckpt, tmp_path, n, rows, ql, extra):
    toks = LONG[:n]
    dump_matches([str(exe)], ckpt, tmp_path, toks, 64 if n <= 64 else 1200, rows, ql, ["attn=fast", *extra])


def test_fast_prefill_interpreter(ckpt, tmp_path, request):
    """ps_qk / ps_st / ps_pv / ps_out in the interpreter's simulation (races, barriers, the matrix units' exactness
    bound, the flush interval): 2 rows, a chunk of 8 then 4 (the stored path), int32 and two-trit q; 270 positions
    (two key chunks)."""
    if request.node.callspec.id != "kvq4":
        pytest.skip("interpreted on the kvq4 checkpoint only")
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    for ql in (0, 4):
        dump_matches(interp, ckpt, tmp_path, PROMPT, 16, 2, ql, ["prefill=8", "attn=fast"])
    dump_matches(interp, ckpt, tmp_path, LONG[:270], 300, 1, 0, ["prefill=200", "attn=fast"])


def test_iexp_prefix_max():
    """ps_st's d0 (examples/hybrid_int_kernels.tern iexp_pm): max(iexp(d), iexp(-L ceil(-d / L))) is iexp's prefix
    maximum max_{d' <= d} iexp(d') on every d in -1862466..0 (iexp itself dips just past each multiple of L = 45426),
    so every key below d0 has p = 0."""
    from tern import intref as R
    L = 45426
    d = np.arange(-1862466, 1, dtype=np.int64)
    e = R.iexp(d)
    assert (np.diff(e) < 0).any()
    assert np.array_equal(np.maximum(e, R.iexp(-L * ((-d + L - 1) // L))), np.maximum.accumulate(e))


def gen_ids(cmd, env):
    """The `[0] id,...` line of hybrid_int_gen out=ids."""
    return [ln for ln in run(cmd, env).splitlines() if ln.startswith("[0]")]


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_kv_reload(ckpt, exe, tmp_path, dev):
    """kv_save after a document, then kv_load and its continuation (hybrid_int_gen; examples/hybrid_int_decode.tern
    save_cache / load_cache): the same tokens as one run on the whole text, greedy and sampled (on the GPU the batched
    prefill after the reload), and a decoder of other options refuses the cache."""
    doc, cont = LONG[:300], LONG[300:340]
    env = {"TERN_DEVICE": dev}
    pre = tmp_path / f"kv_{dev}"
    for samp in (["temp=0"], ["temp=2.0", "topk=7", "seed=5"]):
        base = [str(exe), str(ckpt), "tmax=420", "n=24", "out=ids", "stop=-1", *samp]
        want = gen_ids([*base, "ids=" + ",".join(map(str, doc + cont))], env)
        assert want and len(want[0].split(",")) == 24
        run([*base, "ids=" + ",".join(map(str, doc)), f"kv_save={pre}"], env)
        assert np.array_equal(np.load(f"{pre}_ids.npy"), doc)
        assert gen_ids([*base, "ids=" + ",".join(map(str, cont)), f"kv_load={pre}"], env) == want
    r = subprocess.run([str(exe), str(ckpt), "tmax=420", "n=4", "pbits=16", "ids=1,2", f"kv_load={pre}"],
                       capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, **env))
    assert r.returncode != 0 and "pbits" in r.stderr, r.stderr[-500:]


def test_chat_kv_cache(ckpt, exe, tmp_path, monkeypatch):
    """chat/engine.py HybridBackend, one process per reply (TERN_HYBRID_SERVE=0), with TERN_HYBRID_KVCACHE: a turn
    saves its prompt's cache, the next turn (the same prompt extended) loads it and feeds only the rest; the tokens
    are those of no cache."""
    from chat.engine import HybridBackend
    from chat.sampling import Params
    monkeypatch.setenv("TERN_HYBRID_SERVE", "0")
    p = Params(max_new=8, temp=2.0, top_k=7, seed=5, stop=())
    b = HybridBackend(ckpt, compiled=True, binary=exe)
    toks = lambda pr: [e["id"] for e in b.generate(pr, p) if e["type"] == "token"]  # noqa: E731
    first, second = LONG[:8], LONG[:8] + [3, 1, 4]          # (the context: T = 16)
    want = [toks(first), toks(second)]
    monkeypatch.setenv("TERN_HYBRID_KVCACHE", str(tmp_path / "kv"))
    monkeypatch.setenv("TERN_HYBRID_KVCACHE_MIN", "6")
    b = HybridBackend(ckpt, compiled=True, binary=exe)
    assert not b.serves
    assert toks(first) == want[0]
    assert len(list((tmp_path / "kv").glob("*/*_ids.npy"))) == 1
    fed, kv = b._kv_cache(second)
    assert fed == second[8:] and kv[0].startswith("kv_load=")
    assert toks(second) == want[1]


def one_shot(ckpt, exe, monkeypatch, extra=""):
    """HybridBackend with one process per reply: the reference the persistent decoder must equal."""
    from chat.engine import HybridBackend
    monkeypatch.setenv("TERN_HYBRID_SERVE", "0")
    monkeypatch.setenv("TERN_HYBRID_ARGS", extra)
    b = HybridBackend(ckpt, compiled=True, binary=exe)
    monkeypatch.delenv("TERN_HYBRID_SERVE")
    assert not b.serves
    return b


def turn(b, prompt, p, **kw):
    """(the tokens, the prefill event) of one generate."""
    evs = list(b.generate(prompt, p, **kw))
    return [e["id"] for e in evs if e["type"] == "token"], next(e for e in evs if e["type"] == "prefill")


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_chat_kv_server(ckpt, exe, monkeypatch, dev):
    """The persistent decoder (hybrid_int_gen serve=1, chat/engine.py HybridServer): a conversation's turns feed only
    what follows the cached prefix, and every turn's tokens equal one run on its whole prompt, greedy and sampled:
    the next turn after the reply, a regenerated turn (the same prompt), an edited early turn (the cache rolled
    back), a reply cut short (the generator closed: cancelled, the cache still in step), a stop token."""
    from chat.engine import HybridBackend
    from chat.sampling import Params
    monkeypatch.setenv("TERN_DEVICE", dev)
    ref = one_shot(ckpt, exe, monkeypatch, "tmax=96")
    b = HybridBackend(ckpt, compiled=True, binary=exe)
    assert b.serves and b.info["max_len"] == 96
    for p in (Params(max_new=9, temp=0.0, top_k=0, seed=1, stop=()),
              Params(max_new=9, temp=2.0, top_k=7, seed=5, stop=())):
        if b.server is not None:                             # (a new conversation)
            b.server.reset()
        convo = LONG[:20]
        got, pre = turn(b, convo, p)
        assert got == turn(ref, convo, p)[0] and pre["fed"] == 20 and pre["cached"] == 0
        for new in ([3, 1, 4], [1, 5, 9, 2, 6]):            # the next turns: the reply, then the new message
            convo = convo + got + new
            got, pre = turn(b, convo, p)
            assert got == turn(ref, convo, p)[0], (dev, p.temp, len(convo))
            assert pre["fed"] == len(new) + 1                # (the reply's last token was never fed)
        again, pre = turn(b, convo, p)                       # regenerated: only the last token fed again
        assert again == got and pre["fed"] == 1
        edited = convo[:7] + [2, 2, 2]                       # an early turn edited: back to the common prefix
        got, pre = turn(b, edited, p)
        assert got == turn(ref, edited, p)[0] and pre["fed"] == 3 and pre["cached"] == 7
    # closed after two tokens (a stop string in the server): cancelled, then the next turn is still exact
    p = Params(max_new=12, temp=2.0, top_k=7, seed=3, stop=())
    gen = b.generate(LONG[:30], p)
    first = []
    for e in gen:
        if e["type"] == "token":
            first.append(e["id"])
            if len(first) == 2:
                break
    gen.close()
    assert len(first) == 2 and len(b.server.ids) >= 31
    nxt = LONG[:30] + first + [7, 7]
    got, pre = turn(b, nxt, p)
    assert got == turn(ref, nxt, p)[0] and pre["cached"] >= 32
    # a stop token: the reply ends there, the next turn feeds after the reply
    stop = Params(max_new=12, temp=2.0, top_k=7, seed=3, stop=(got[3],))
    got2, _ = turn(b, nxt, stop)
    assert got2 == turn(ref, nxt, stop)[0] == got[:got.index(got[3])]
    assert b.server.ids == nxt + got2
    b.close()


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_chat_kv_server_disk(ckpt, exe, monkeypatch, tmp_path, dev):
    """TERN_HYBRID_KVCACHE with the persistent decoder: switching to another conversation saves the first one's cache
    (after its reply), coming back loads it (only the new tokens fed), a restarted server (a new backend) loads it
    too, one file per conversation (a save supersedes the saves it extends), the LRU cap; the tokens equal one run
    on the whole prompt."""
    from chat.engine import HybridBackend, KVDisk
    from chat.sampling import Params
    monkeypatch.setenv("TERN_DEVICE", dev)
    ref = one_shot(ckpt, exe, monkeypatch, "tmax=96")
    kv = tmp_path / "kv"
    monkeypatch.setenv("TERN_HYBRID_KVCACHE", str(kv))
    monkeypatch.setenv("TERN_HYBRID_KVCACHE_MIN", "8")
    b = HybridBackend(ckpt, compiled=True, binary=exe)
    p = Params(max_new=6, temp=2.0, top_k=7, seed=5, stop=())
    a = LONG[:24]
    ga, _ = turn(b, a, p)
    a2 = a + ga + [4, 4]
    ga2, _ = turn(b, a2, p)
    assert not list(kv.glob("*/*_ids.npy"))                  # nothing saved while the conversation goes on
    other = LONG[500:530]
    go, pre = turn(b, other, p)                              # the switch saves a's cache (prompt and reply)
    assert go == turn(ref, other, p)[0] and pre["cached"] == 0
    saved = [np.load(f) for f in kv.glob("*/*_ids.npy")]
    assert len(saved) == 1 and list(saved[0]) == (a2 + ga2)[:len(a2) + 5]
    a3 = a2 + ga2 + [6, 1]
    got, pre = turn(b, a3, p)                                # back: loaded from disk, the new tokens fed
    assert got == turn(ref, a3, p)[0] and pre["cached"] == len(a2) + 5 and pre["fed"] == 3
    b.close()                                                # (the chat server's exit: a's cache saved again)
    files = list(kv.glob("*/*_ids.npy"))
    assert sorted(len(np.load(f)) for f in files) == [len(other) + 5, len(a3) + 5]   # a's older save superseded
    b2 = HybridBackend(ckpt, compiled=True, binary=exe)      # a restarted server
    a4 = a3 + got + [2]
    got4, pre = turn(b2, a4, p)
    assert got4 == turn(ref, a4, p)[0] and pre["fed"] == 2
    b2.close()
    d = KVDisk(kv, files[0].parent.name, max_gb=0)           # over the cap: the least recently used go
    d.tidy(keep=d.entries()[0][0])
    assert len(d.entries()) == 1


def test_chat_kv_server_steer(ckpt, exe, monkeypatch):
    """A steered turn through the persistent decoder: the positions before the steering's start come from the cache,
    the tokens equal one steered run; an unsteered turn after it rolls back to that start."""
    from chat.engine import HybridBackend
    from chat.sampling import Params
    monkeypatch.setenv("TERN_DEVICE", "cpu")
    ref = one_shot(ckpt, exe, monkeypatch, "tmax=64")
    b = HybridBackend(ckpt, compiled=True, binary=exe)
    rng = np.random.default_rng(1)
    steer = ({0: rng.integers(-3000, 3000, b.info["dim"])}, 11)
    p = Params(max_new=6, temp=1.5, top_k=10, seed=5, stop=())
    pr = LONG[:12]
    turn(b, pr, p)
    got, pre = turn(b, pr + [5, 6], p, steer=steer)
    assert got == turn(ref, pr + [5, 6], p, steer=steer)[0] and pre["cached"] == 11
    got, pre = turn(b, pr + [5, 6, 7], p)
    assert got == turn(ref, pr + [5, 6, 7], p)[0] and pre["cached"] == 11
    b.close()


def test_chat_kv_server_interpreter(ckpt, exe, monkeypatch, request):
    """The persistent decoder in the interpreter (HybridBackend compiled=False): the compiled one-shot run's tokens,
    after a reply and after a rollback."""
    if request.node.callspec.id != "kvq4":
        pytest.skip("one checkpoint (the interpreter is slow)")
    from chat.engine import HybridBackend
    from chat.sampling import Params
    monkeypatch.setenv("TERN_DEVICE", "cpu")
    ref = one_shot(ckpt, exe, monkeypatch, "tmax=48")
    b = HybridBackend(ckpt, compiled=False)
    p = Params(max_new=5, temp=2.0, top_k=7, seed=5, stop=())
    convo = LONG[:10]
    got, _ = turn(b, convo, p)
    assert got == turn(ref, convo, p)[0]
    convo = convo + got + [3, 1]
    got, pre = turn(b, convo, p)
    assert got == turn(ref, convo, p)[0] and pre["fed"] == 3
    got, pre = turn(b, LONG[:6] + [2], p)
    assert got == turn(ref, LONG[:6] + [2], p)[0] and pre["cached"] == 6
    b.close()
