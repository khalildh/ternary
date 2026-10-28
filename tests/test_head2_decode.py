"""The two-level output head at generation (examples/hybrid_int_decode.tern sample2 / greedy2 / full_dist, the fused
gpu kernel dn_head2 in examples/hybrid_int_kernels.tern, hybrid_int_gen.tern) against its spec tern/intref_head2.py
through tern/intref_hybrid_decode.py: the decoder's group scores are the training forward's, the full distribution
(dist=) equals the spec's, the certified greedy token is its argmax, and sampled tokens (temperature and top-k per
level) are the spec's, in the interpreter (tensor code; the simulated kernels) and compiled (CPU; the GPU's
matrix-vector path with dn_head2, one dispatch for both levels, and the GEMM path from 33 rows)."""

import os
import subprocess

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
on_metal = target.METAL
needs_metal = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7]
INTERP = ["uv", "run", "python", "-m", "tern", str(PROG)]


@pytest.fixture(scope="module", params=[(256, 16), (2048, 4), (1024, 512)], ids=["v256g16", "s512", "g512"])
def ckpt(tmp_path_factory, request):
    """A two-level checkpoint (RUN/cfg.npy with NG, RUN/step_00001 with grp.npy and groups.npy) of a random model; the
    group scorer random (not E's mean rows) so that the search has groups to skip and to score. Groups of 16 / 512 (more
    than a threadgroup's 256 threads) / 2 tokens with 512 groups."""
    run = tmp_path_factory.mktemp("h2")
    V, NG = request.param
    cfgv = [V, 32, 2, 2, 6, 1, 1, 16, 127, 0, 32, NG]
    D, NL, F = 32, 2, 6
    rng = np.random.default_rng(V + NG)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    par["grp"] = rng.integers(-32512, 32513, (NG, D))
    par["grp.e"] = par["E.e"][:NG] * 2
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    np.save(d / "groups.npy", groups)
    return d


def run(cmd, env=None, t=900):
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


def ref_last(ckpt):
    """The spec decoder after the prompt: (logits (V,), group scores (NG,)) of the last position."""
    cfg, par = HD.load_params(str(ckpt))
    dec = HD.Decoder(cfg, par, rows=1)
    for t in PROMPT:
        lg = dec.step([t])
    return cfg, lg[0], dec.gl[0]


def test_reference_decoder_group_scores(ckpt):
    """The spec decoder's group scores at every position are the training forward's (Trainer.forward gl)."""
    cfg, par = HD.load_params(str(ckpt))
    groups = HD.load_groups(str(ckpt))
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(PROMPT), cfg.CQ, D0=cfg.D0, NG=cfg.NG)
    f = IH.Trainer(c, par, groups=groups).forward(np.asarray(PROMPT), np.zeros(len(PROMPT), np.int64))
    dec = HD.Decoder(cfg, par, rows=1)
    for t, tok in enumerate(PROMPT):
        lg = dec.step([tok])
        assert np.array_equal(lg[0], f["logits"][t]) and np.array_equal(dec.gl[0], f["gl"][t])
    _, _, members = H2.check_groups(groups, cfg.V)
    tok, p, n = H2.greedy(dec.gl[0], lambda g: lg[0][members[g]], members)
    full = H2.full_dist(dec.gl, lg, groups)[0]
    assert tok == int(np.flatnonzero(full == full.max()).min()) and n < cfg.NG


def check_dist(cmd, ckpt, tmp_path, dev, rows):
    cfg, lg, gl = ref_last(ckpt)
    groups = HD.load_groups(str(ckpt))
    _, _, members = H2.check_groups(groups, cfg.V)
    want = H2.full_dist(gl[None], lg[None], groups)[0]
    tok, p, n = H2.greedy(gl, lambda g: lg[members[g]], members)
    pre = tmp_path / f"dist_{dev}_{rows}"
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT)), f"dist={pre}", f"rows={rows}"], {"TERN_DEVICE": dev})
    got = np.load(f"{pre}.npy")
    assert got.shape == (rows, cfg.V) and all(np.array_equal(r, want) for r in got)
    assert out.split("groups scored) ")[1].split() == [f"{tok}:{p}:{n}"] * rows, out


def ref_tokens(ckpt, n, temp, top_k, seed, rows):
    cfg, par = HD.load_params(str(ckpt))
    dec = HD.Decoder(cfg, par, rows=rows)
    return HD.generate(dec, [PROMPT[:4]] * rows, n, temp, top_k, seed, groups=HD.load_groups(str(ckpt)))


def gen_ids(cmd, ckpt, dev, n, temp, top_k, seed, rows):
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT[:4])), f"n={n}", f"temp={temp}", f"topk={top_k}",
               f"seed={seed}", f"rows={rows}", "out=ids", "stop=-1"], {"TERN_DEVICE": dev})
    return [[int(x) for x in ln.split()[1].split(",")] for ln in out.splitlines() if ln.startswith("[")]


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_interpreter(ckpt, tmp_path, dev):
    """The tensor code, and the simulated kernels (dn_head2 checked for races and divergent barriers)."""
    check_dist(INTERP, ckpt, tmp_path, dev, 1)
    tq = HD.q16("2.0")
    assert gen_ids(INTERP, ckpt, dev, 6, "2.0", 5, 11, 2) == ref_tokens(ckpt, 6, tq, 5, 11, 2)
    assert gen_ids(INTERP, ckpt, dev, 6, "0", 0, 0, 1) == ref_tokens(ckpt, 6, 0, 0, 0, 1)


@needs_metal
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("gpu", 1), ("gpu", 3), ("gpu", 33)])
def test_compiled(exe, ckpt, tmp_path, dev, rows):
    """CPU; the GPU's matrix-vector path (dn_head2, several steps per batch) at 1 and 3 rows; the GEMM path at 33."""
    check_dist([str(exe)], ckpt, tmp_path, dev, rows)
    for temp, k, seed in (("2.0", 5, 11), ("1.0", 0, 3), ("0", 0, 0)):
        want = ref_tokens(ckpt, 12, HD.q16(temp), k, seed, rows)
        assert gen_ids([str(exe)], ckpt, dev, 12, temp, k, seed, rows) == want, (temp, k)
    if rows == 1:
        want = ref_tokens(ckpt, 12, HD.q16("2.0"), 5, 11, 1)
        assert len(set(want[0])) > 2


@needs_metal
@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_score(exe, ckpt, tmp_path, dev):
    """score= of a two-level model: log p(group) + log p(token | group) per position, from the integer scores."""
    pre = tmp_path / f"score_{dev}"
    run([str(exe), str(ckpt), "ids=" + ",".join(map(str, PROMPT)), f"score={pre}"], {"TERN_DEVICE": dev})
    got = np.load(f"{pre}.npy")
    cfg, par = HD.load_params(str(ckpt))
    groups = HD.load_groups(str(ckpt))
    dec = HD.Decoder(cfg, par, rows=1)
    for t in range(len(PROMPT) - 1):
        lg = dec.step([PROMPT[t]])[0].astype(float) / 65536
        gl = dec.gl[0].astype(float) / 65536
        y = PROMPT[t + 1]
        g = groups[y]
        m = groups == g
        lp = gl[g] - gl.max() - np.log(np.exp(gl - gl.max()).sum())
        lp += lg[y] - lg[m].max() - np.log(np.exp(lg[m] - lg[m].max()).sum())
        assert abs(got[t] - lp) < 1e-9, t


@needs_metal
@pytest.mark.parametrize("pbits", [15, 20])
def test_scan(exe, ckpt, tmp_path, pbits):
    """scan= (examples/hybrid_int_decode.tern scan, scripts/research/ctx256k_gpu.py): a window through the batched
    prefill's chunks (recomputed attention, the last rows in chunks of stored scores with pf_stat), the trainer's
    gathered two-level loss per position == loss2 of the spec decoder's logits step by step, the certified greedy
    tokens at the last k positions == H2.greedy's; the rounding statistics' rows on every (global) head."""
    toks = [(i * 37 + 11) % 256 for i in range(41)]
    cfg, par = HD.load_params(str(ckpt))
    groups = HD.load_groups(str(ckpt))
    _, _, members = H2.check_groups(groups, cfg.V)
    dec = HD.Decoder(cfg, par, rows=1, tmax=48, pbits=pbits)
    want, greedy = [], []
    for t in range(40):
        lg = dec.step([toks[t]])
        want.append(H2.loss2(lg, dec.gl, [toks[t + 1]], groups)[0][0])
        if t >= 37:
            greedy.append(H2.greedy(dec.gl[0], lambda g: lg[0][members[g]], members)[0])
    pre = tmp_path / f"scan{pbits}"
    out = run([str(exe), str(ckpt), "ids=" + ",".join(map(str, toks)), f"scan={pre}", "tmax=48", "prefill=8",
               "greedy=3", "stats=11", f"pbits={pbits}"], {"TERN_DEVICE": "gpu"})
    assert out.startswith("scan 40 positions"), out
    assert np.array_equal(np.load(f"{pre}_loss.npy"), np.array(want, np.int64))
    assert list(np.load(f"{pre}_greedy.npy")) == greedy
    st = np.load(f"{pre}_stats.npy")
    assert st.shape == (cfg.NL * cfg.H, 5) and (st[:, 0] == 11).all()
    assert (st[:, 1:4] >= 0).all() and (st[:, 1:4] < 11).all() and (st[:, 4] <= 11).all()
    if pbits == 20:                                   # the interpreter's simulation of the kernels: the same bits
        run([*INTERP, str(ckpt), "ids=" + ",".join(map(str, toks[:21])), f"scan={pre}_i", "tmax=24", "prefill=8",
             "greedy=3", "stats=9", f"pbits={pbits}"], {"TERN_DEVICE": "gpu"})
        run([str(exe), str(ckpt), "ids=" + ",".join(map(str, toks[:21])), f"scan={pre}_c", "tmax=24", "prefill=8",
             "greedy=3", "stats=9", f"pbits={pbits}"], {"TERN_DEVICE": "gpu"})
        for s in ("loss", "greedy", "stats"):
            assert np.array_equal(np.load(f"{pre}_i_{s}.npy"), np.load(f"{pre}_c_{s}.npy")), s


def test_chat_backend_two_level(ckpt):
    """chat/engine.py HybridRefBackend (the chat's reference, which steered turns run on: lens/steer.py) draws a
    two-level head's tokens as HD.generate does: the group, then the token."""
    from chat.engine import HybridRefBackend
    from chat.sampling import Params
    for temp, top_k, seed in (("2.0", 5, 11), ("0", 0, 0)):
        p = Params(max_new=6, temp=float(temp), top_k=top_k, seed=seed, stop=())
        got = [e["id"] for e in HybridRefBackend(ckpt).generate(PROMPT[:4], p) if e["type"] == "token"]
        assert got == ref_tokens(ckpt, 6, HD.q16(temp), top_k, seed, 1)[0]
