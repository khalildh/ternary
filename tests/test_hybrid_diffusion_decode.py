"""Block-diffusion generation in the integer hybrid's decoder (docs/diffusion.md "The sampler"): the spec
tern/intref_hybrid_decode.py generate_diffusion (blocks over the KV cache) equals an independent generator on BD3-LM's
doubled training window (tern/intref_hybrid.py, the "bd3" mask: no cache, the whole window per step) token for
token, and the tern decoder (examples/hybrid_int_gen.tern diffusion=1) equals the spec: the tensor code in the
interpreter (TERN_DEVICE=cpu) and the gpu kernels in the interpreter's simulation (the batched prefill's pf_* kernels
with the block's bidirectional bound); compiled on the CPU and Metal on Apple Silicon (`exe` skips elsewhere). The
model: a tiny config trained a few steps with mixed=2 (AR and block-diffusion steps) and MASK id 8."""

import os
import subprocess

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
CFG = [70, 32, 2, 2, 6, 4, 2, 16]          # V D NL H F KVQ B T
MASK = 8
PROMPT = [0, 5, 69, 12, 12, 40, 3]


def train_mixed(run, cfgv, steps=4, seed=0):
    """RUN/cfg.npy and RUN/step_NNNNN: a random model trained `steps` steps with mixed=2 (dlen T / 2, dblock 4) on
    random tokens by the spec trainer, saved as examples/hybrid_int_train.tern saves a checkpoint."""
    cfg = IH.Cfg(*cfgv)
    V, D, NL, F, T = cfg.V, cfg.D, cfg.NL, cfg.F, cfg.T
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    dlen = T // 2
    tr = IH.Trainer(cfg, par, seed=seed, steps=steps, warmup=1, mixed=2, mask_id=MASK, dmode="bd3", dlen=dlen,
                    dblock=4, dbatch=cfg.N // (2 * dlen))
    for s in range(steps):
        w = rng.integers(0, V, cfg.N + 1)
        tok, tgt = w[:-1].astype(np.int64), w[1:].astype(np.int64)
        if tr.is_diff(s + 1):
            tok, tgt = tok[:cfg.N // 2], tgt[:cfg.N // 2]
        tr.step(tok, tgt)
    par = tr.params()
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / f"step_{steps:05d}"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


@pytest.fixture(scope="module", params=[4, 1], ids=["kvq4", "kvq1"])
def ckpt(tmp_path_factory, request):
    return train_mixed(tmp_path_factory.mktemp("bd3dec"), CFG[:5] + [request.param] + CFG[6:])


def window_logits(cfg, par, clean, noisy, b):
    """The noisy copy's logits (b, V) of BD3-LM's doubled window: rows 0..L-1 the clean tokens (the context, and
    mask_id in the current block, which no noisy row reads), rows L..2L-1 the noisy copy; the block's rows."""
    L = len(clean)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 2 * L, cfg.CQ, cfg.DI, cfg.D0).with_mask("bd3", b)
    tok = np.asarray(list(clean) + list(noisy), np.int64)
    return IH.Trainer(c, par).forward(tok, np.full(2 * L, IH.IGNORE, np.int64))["logits"][2 * L - b:]


def window_gen(cfg, par, prompt, n, b, S, temp, top_k, seed, rows=1):
    """generate_diffusion without a cache, each step one forward of the doubled training window (as
    scripts/research_diffusion/bd3_sample.py gen_bd3, with the decoder's integer sampler and schedule); every block a
    full one (tmax not reached)."""
    outs = []
    for r in range(rows):
        tok = list(prompt)
        end = len(prompt) + n
        while len(tok) < end:
            g0 = (len(tok) // b) * b
            cur = tok[g0:] + [MASK] * (b - (len(tok) - g0))
            kn = len(tok) - g0
            todo = [j for j in range(kn, b) if g0 + j < end]
            for s in range(S):
                if not todo:
                    break
                lg = window_logits(cfg, par, tok[:g0] + [MASK] * b, tok[:g0] + cur, b)
                k = -(-len(todo) // (S - s))
                dc = {j: HD.sample_conf(lg[j], temp, top_k, seed, g0 + j, s * rows + r, MASK) for j in todo}
                pick = sorted(todo, key=lambda j: (-dc[j][1], j))[:k]
                for j in pick:
                    cur[j] = dc[j][0]
                todo = [j for j in todo if j not in pick]
            tok = tok[:g0] + cur[:min(b, end - g0)]
        outs.append(tok[len(prompt):end])
    return outs


def spec(ckpt, prompt, n, b, S, temp=0, top_k=0, seed=0, rows=1, tmax=None, stop=(), ql=0):
    cfg, par = HD.load_params(str(ckpt))
    dec = HD.Decoder(cfg, par, rows=rows, tmax=tmax, qlevels=ql)
    return HD.generate_diffusion(dec, [prompt] * rows, n, b, S, temp, top_k, seed, MASK, stop)


@pytest.mark.parametrize("b,S,temp,top_k,seed", [(4, 4, 0, 0, 0), (4, 1, 0, 0, 0), (4, 2, 0, 0, 0),
                                                  (4, 4, 98304, 9, 3), (4, 2, 262144, 0, 5), (8, 3, 0, 0, 0),
                                                  (1, 1, 98304, 5, 1)])
def test_spec_is_the_training_window(ckpt, b, S, temp, top_k, seed):
    """The cache convention: a block's rows over the cache (RoPE at the absolute positions, the finished blocks
    re-fed as clean causal rows) compute the bd3 window's noisy rows exactly, so the two generators agree; the
    prompt's tail (7 = one block of 4 and 3 into the next) sits inside the first block."""
    cfg, par = HD.load_params(str(ckpt))
    n = 16 - len(PROMPT)                    # to the trained window T
    out, _ = spec(ckpt, PROMPT, n, b, S, temp, top_k, seed, rows=2)
    want = window_gen(cfg, par, PROMPT, n, b, S, temp, top_k, seed, rows=2)
    assert out == want
    assert all(len(o) == n for o in out) and all(0 <= t < cfg.V for o in out for t in o)
    if temp:
        assert out[0] != out[1]


def test_block_rows_one_position_is_a_step(ckpt):
    """A block of one position is one decoder step on that token (the bidirectional bound of one row is the causal
    one), and the cache after a block equals the AR prefill of the same tokens."""
    cfg, par = HD.load_params(str(ckpt))
    a, b = HD.Decoder(cfg, par, rows=2), HD.Decoder(cfg, par, rows=2)
    a.prefill(np.array([PROMPT, PROMPT]).T)
    b.prefill(np.array([PROMPT, PROMPT]).T)
    lb = b.block_logits(np.array([[MASK, MASK]]))
    assert b.pos == len(PROMPT)
    assert np.array_equal(lb[0], a.step([MASK, MASK]))
    blk = np.array([[3, 4], [5, 6], [MASK, 9]])
    b.block_logits(blk)
    b.prefill(blk)
    a2 = HD.Decoder(cfg, par, rows=2)
    a2.prefill(np.concatenate([np.array([PROMPT, PROMPT]).T, blk]))
    assert np.array_equal(a2.KT, b.KT) and np.array_equal(a2.KS, b.KS) and np.array_equal(a2.VT, b.VT)


def test_spec_edges(ckpt):
    """A prompt shorter than a block (one token: the cache starts empty); tmax inside a block (the last block cut
    to the context: positions < tmax); n past the context; stop ids end a row (its tokens from the first stop on
    dropped) and generation once every row has stopped."""
    out, steps = spec(ckpt, [0], 9, 4, 2)
    assert len(out[0]) == 9 and steps == 6         # blocks [0, 4) (3 to fill), [4, 8), [8, 12) (2 to fill): 2 each
    cut, _ = spec(ckpt, [0, 5], 30, 4, 4, tmax=10)
    assert len(cut[0]) == 8
    full, _ = spec(ckpt, [0, 5], 8, 4, 4, tmax=12)
    assert cut[0][:6] == full[0][:6]               # (the block [8, 12) differs: cut to [8, 10))
    ref, _ = spec(ckpt, PROMPT, 9, 4, 2, 98304, 0, 7, rows=3)
    sid = ref[1][4]
    st, _ = spec(ckpt, PROMPT, 9, 4, 2, 98304, 0, 7, rows=3, stop=(sid,))
    for r in range(3):
        k = ref[r].index(sid) if sid in ref[r] else len(ref[r])
        assert st[r] == ref[r][:k]


# ------------------------------------------------------------------ the tern decoder

def run(cmd, env=None, t=900):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def tern_ids(cmd, ckpt, prompt, n, extra, dev):
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, prompt)), f"n={n}", "out=ids", "diffusion=1",
               f"mask_id={MASK}", *extra], env={"TERN_DEVICE": dev})
    rows = [ln for ln in out.splitlines() if ln.startswith("[")]
    return [[int(x) for x in ln.split("] ", 1)[1].split(",") if x] for ln in rows]


INTERP = ["uv", "run", "python", "-m", "tern", str(PROG)]

# (prompt, n, dblock, dsteps, temp, topk, seed, rows, tmax, stop, qlevels)
CASES = [(PROMPT, 9, 4, 4, "0", 0, 0, 1, 16, -1, 0), (PROMPT, 9, 4, 1, "0", 0, 0, 2, 16, -1, 0),
         (PROMPT, 9, 4, 2, "1.5", 9, 3, 2, 16, -1, 0), ([0], 12, 4, 3, "4.0", 0, 5, 1, 16, -1, 0),
         ([0, 5], 30, 4, 4, "0", 0, 0, 1, 10, -1, 0), (PROMPT, 9, 1, 1, "1.5", 5, 1, 1, 16, -1, 0),
         (PROMPT, 9, 8, 3, "1.5", 0, 2, 2, 16, -1, 4)]
# chunks of 8 positions: the GPU's matrix-unit score kernel (qk=mma: pf_scm) and the recomputed attention (pf_rcs /
# pf_rcv) run from 8 rows per row
CASE8 = (PROMPT, 9, 8, 2, "1.5", 9, 3, 2, 16, -1, 0)


def expect(ckpt, case):
    prompt, n, b, S, temp, top_k, seed, rows, tmax, stop, ql = case
    st = () if stop < 0 else (stop,)
    return spec(ckpt, prompt, n, b, S, HD.q16(temp), top_k, seed, rows, tmax, st, ql)[0]


def args_of(case):
    _, _, b, S, temp, top_k, seed, rows, tmax, stop, ql = case
    return [f"dblock={b}", f"dsteps={S}", f"temp={temp}", f"topk={top_k}", f"seed={seed}", f"rows={rows}",
            f"tmax={tmax}", f"stop={stop}", f"qlevels={ql}"]


def test_interpreter_cpu(ckpt):
    """The tensor code (TERN_DEVICE=cpu) == the spec: greedy and sampled, one token per step and all at once,
    rows, a prompt shorter than a block, tmax inside a block, dblock 1, two-trit queries."""
    for case in CASES:
        assert tern_ids(INTERP, ckpt, case[0], case[1], args_of(case), "cpu") == expect(ckpt, case), case


def test_interpreter_stop_and_stream(ckpt):
    """stop ids (per row) and the chat harness's stream protocol (t <id> per token of row 0, then end)."""
    prompt = PROMPT
    ref = spec(ckpt, prompt, 9, 4, 2, HD.q16("1.5"), 0, 7, 2)[0]
    sid = ref[0][3]
    case = (prompt, 9, 4, 2, "1.5", 0, 7, 2, 16, sid, 0)
    want = expect(ckpt, case)
    assert want[0] == ref[0][:ref[0].index(sid)]
    assert tern_ids(INTERP, ckpt, prompt, 9, args_of(case), "cpu") == want
    out = run([*INTERP, str(ckpt), "ids=" + ",".join(map(str, prompt)), "n=9", "diffusion=1", f"mask_id={MASK}",
               "stream=1", *args_of(case)], env={"TERN_DEVICE": "cpu"})
    lines = out.splitlines()
    assert [int(x.split()[1]) for x in lines if x.startswith("t ")] == want[0]
    assert lines[-1].startswith(f"end stop {len(want[0])} ")


def test_interpreter_gpu_simulated(ckpt, request):
    """The gpu kernels in the interpreter's simulation (TERN_DEVICE=gpu: the batched prefill's pf_* kernels with the
    block's bound bd = 1): the stored scores (pf_sc, pf_scm on the matrix units, pf_sct for two-trit queries) and the
    recomputed attention (pf_rcs, pf_rcv) == the spec."""
    if request.node.callspec.id != "kvq4":
        pytest.skip("simulated on the kvq4 checkpoint only")
    for case, extra in ((CASES[0], ["attn=stored"]), (CASE8, ["attn=stored", "qk=mma"]),
                        (CASES[6], ["attn=stored", "qk=packed"]), (CASE8, ["attn=recompute"])):
        assert tern_ids(INTERP, ckpt, case[0], case[1], args_of(case) + extra, "gpu") == expect(ckpt, case), case


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_compiled(exe, ckpt, dev):
    """Compiled (Apple Silicon): the CPU path and Metal (the matrix-vector decoder with the batched prefill's
    kernels; 40 rows: the GEMM step, the cache as words forced by diffusion=1) == the spec, every attention kernel."""
    cases = CASES + [CASE8, (PROMPT, 9, 4, 2, "1.5", 9, 3, 40, 16, -1, 0)]
    for case in cases:
        for extra in ([], ["attn=stored"], ["attn=stored", "qk=mma"], ["attn=stored", "qk=alu"]):
            assert tern_ids([str(exe)], ckpt, case[0], case[1], args_of(case) + extra, dev) == expect(ckpt, case), \
                (case, extra)


# ------------------------------------------------------------------ the two-level head (docs/integer_hybrid.md)

CFG2 = [72, 32, 2, 2, 6, 4, 2, 16, 127, 0, 32, 8]   # 8 groups of 9


def train_mixed2(run, steps=4, seed=1):
    """train_mixed for a two-level model (the spec's Trainer(groups=, mixed=2)): RUN/cfg.npy with NG, the checkpoint
    with grp and groups.npy."""
    from tern import intref_head2 as H2
    cfg = IH.Cfg(*CFG2)
    V, D, NL, F, T = cfg.V, cfg.D, cfg.NL, cfg.F, cfg.T
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    groups = H2.balanced_groups(V, CFG2[11], rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    par["grp"] = rng.integers(-32512, 32513, (CFG2[11], D))       # (a random scorer: the search skips groups)
    dlen = T // 2
    tr = IH.Trainer(cfg, par, seed=seed, steps=steps, warmup=1, mixed=2, mask_id=MASK, dmode="bd3", dlen=dlen,
                    dblock=4, dbatch=cfg.N // (2 * dlen), groups=groups)
    for s in range(steps):
        w = rng.integers(0, V, cfg.N + 1)
        tok, tgt = w[:-1].astype(np.int64), w[1:].astype(np.int64)
        if tr.is_diff(s + 1):
            tok, tgt = tok[:cfg.N // 2], tgt[:cfg.N // 2]
        tr.step(tok, tgt)
    par = tr.params()
    np.save(run / "cfg.npy", np.array(CFG2, dtype=np.int64))
    d = run / f"step_{steps:05d}"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    np.save(d / "groups.npy", groups)
    return d


@pytest.fixture(scope="module")
def ckpt2(tmp_path_factory):
    return train_mixed2(tmp_path_factory.mktemp("bd3dec2"))


def window_gen2(cfg, par, groups, prompt, n, b, S, temp, top_k, seed, rows=1):
    """window_gen with the two-level draw (HD.sample_conf2 on the noisy rows' group scores and logits)."""
    outs = []
    for r in range(rows):
        tok = list(prompt)
        end = len(prompt) + n
        while len(tok) < end:
            g0 = (len(tok) // b) * b
            cur = tok[g0:] + [MASK] * (b - (len(tok) - g0))
            kn = len(tok) - g0
            todo = [j for j in range(kn, b) if g0 + j < end]
            for s in range(S):
                if not todo:
                    break
                L = g0 + b
                c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 2 * L, cfg.CQ, cfg.DI, cfg.D0,
                           cfg.NG).with_mask("bd3", b)
                f = IH.Trainer(c, par, groups=groups).forward(
                    np.asarray(tok[:g0] + [MASK] * b + tok[:g0] + cur, np.int64), np.full(2 * L, IH.IGNORE, np.int64))
                lg, gl = f["logits"][2 * L - b:], f["gl"][2 * L - b:]
                k = -(-len(todo) // (S - s))
                dc = {j: HD.sample_conf2(gl[j], lg[j], groups, temp, top_k, seed, g0 + j, s * rows + r, S * rows, MASK)
                      for j in todo}
                pick = sorted(todo, key=lambda j: (-dc[j][1], j))[:k]
                for j in pick:
                    cur[j] = dc[j][0]
                todo = [j for j in todo if j not in pick]
            tok = tok[:g0] + cur[:min(b, end - g0)]
        outs.append(tok[len(prompt):end])
    return outs


def spec2(ckpt, prompt, n, b, S, temp=0, top_k=0, seed=0, rows=1, tmax=None, stop=()):
    cfg, par = HD.load_params(str(ckpt))
    dec = HD.Decoder(cfg, par, rows=rows, tmax=tmax)
    return HD.generate_diffusion(dec, [prompt] * rows, n, b, S, temp, top_k, seed, MASK, stop,
                                 groups=HD.load_groups(str(ckpt)))[0]


CASES2 = [(PROMPT, 9, 4, 4, "0", 0, 0, 1, 16, -1, 0), (PROMPT, 9, 4, 2, "1.5", 3, 3, 2, 16, -1, 0),
          ([0], 12, 4, 3, "4.0", 0, 5, 1, 16, -1, 0), (PROMPT, 9, 1, 1, "1.5", 0, 1, 2, 16, -1, 0)]


def expect2(ckpt, case):
    prompt, n, b, S, temp, top_k, seed, rows, tmax, stop, _ = case
    return spec2(ckpt, prompt, n, b, S, HD.q16(temp), top_k, seed, rows, tmax, () if stop < 0 else (stop,))


def test_two_level_spec_is_the_training_window(ckpt2):
    """The two-level draw (sample_conf2: the group, then the token in it; MASK never drawn; greedy: the certified
    argmax) over the cache == over BD3-LM's doubled training window; one block of one position, one step, is the AR
    sampler's draw (intref_head2.sample: the PRNG elements r and R + r)."""
    cfg, par = HD.load_params(str(ckpt2))
    groups = HD.load_groups(str(ckpt2))
    n = 16 - len(PROMPT)
    for b, S, temp, top_k, seed in ((4, 4, 0, 0, 0), (4, 2, 98304, 3, 3), (8, 3, 262144, 0, 5)):
        out = spec2(ckpt2, PROMPT, n, b, S, temp, top_k, seed, rows=2)
        assert out == window_gen2(cfg, par, groups, PROMPT, n, b, S, temp, top_k, seed, rows=2), (b, S, temp)
        assert all(MASK not in o and len(o) == n for o in out)
    # the draw itself: intref_head2.sample's (row r of R) on the scores with MASK at the floor
    from tern import intref_head2 as H2
    members = H2.check_groups(groups, cfg.V)[2]
    rng = np.random.default_rng(2)
    for i in range(40):
        gl = rng.integers(-3 << 16, 3 << 16, cfg.NG)
        lg = rng.integers(-5 << 16, 5 << 16, cfg.V)
        temp, k = (98304, 0) if i % 2 else (65536, 4)
        y, cf = HD.sample_conf2(gl, lg, groups, temp, k, 9, i, 1, 2, MASK)
        lm = lg.copy()
        lm[MASK] = HD.MASK_FLOOR
        assert y == H2.sample(gl, lambda g: lm[members[g]], members, temp, k, 9, i, 1, 2) and 0 < cf <= 1 << 30
        assert HD.sample_conf2(gl, lg, groups, 0, 0, 0, i, 1, 2, MASK) == H2.greedy(gl, lambda g: lm[members[g]],
                                                                                       members)[:2]


def test_two_level_interpreter(ckpt2):
    """The tern decoder (the tensor code; the gpu kernels' simulation) == the spec with a two-level head."""
    for case in CASES2:
        assert tern_ids(INTERP, ckpt2, case[0], case[1], args_of(case), "cpu") == expect2(ckpt2, case), case
    for case in CASES2[:2]:
        assert tern_ids(INTERP, ckpt2, case[0], case[1], args_of(case), "gpu") == expect2(ckpt2, case), case


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_two_level_compiled(exe, ckpt2, dev):
    for case in CASES2 + [(PROMPT, 9, 4, 2, "1.5", 3, 3, 40, 16, -1, 0)]:
        assert tern_ids([str(exe)], ckpt2, case[0], case[1], args_of(case), dev) == expect2(ckpt2, case), case
