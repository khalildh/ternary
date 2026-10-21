"""Input group rows ("untied G", gin=1) of the two-level head (docs/integer_hybrid.md "Input group rows"): a table gin
(NG x D) whose row of each token's group is added to its embedding, x0 = embed(E, t) + embed(gin, group(t))
(tern/intref_hybrid.py embed_in), trained as a matrix by srm on the sum of its tokens' embedding gradients. Against the
spec: the trainer's step lines and state (gin included) in the interpreter (tensor code, the simulated kernels) and
compiled (CPU, Metal); gin = 0 is the model without it (forward, eval, decode); the gradient; the decoder (CPU, GPU,
the matrix-vector step and the batched prefill) against tern/intref_hybrid_decode.py; train -> resume -> eval ->
decode; grow."""

import sys

import numpy as np
import pytest

from tern import intref_head2 as H2
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

from test_head2_train import make_dir
from test_hybrid_int import PROG, ROOT, check_state, exe, lines_of, needs_metal, run  # noqa: F401

CFG = [72, 32, 2, 2, 6, 1, 2, 20, 127, 0, 32, 8, 1]   # V D NL H F KVQ B T CQ DI D0 NG GI: 8 groups of 9, gin
CFG_MIX = [72, 32, 2, 2, 6, 4, 2, 16, 127, 0, 32, 8, 1]
MIX = ["mixed=2", "dlen=8", "dblock=4"]


def reference(d, steps, total, warmup, **kw):
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy"), groups=groups), seed=0, steps=total,
                    warmup=warmup, groups=groups, **kw)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        tok, tgt = toks[s % len(toks)], tgts[s % len(tgts)]
        if tr.is_diff(s + 1):
            tok, tgt = tok[:cfg.N // 2], np.abs(tgt[:cfg.N // 2])
        i = tr.step(tok, tgt)
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state(), tr


def test_spec_zero_gin_is_the_model_without():
    """G = 0: the forward (every logit, the group scores, the loss) is the model's without gin, and the first step's
    gradient of every other parameter too."""
    rng = np.random.default_rng(0)
    c1 = IH.Cfg(*CFG)
    c0 = IH.Cfg(*CFG[:12])
    flat = rng.normal(0, 0.05, 72 * 32 + 2 * (2 * 32 + 3 * 32 * 32 + 32 * 32 + 2 * 6 * 32 + 36 * 32) + 32)
    groups = H2.balanced_groups(72, 8, rng.permutation(72))
    p0 = IH.from_float(c0, flat, groups=groups)
    c1b, p1 = IH.with_gin(c0, p0)
    assert c1b.vec().tolist() == CFG and np.all(p1["gin"] == 0)
    tok = rng.integers(0, 72, c0.N)
    tgt = rng.integers(0, 72, c0.N)
    t0 = IH.Trainer(c0, p0, groups=groups)
    t1 = IH.Trainer(c1, p1, groups=groups)
    f0, f1 = t0.forward(tok, tgt), t1.forward(tok, tgt)
    for k in ("logits", "gl", "loss", "dlg", "dgl"):
        assert np.array_equal(f0[k], f1[k]), k
    g0, g1 = t0.backward(f0, tok, 1), t1.backward(f1, tok, 1)
    for k in g0:
        assert np.array_equal(g0[k], g1[k]), k


def test_spec_gin_gradient_matches_dx0():
    """gin's gradient is satc(rshr(sum of dx0 over the positions of each group, 4)), dx0 the embedding's input gradient
    (the one E's rows get, captured from the backward's scatter); the forward's x0 is embed_in's sum."""
    rng = np.random.default_rng(1)
    c1 = IH.Cfg(*CFG)
    flat = rng.normal(0, 0.05, 72 * 32 + 2 * (2 * 32 + 3 * 32 * 32 + 32 * 32 + 2 * 6 * 32 + 36 * 32) + 32)
    groups = H2.balanced_groups(72, 8, rng.permutation(72))
    par = IH.from_float(c1, flat, groups=groups)
    par["gin"] = rng.integers(-32512, 32513, par["gin"].shape)
    tr = IH.Trainer(c1, par, groups=groups)
    tok = rng.integers(0, 72, c1.N)
    tgt = rng.integers(0, 72, c1.N)
    seen = {}

    real = np.add.at

    def spy(a, idx, v):            # capture the scattered dx0 (backward's np.add.at calls)
        if a.shape[0] == c1.V:
            seen["dx"] = np.array(v)
        real(a, idx, v)

    np.add.at = spy
    try:
        f = tr.forward(tok, tgt)
        G = tr.backward(f, tok, 1)
    finally:
        np.add.at = real
    dx = seen["dx"]
    want = np.zeros((8, 32), np.int64)
    for n in range(c1.N):
        want[groups[tok[n]]] += dx[n]
    assert np.array_equal(G["gin"], IH.satc(IH.rshr(want, 4)))
    # and the forward reads gin: x0 = embed + embed(gin, group)
    x = IH.embed_in(IH.w8(par["E"]), par["E.e"], tok, IH.w8(par["gin"]), par["gin.e"], groups)
    assert np.array_equal(x, IH.rshr(IH.w8(par["E"])[tok] * par["E.e"][tok][:, None], 16)
                          + IH.rshr(IH.w8(par["gin"])[groups[tok]] * par["gin.e"][groups[tok]][:, None], 16))
    assert np.array_equal(f["layers"][0]["x"], x)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter_matches_reference(tmp_path, device):
    """The trainer with gin (tensor code; the gpu kernels' simulation: gin_add, tok_group, ggrad): 3 steps bit for bit
    the spec, gin in the state."""
    d = make_dir(tmp_path / "m", cfg=CFG, seed=1, masked=device == "cpu")
    lines, state, _ = reference(d, 3, 10, 2)
    assert "gin" in state and np.abs(state["gin"]).max() > 0
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mixed_interpreter(tmp_path, device):
    """Block diffusion (mixed=2) with gin: the diffusion steps' masked tokens' group rows too."""
    d = make_dir(tmp_path / "m", cfg=CFG_MIX, seed=5, masked=True)
    lines, state, _ = reference(d, 4, 8, 2, mixed=2, dmode="bd3", dlen=8, dblock=4, dbatch=IH.Cfg(*CFG_MIX).N // 16)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + MIX,
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_matches_reference(tmp_path, exe, device):
    d = make_dir(tmp_path / "m", cfg=CFG, seed=2, masked=device == "gpu")
    lines, state, _ = reference(d, 4, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "4", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled_mixed_qlevels(tmp_path, exe, device):
    """mixed=2 and qlevels=4 with gin, compiled."""
    d = make_dir(tmp_path / "m", cfg=CFG_MIX, seed=6, masked=True)
    lines, state, _ = reference(d, 4, 8, 2, mixed=2, dmode="bd3", dlen=8, dblock=4, dbatch=IH.Cfg(*CFG_MIX).N // 16,
                                qlevels=4)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "4", "8", "2", "0", str(IH.LR)] + MIX
              + ["qlevels=4"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def distill_setup(d, teacher, k):
    """A distillation run into a gin student: a flat teacher of its shape, or a two-level one with its own gin (random
    scorer and gin rows); the spec's lines and state of 3 steps (teacher_topk = k, 0: the full KL)."""
    from test_hybrid_trit_e import write_state
    cfg = IH.Cfg.load(d)
    groups = np.load(d / "groups.npy")
    par = IH.from_float(cfg, np.load(d / "params.npy"), groups=groups)
    rng = np.random.default_rng(3)
    flat = IH.Cfg(*[int(x) for x in cfg.vec()[:8]])
    if teacher == "flat":
        tpar = IH.from_float(flat, np.load(d / "params.npy") * 1.3)
    else:
        tpar = dict(par)
        tpar["grp"] = rng.integers(-32512, 32513, par["grp"].shape)
        tpar["gin"] = rng.integers(-32512, 32513, par["gin"].shape)
    t = write_state(tpar, d / "teacher")
    np.save(t / "cfg.npy", (flat if teacher == "flat" else cfg).vec())
    if teacher != "flat":
        np.save(t / "groups.npy", groups)
    tr = IH.Trainer(cfg, par, seed=0, steps=10, warmup=2, groups=groups, teacher=tpar, teacher_flat=teacher == "flat",
                    teacher_topk=k)
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(3):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return t, lines, tr.state()


@pytest.mark.parametrize("teacher,k", [("flat", 0), ("two", 0), ("two", 5)])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_distill_interpreter(tmp_path, device, teacher, k):
    """teacher= / teacher_topk= into a gin student (the student's embedding with gin; a two-level teacher's with its
    own): bit for bit the spec."""
    d = make_dir(tmp_path / "m", cfg=CFG, seed=8, masked=True)
    t, lines, state = distill_setup(d, teacher, k)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "3", "10", "2", "0", str(IH.LR), f"teacher={t}",
               f"teacher_topk={k}"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
@pytest.mark.parametrize("teacher,k", [("flat", 0), ("two", 5)])
def test_distill_compiled(tmp_path, exe, teacher, k):
    d = make_dir(tmp_path / "m", cfg=CFG, seed=9, masked=True)
    t, lines, state = distill_setup(d, teacher, k)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2", "0", str(IH.LR),
               f"teacher={t}", f"teacher_topk={k}"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_fresh_first_step_is_the_model_without(tmp_path):
    """A fresh run with gin (G = 0): its first step's loss and saturation counts are the run's without gin (the
    trainer's steps mode, tensor code)."""
    a = make_dir(tmp_path / "a", cfg=CFG, seed=4)
    b = make_dir(tmp_path / "b", cfg=CFG[:12], seed=4)
    la = lines_of(run([sys.executable, "-m", "tern", str(PROG), "steps", str(a), "1", "10", "2"], {"TERN_DEVICE": "cpu"}))
    lb = lines_of(run([sys.executable, "-m", "tern", str(PROG), "steps", str(b), "1", "10", "2"], {"TERN_DEVICE": "cpu"}))
    assert la[0].split(" gmul ")[0] == lb[0].split(" gmul ")[0]


@needs_metal
def test_train_from_two_level_resume_eval_decode(tmp_path, exe):
    """train mode: a two-level run without gin, then from= its checkpoint with gin=1 (gin initialized to 0: the eval of
    that model is the source's), stopped and resumed bit for bit like an unstopped run, eval reproducing a logged val
    loss, and the decoder of the result (CPU and GPU) as the spec's."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(6)
    rng.integers(0, 72, 20000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 72, 3000).astype(np.uint16).tofile(data / "valid.bin")
    gf = tmp_path / "groups.npy"
    np.save(gf, H2.balanced_groups(72, 8, rng.permutation(72)))
    shape = ["vocab=72", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=128", f"data={data}"]
    env = {"TERN_DEVICE": "gpu"}
    cap = ["perl", "-e", "alarm 300; exec @ARGV", str(exe)]
    base = tmp_path / "base"
    run(cap + ["train", str(base), "tokens=320", "head=two", f"groups={gf}"] + shape + common, env)
    ck = base / "step_00005"
    # the source with gin = 0 (the spec's with_gin) evaluates as the source
    z = tmp_path / "zero" / "step_00005"
    z.mkdir(parents=True)
    for f in ck.iterdir():
        (z / f.name).write_bytes(f.read_bytes())
    cfg0, par0 = HD.load_params(str(ck))
    c1, p1 = IH.with_gin(cfg0, par0)
    np.save(z.parent / "cfg.npy", c1.vec())
    np.save(z / "gin.npy", p1["gin"].astype(np.int16))
    np.save(z / "gin.e.npy", p1["gin.e"])
    for suf, v in ((".m.npy", np.zeros((8, 32), np.int16)), (".r2hi.npy", np.zeros(8, np.int64)),
                   (".r2lo.npy", np.zeros(8, np.int64)), (".ct.npy", np.zeros(2, np.int64))):
        np.save(z / ("gin" + suf), v)
    ev = [run(cap + ["eval", str(s)] + common, env).split()[-1] for s in (ck, z)]
    assert ev[0] == ev[1]
    opts = [f"from={ck}", "gin=1", "tokens=640", "ckpt_every=4"] + common
    a, b = tmp_path / "a", tmp_path / "b"
    out = run(cap + ["train", str(a)] + opts, env)
    assert "no input group rows, initialized to 0" in out and "input group rows: gin (8 x 32)" in out
    assert list(np.load(a / "cfg.npy")) == [72, 32, 2, 2, 6, 4, 2, 32, 127, 0, 32, 8, 1]
    run(cap + ["train", str(b)] + opts + ["stop=4"], env)
    out = run(cap + ["train", str(b)] + opts, env)
    assert "resumed" in out
    for step in ("step_00008", "step_00010"):
        fa = sorted(p.name for p in (a / step).iterdir())
        assert "gin.npy" in fa and "grp.npy" in fa
        assert fa == sorted(p.name for p in (b / step).iterdir())
        for f in fa:
            assert (a / step / f).read_bytes() == (b / step / f).read_bytes(), (step, f)
    assert np.abs(np.load(a / "step_00010" / "gin.npy")).max() > 0
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap + ["eval", str(a / "step_00010")] + common, env)
    assert float(out.split()[-1]) == float(val)
    # the spec's eval of the same windows (Trainer.evaluate)
    cfg, par = HD.load_params(str(a / "step_00010"))
    tr = IH.Trainer(cfg, par, groups=cfg.gmap)
    tot, n = tr.evaluate(np.fromfile(data / "valid.bin", np.uint16).astype(np.int64), 128)
    assert abs(tot / 65536 / n - float(val)) < 1e-9
    # the decoder of the trained model: the spec's logits, compiled CPU and GPU
    ids = [3, 9, 27, 1, 70, 5]
    dec = HD.Decoder(cfg, par, rows=1)
    want = np.array([dec.step([t])[0] for t in ids])
    gx = tmp_path / "gen"
    from tern.compiler import build
    build(GEN.read_text(), str(gx), str(GEN))
    for dev in ("cpu", "gpu"):
        pre = tmp_path / f"chk_{dev}"
        run(["perl", "-e", "alarm 300; exec @ARGV", str(gx), str(a / "step_00010"), "ids=" + ",".join(map(str, ids)),
             f"check={pre}"], {"TERN_DEVICE": dev})
        assert np.array_equal(np.load(f"{pre}_dec.npy").reshape(want.shape), want)
        assert np.array_equal(np.load(f"{pre}_train.npy").reshape(want.shape), want)


@pytest.mark.parametrize("kw", [dict(layers=3, ffn=8), dict(dmodel=48, layers=3)])
def test_grow(tmp_path, kw):
    """grow carries gin as E (widening: new columns 0): the grown model's logits and group scores are the source's
    (the source's gin trained, nonzero), and it trains."""
    from grow import core as G
    from test_grow import float_params
    rng = np.random.default_rng(4)
    c = IH.Cfg(*CFG)
    groups = H2.balanced_groups(72, 8, rng.permutation(72))
    tr = IH.Trainer(c, IH.from_float(c, float_params(CFG, rng), groups=groups), seed=4, steps=20, warmup=2,
                    groups=groups)
    for _ in range(3):
        w = rng.integers(0, c.V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    src = tmp_path / "run" / "step_00003"
    G.save_trainer(tr, src)
    assert np.abs(np.load(src / "gin.npy")).max() > 0
    out = tmp_path / "g" / "step_00003"
    c2 = G.grow(str(src), str(out), **kw)
    assert c2.GI == 1 and np.load(out.parent / "cfg.npy").tolist()[12] == 1
    assert np.load(out / "gin.npy").shape == (8, c2.D) and not np.load(out / "gin.npy")[:, 32:].any()
    tok = np.random.default_rng(1).integers(0, 72, (4, 20))
    (la, ga), (lb, gb) = G.scores(src, tok), G.scores(out, tok)
    assert np.array_equal(la, lb) and np.array_equal(ga, gb)
    t2 = G.load_trainer(str(out), steps=20, warmup=2)
    w = rng.integers(0, 72, (t2.cfg.N + 1,))
    l0 = t2.step(w[:-1], w[1:])["loss"]
    for _ in range(3):
        t2.step(w[:-1], w[1:])
    assert t2.step(w[:-1], w[1:])["loss"] < l0


# ------------------------------------------------------------------ decoding

GEN = ROOT / "examples" / "hybrid_int_gen.tern"
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 22, 9]
INTERP = [sys.executable, "-m", "tern", str(GEN)]


def write_ckpt(run_dir, cfgv, par, groups):
    cfg = IH.Cfg(*cfgv)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run_dir / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    np.save(d / "groups.npy", groups)
    return d


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    """A random two-level checkpoint with input group rows (gin random, as large as E's rows), the same model with
    gin = 0, and the model without gin."""
    base = tmp_path_factory.mktemp("gin")
    V, D, NL, F, NG = 256, 32, 2, 6, 16
    cfgv = [V, D, NL, 2, F, 1, 1, 16, 127, 0, D, NG, 1]
    rng = np.random.default_rng(7)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    par0 = IH.from_float(IH.Cfg(*cfgv[:12]), np.concatenate(parts).astype(np.float32), groups=groups)
    par0["grp"] = rng.integers(-32512, 32513, (NG, D))
    par0["grp.e"] = par0["E.e"][:NG] * 2
    _, parz = IH.with_gin(IH.Cfg(*cfgv[:12]), par0)
    par1 = dict(parz)
    par1["gin"] = rng.integers(-32512, 32513, (NG, D))
    par1["gin.e"] = par0["E.e"][NG:2 * NG]
    return {"gin": write_ckpt(base / "gin", cfgv, par1, groups), "zero": write_ckpt(base / "zero", cfgv, parz, groups),
            "flat": write_ckpt(base / "nogin", cfgv[:12], par0, groups)}


def spec_logits(d):
    cfg, par = HD.load_params(str(d))
    dec = HD.Decoder(cfg, par, rows=1)
    lg, gl = [], []
    for t in PROMPT:
        lg.append(dec.step([t])[0])
        gl.append(dec.gl[0])
    return cfg, par, np.array(lg), np.array(gl)


def test_spec_decoder(ckpt):
    """The spec decoder of a gin model: every position's logits and group scores are the training forward's
    (Trainer.forward with embed_in); gin = 0 decodes as the model without gin; a nonzero gin changes them."""
    cfg, par, lg, gl = spec_logits(ckpt["gin"])
    assert cfg.GI == 1 and len(cfg.gmap) == cfg.V
    v = [int(x) for x in cfg.vec()]
    c = IH.Cfg(*v[:6], 1, len(PROMPT), *v[8:])
    f = IH.Trainer(c, par, groups=cfg.gmap).forward(np.asarray(PROMPT), np.zeros(len(PROMPT), np.int64))
    assert np.array_equal(lg, f["logits"]) and np.array_equal(gl, f["gl"])
    assert np.array_equal(HD.train_logits(cfg, par, PROMPT), f["logits"])
    _, _, lz, gz = spec_logits(ckpt["zero"])
    _, _, l0, g0 = spec_logits(ckpt["flat"])
    assert np.array_equal(lz, l0) and np.array_equal(gz, g0)
    assert not np.array_equal(lg, l0)


def gen_check(cmd, d, tmp_path, dev, extra=()):
    """hybrid_int_gen check=: the decoder's and the training forward's logits of the prompt."""
    pre = tmp_path / f"chk_{dev}_{d.parent.name}_{len(extra)}"
    run([*cmd, str(d), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", *extra], {"TERN_DEVICE": dev})
    return np.load(f"{pre}_dec.npy"), np.load(f"{pre}_train.npy")


def dist_of(cmd, d, tmp_path, dev, rows, extra=()):
    pre = tmp_path / f"dist_{dev}_{rows}_{d.parent.name}_{len(extra)}"
    run([*cmd, str(d), "ids=" + ",".join(map(str, PROMPT)), f"dist={pre}", f"rows={rows}", *extra], {"TERN_DEVICE": dev})
    return np.load(f"{pre}.npy")


def gen_ids(cmd, d, dev, n, temp, top_k, seed, rows, extra=()):
    out = run([*cmd, str(d), "ids=" + ",".join(map(str, PROMPT[:6])), f"n={n}", f"temp={temp}", f"topk={top_k}",
               f"seed={seed}", f"rows={rows}", "out=ids", "stop=-1", *extra], {"TERN_DEVICE": dev})
    return [[int(x) for x in ln.split()[1].split(",")] for ln in out.splitlines() if ln.startswith("[")]


def ref_tokens(d, n, temp, top_k, seed, rows):
    cfg, par = HD.load_params(str(d))
    dec = HD.Decoder(cfg, par, rows=rows)
    return HD.generate(dec, [PROMPT[:6]] * rows, n, temp, top_k, seed, groups=cfg.gmap)


def spec_dist(d):
    cfg, _, lg, gl = spec_logits(d)
    return H2.full_dist(gl[-1:], lg[-1:], cfg.gmap)[0]


def check_decoder(cmd, ckpt, tmp_path, dev, rows, extra=()):
    d = ckpt["gin"]
    _, _, lg, _ = spec_logits(d)
    dec, tr = gen_check(cmd, d, tmp_path, dev, extra)
    assert np.array_equal(dec.reshape(lg.shape), lg) and np.array_equal(tr.reshape(lg.shape), lg)
    got = dist_of(cmd, d, tmp_path, dev, rows, extra)
    want = spec_dist(d)
    assert got.shape == (rows, len(want)) and all(np.array_equal(r, want) for r in got)
    for temp, k, seed in (("2.0", 5, 11), ("0", 0, 0)):
        assert gen_ids(cmd, d, dev, 8, temp, k, seed, rows, extra) == ref_tokens(d, 8, HD.q16(temp), k, seed, rows)


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_decoder_interpreter(ckpt, tmp_path, dev):
    """The decoder's tensor code and the simulated kernels (gin_add after embed): logits, distribution, tokens."""
    check_decoder(INTERP, ckpt, tmp_path, dev, 1)


@pytest.fixture(scope="module")
def gen_exe(tmp_path_factory):
    from tern import target
    from tern.compiler import build
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(GEN.read_text(), str(out), str(GEN))
    return out


CAP = ["perl", "-e", "alarm 300; exec @ARGV"]


@needs_metal
@pytest.mark.parametrize("dev,rows,extra", [("cpu", 1, ()), ("gpu", 1, ()), ("gpu", 1, ("prefill=0",)), ("gpu", 3, ()),
                                            ("gpu", 33, ())])
def test_decoder_compiled(gen_exe, ckpt, tmp_path, dev, rows, extra):
    """Compiled: CPU; the GPU's batched prefill and matrix-vector steps (1 and 3 rows; prefill=0: every prompt token a
    step), the GEMM path at 33 rows."""
    check_decoder(CAP + [str(gen_exe)], ckpt, tmp_path, dev, rows, extra)


@needs_metal
@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_modelbench(ckpt, tmp_path, dev):
    """modelbench_hybrid on a gin checkpoint: the lm loss is the spec's two-level loss (Trainer.forward with embed_in),
    the decoder agrees with the scoring."""
    import json
    from tern.compiler import build
    mb = ROOT / "examples" / "modelbench_hybrid.tern"
    exe_mb = tmp_path / "modelbench_hybrid"
    build(mb.read_text(), str(exe_mb), str(mb))
    data = np.random.default_rng(2).integers(0, 256, (2, 17))
    np.save(tmp_path / "d.npy", data)
    res = tmp_path / "r.jsonl"
    run(CAP + [str(exe_mb), str(ckpt["gin"]), "--data", str(tmp_path / "d.npy"), "--tokenizer", "none", "--seqs", "2",
               "--len", "16", "--only", "lm,consistency", "--out", str(res)], {"TERN_DEVICE": dev})
    rec = json.loads(res.read_text().splitlines()[-1])
    cfg, par = HD.load_params(str(ckpt["gin"]))
    v = [int(x) for x in cfg.vec()]
    nll = []
    for row in data:
        f = IH.Trainer(IH.Cfg(*v[:6], 1, 16, *v[8:]), par, groups=cfg.gmap).forward(row[:-1], row[1:])
        nll.append(f["loss"].mean() / 65536)
    assert np.allclose(rec["series"]["lm.nll"], nll, rtol=1e-5), (rec["series"]["lm.nll"], nll)
    assert rec["metrics"]["consistency.decoder_max_abs_diff"] < 1e-5


@needs_metal
def test_decoder_zero_gin_compiled(gen_exe, ckpt, tmp_path):
    """gin = 0 decodes as the model without gin (CPU and GPU)."""
    cmd = CAP + [str(gen_exe)]
    for dev in ("cpu", "gpu"):
        assert np.array_equal(dist_of(cmd, ckpt["zero"], tmp_path, dev, 1), dist_of(cmd, ckpt["flat"], tmp_path, dev, 1))
        assert gen_ids(cmd, ckpt["zero"], dev, 8, "2.0", 5, 3, 1) == gen_ids(cmd, ckpt["flat"], dev, 8, "2.0", 5, 3, 1)
