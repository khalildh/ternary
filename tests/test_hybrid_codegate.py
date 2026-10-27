"""The sparse gate on the triadic FFN's codes (the trainer's codegate=topk:K | relu, codegate_pos=post | pre;
docs/next_pretraining.md "Sparse gate on the FFN codes"): per half-row of the code projections p keep the K largest |p|
(equal values in index order) or p > 0, after the l2norm (post: c8 := 0 off the kept coordinates) or before it (pre: p
:= 0 there, the codes of the gated p); the backward only through the kept coordinates. The spec
(tern/intref_hybrid.py gated_codes / codes_bwd, Trainer(codegate=)); off is today's integers bit for bit; the trainer
(the CPU tensor code, the kernels' simulation, compiled CPU) against the spec bit for bit; a run keeps the gate in
RUN/codegate.npy, read on a resume and by eval. CPU only (no Metal run here)."""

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
needs_compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs clang on Apple Silicon")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid_int import make_dir, check_state, lines_of, run  # noqa: E402
from test_hybrid_qtrain import reference, trainer  # noqa: E402

TOPK3_POST, TOPK2_POST, RELU_PRE, TOPK3_PRE, RELU_POST = [1, 3, 0], [1, 2, 0], [2, 0, 1], [1, 3, 1], [2, 0, 0]


# ---------------------------------------------------------------- the spec

def test_parse():
    assert IH.parse_codegate("") == [0, 0, 0] and IH.parse_codegate("off") == [0, 0, 0]
    assert IH.parse_codegate("topk:40") == [1, 40, 0] and IH.parse_codegate("topk:20", "pre") == [1, 20, 1]
    assert IH.parse_codegate("relu", "pre") == [2, 0, 1]


def test_gated_codes():
    """off: codes(p); topk post: the K largest |p| of each half keep their codes (ties in index order), the units
    unchanged; pre: p zeroed off the kept ones, the codes (and the l2norm) of the gated p; relu: p > 0."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(1)
    p = rng.integers(-5000, 5000, (6, 16)).astype(np.int64)
    p[0, :4] = [7, -7, 7, 1]             # ties: index order
    base = IH.codes(p, cfg)
    off = IH.gated_codes(p, cfg, None)
    assert all(np.array_equal(a, b) for a, b in zip(off, (p,) + base))
    assert all(np.array_equal(a, b) for a, b in zip(IH.gated_codes(p, cfg, [0, 0, 0]), off))
    pp, c8, ac, n = IH.gated_codes(p, cfg, [1, 3, 0])
    assert np.array_equal(pp, p) and np.array_equal(ac, base[1]) and np.array_equal(n, base[2])
    for h in range(2):
        a = np.abs(p[:, h * 8:(h + 1) * 8])
        keep = np.zeros(a.shape, bool)
        for r in range(len(a)):
            keep[r, sorted(range(8), key=lambda j: (-a[r, j], j))[:3]] = True
        assert np.array_equal(c8[:, h * 8:(h + 1) * 8], np.where(keep, base[0][:, h * 8:(h + 1) * 8], 0))
    pp, c8, ac, n = IH.gated_codes(p, cfg, [1, 3, 1])
    assert ((pp != 0).reshape(6, 2, 8).sum(-1) <= 3).all()
    assert all(np.array_equal(a, b) for a, b in zip((c8, ac, n), IH.codes(pp, cfg)))
    pp, c8, _, _ = IH.gated_codes(p, cfg, [2, 0, 1])
    assert np.array_equal(pp, np.maximum(p, 0)) and (c8 >= 0).all()
    _, c8, _, n = IH.gated_codes(p, cfg, [2, 0, 0])
    assert np.array_equal(c8, np.maximum(base[0], 0)) and np.array_equal(n, base[2])


def test_backward_through_kept():
    """codes_bwd with the gate: post = the plain l2norm backward of dc masked where c8 = 0; pre = the plain backward
    at the gated p, masked where it is 0; off = codes_bwd as before."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(2)
    p = rng.integers(-50000, 50000, (5, 16)).astype(np.int64)
    dxy = rng.integers(-2 ** 26, 2 ** 26, (5, 64)).astype(np.int64)
    c8, ac, n = IH.codes(p, cfg)
    assert np.array_equal(IH.codes_bwd(dxy, c8, ac, p, n, cfg), IH.codes_bwd(dxy, c8, ac, p, n, cfg, [0, 0, 0]))
    pp, g8, gac, gn = IH.gated_codes(p, cfg, [1, 3, 1])
    dp = IH.codes_bwd(dxy, g8, gac, pp, gn, cfg, [1, 3, 1])
    assert np.array_equal(dp, np.where(pp != 0, IH.codes_bwd(dxy, g8, gac, pp, gn, cfg), 0))
    assert (dp[pp == 0] == 0).all() and (dp[pp != 0] != 0).any()
    pp, g8, gac, gn = IH.gated_codes(p, cfg, [1, 3, 0])
    dp = IH.codes_bwd(dxy, g8, gac, pp, gn, cfg, [1, 3, 0])
    assert not np.array_equal(dp, IH.codes_bwd(dxy, g8, gac, pp, gn, cfg))
    assert (dp[g8 == 0] != 0).any()      # (post: the dropped coordinates still move through the l2norm's mean)


def test_off_is_today_and_gates_train(tmp_path):
    """Trainer(codegate=None / [0, 0, 0]) steps as before; each gate steps differently, and recompute = stored."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=2, seed=31)
    a = reference(d, 2, 10, 2)
    z = reference(d, 2, 10, 2, codegate=[0, 0, 0])
    assert a[0] == z[0] and all(np.array_equal(a[1][k], z[1][k]) for k in a[1])
    seen = {tuple(a[0])}
    for g in (TOPK3_POST, TOPK2_POST, RELU_PRE, TOPK3_PRE):
        b = reference(d, 2, 10, 2, codegate=g)
        assert tuple(b[0]) not in seen, g
        seen.add(tuple(b[0]))
    b = reference(d, 2, 10, 2, codegate=RELU_PRE)
    c = reference(d, 2, 10, 2, codegate=RELU_PRE, attn="recompute", attn_chunk=32)
    assert b[0] == c[0]


def test_topk_all_is_off_post(tmp_path):
    """topk:F post keeps every coordinate: the same integers as no gate (dc is masked only where c8 is 0 already,
    whose dc reaches nothing but the l2norm's mean: the step lines may differ there, so compare the forward)."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=1, seed=32)
    tok, tgt = np.load(d / "tok.npy")[0], np.load(d / "tgt.npy")[0]
    f0 = trainer(d).forward(tok, tgt)
    f1 = trainer(d, codegate=[1, 6, 0]).forward(tok, tgt)
    assert np.array_equal(f0["logits"], f1["logits"]) and np.array_equal(f0["loss"], f1["loss"])


# ---------------------------------------------------------------- the trainer in the interpreter

def steps_cmd(d, steps, extra):
    return [sys.executable, "-m", "tern", str(PROG), "steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + extra


SIM = [("cpu", ["codegate=topk:3"], TOPK3_POST),
       ("cpu", ["codegate=relu", "codegate_pos=pre"], RELU_PRE),
       ("cpu", ["codegate=topk:2", "codegate_pos=pre"], [1, 2, 1]),
       ("cpu", ["codegate=relu"], RELU_POST),
       ("cpu", ["codegate=off"], None),
       ("gpu", ["codegate=topk:3"], TOPK3_POST),
       ("gpu", ["codegate=relu", "codegate_pos=pre"], RELU_PRE),
       ("gpu", ["codegate=topk:2", "codegate_pos=pre"], [1, 2, 1])]


@pytest.mark.parametrize("device,extra,gate", SIM,
                         ids=["cpu-top3", "cpu-relu-pre", "cpu-top2-pre", "cpu-relu", "cpu-off",
                              "sim-top3", "sim-relu-pre", "sim-top2-pre"])
def test_interpreter_matches_reference(tmp_path, device, extra, gate):
    """codegate= in the tensor code and in the kernels' simulation (TERN_DEVICE=gpu in the interpreter: no GPU): 2
    steps, the step lines and every state array equal the spec's."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 40], batches=2, seed=33)
    lines, state = reference(d, 2, 10, 2, codegate=gate)
    out = run(steps_cmd(d, 2, extra), {"TERN_DEVICE": device, "TERN_NO_GPU": "1"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


# ---------------------------------------------------------------- compiled (CPU)

@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("needs clang on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def cap(exe, t=300):
    return ["perl", "-e", f"alarm {t}; exec @ARGV", str(exe)]


CPU = {"TERN_DEVICE": "cpu", "TERN_NO_GPU": "1"}


@needs_compiled
@pytest.mark.parametrize("extra,gate", [(["codegate=topk:3"], TOPK3_POST), (["codegate=relu", "codegate_pos=pre"], RELU_PRE)],
                         ids=["top3", "relu-pre"])
def test_compiled_matches_reference(tmp_path, exe, extra, gate):
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 40], batches=2, seed=34)
    lines, state = reference(d, 2, 10, 2, codegate=gate)
    out = run(cap(exe) + ["steps", str(d), "2", "10", "2", "0", str(IH.LR)] + extra, CPU)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_compiled
def test_run_keeps_codegate_resume_eval(tmp_path, exe):
    """train codegate=topk:3 keeps codegate.npy = [1, 3, 0]; stopped and resumed (without the option) it writes the
    same checkpoints as one not stopped; eval reproduces the logged val loss (the gate from codegate.npy) and
    codegate=off changes it; a run without the option has no codegate.npy."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(35)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=256", f"data={data}", "tokens=640", "ckpt_every=4"]
    a, b, o = tmp_path / "a", tmp_path / "b", tmp_path / "o"
    out = run(cap(exe) + ["train", str(a), "codegate=topk:3"] + shape + common, CPU)
    assert "codes: sparse gate topk:3 post" in out
    assert np.load(a / "codegate.npy").tolist() == [1, 3, 0]
    run(cap(exe) + ["train", str(b), "codegate=topk:3", "stop=4"] + shape + common, CPU)
    out = run(cap(exe) + ["train", str(b)] + shape + common, CPU)
    assert "resumed" in out and "sparse gate topk:3 post" in out
    for f in sorted((a / "step_00010").iterdir()):
        assert f.read_bytes() == (b / "step_00010" / f.name).read_bytes(), f.name
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap(exe) + ["eval", str(a / "step_00010")] + common, CPU)
    assert float(out.split()[-1]) == float(val)
    out = run(cap(exe) + ["eval", str(a / "step_00010"), "codegate=off"] + common, CPU)
    assert float(out.split()[-1]) != float(val)
    run(cap(exe) + ["train", str(o)] + shape + common, CPU)
    assert not (o / "codegate.npy").exists()


@needs_compiled
def test_decoders_read_codegate(tmp_path, exe):
    """A gated run's checkpoint: the reference decoder (HD.load_params reads codegate.npy into cfg.codegate) equals
    the gated training forward position by position, and the compiled CPU decoder (hybrid_int_gen, the tensor code's
    codes) equals it; the GPU decoder refuses the model (it does not gate yet)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(36)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    a = tmp_path / "a"
    run(cap(exe) + ["train", str(a), "codegate=topk:3", "codegate_pos=pre", "vocab=70", "dim=32", "layers=2",
                    "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=256", f"data={data}", "tokens=640",
                    "ckpt_every=10"], CPU)
    ck = a / "step_00010"
    cfg = IH.Cfg.load(a)
    cfg, par = HD.load_params(str(ck), cfg)
    assert cfg.codegate == [1, 3, 1]
    toks = np.fromfile(data / "valid.bin", np.uint16)[:32].astype(np.int64)
    dec = HD.Decoder(cfg, par, tmax=32)
    want = np.stack([dec.step(np.array([t]))[0] for t in toks])
    c1 = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 32, cfg.CQ)
    assert np.array_equal(IH.Trainer(c1, par, codegate=[1, 3, 1]).forward(toks, toks)["logits"], want)
    assert not np.array_equal(IH.Trainer(c1, par).forward(toks, toks)["logits"], want)
    gen = tmp_path / "gen"
    build(GEN.read_text(), gen, GEN)
    pre = tmp_path / "dec_cpu"
    run(cap(gen) + [str(ck), "ids=" + ",".join(map(str, toks)), f"check={pre}"], CPU)
    assert np.array_equal(np.load(f"{pre}_dec.npy"), want)
