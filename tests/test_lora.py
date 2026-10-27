"""Low-rank adapters on the integer hybrid (docs/lora.md; tern/intref_hybrid.py Trainer(lora=)): the adapted model
starts as the base bit for bit, only the adapters train, their integer gradients are the base's gradient projected
through the other factor (averaged over the error quantizers' seeds), and training lowers the loss."""

import numpy as np

from tern import intref_hybrid as IH

from test_hybrid_int import make_dir


def small(tmp_path, batches=4):
    d = make_dir(tmp_path / "small", batches=batches)
    cfg = IH.Cfg.load(d)
    return cfg, IH.from_float(cfg, np.load(d / "params.npy")), np.load(d / "tok.npy"), np.load(d / "tgt.npy")


def test_lora_names_and_init():
    cfg = IH.Cfg(70, 32, 2, 2, 6, 1, 2, 20)
    names = IH.lora_names(cfg, 4, ("o", "C"))
    assert [n for n, _, _ in names] == ["0.o.la", "0.o.lb", "0.C.la", "0.C.lb", "1.o.la", "1.o.lb", "1.C.la",
                                        "1.C.lb"]
    assert names[2][1:] == (4, 36) and names[3][1:] == (32, 4)
    p = IH.lora_init(cfg, 4, ("o", "C"), seed=3)
    assert not p["0.o.lb"].any() and (p["0.o.lb.e"] == IH.LORA_EB).all()
    A = p["0.o.la"]
    assert np.abs(A).max() <= IH.QMAX16 // 2 and A.std() > 8000           # uniform on +-16256
    assert not np.array_equal(A, p["1.o.la"])                            # each layer and site its own draws
    assert np.array_equal(A, IH.lora_init(cfg, 4, ("o", "C"), seed=3)["0.o.la"])
    # the rule seeds don't collide with the base's
    ks = [IH.rule_index(cfg, n) for n, _, _ in IH.mat_names(cfg)] + [IH.rule_index(cfg, n) for n, _, _ in
                                                                    IH.lora_names(cfg, 4, IH.SITES)]
    assert len(ks) == len(set(ks))


def test_starts_as_base_and_trains_only_adapters(tmp_path):
    cfg, par, toks, tgts = small(tmp_path)
    f0 = IH.Trainer(cfg, par).forward(toks[0], tgts[0])
    tr = IH.Trainer(cfg, par, steps=30, warmup=2, lora=4)
    f1 = tr.forward(toks[0], tgts[0])
    assert np.array_equal(f0["logits"], f1["logits"]) and np.array_equal(f0["loss"], f1["loss"])
    losses = [tr.step(toks[0], tgts[0])["loss"] for _ in range(30)]
    assert losses[-1] < 0.95 * losses[0]
    out = tr.params()
    for n, _, _ in IH.mat_names(cfg):
        assert np.array_equal(out[n], par[n]) and np.array_equal(out[n + ".e"], par[n + ".e"]), n
    for n in IH.gain_names(cfg):
        assert np.array_equal(out[n], par[n]), n
    assert all(np.abs(out[n]).max() > 0 for n, _, _ in tr.lnames)
    # the state holds the adapters' rule states, and a trainer resumed from its parameters continues their forward
    st = tr.state()
    assert "0.C.lb.m" in st and "1.qkv.la.r2lo" in st
    tr2 = IH.Trainer(cfg, par, lora=4, lora_par=out)
    assert np.array_equal(tr2.forward(toks[1], tgts[1])["logits"], tr.forward(toks[1], tgts[1])["logits"])


def test_sites_and_lr_mult(tmp_path):
    cfg, par, toks, tgts = small(tmp_path)
    tr = IH.Trainer(cfg, par, lora=2, lora_sites=("xy",), lr_mult={"lora": 0})
    assert [n for n, _, _ in tr.lnames] == ["0.xy.la", "0.xy.lb", "1.xy.la", "1.xy.lb"]
    tr.step(toks[0], tgts[0])
    assert not np.abs(tr.params()["0.xy.lb"]).any()      # lr 0: B stays 0
    tr = IH.Trainer(cfg, par, lora=2, lora_sites=("xy",))
    tr.step(toks[0], tgts[0])
    assert np.abs(tr.params()["0.xy.lb"]).any()


def cos(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def test_gradients_are_the_base_gradient_projected(tmp_path):
    """dB = G_W A^T and dA = B^T G_W (G_W the base matrix's gradient; B A small), up to the SR quantizers' noise:
    averaged over 12 seeds every site's cosine is > 0.95."""
    cfg, par, toks, tgts = small(tmp_path)
    tok, tgt = toks[0], tgts[0]
    lp = IH.lora_init(cfg, 4, IH.SITES, 0)
    rng = np.random.default_rng(1)
    for n in lp:
        if n.endswith(".lb"):
            lp[n] = rng.integers(-300, 300, lp[n].shape)

    def grads(**kw):
        out = []
        for s in range(12):
            tr = IH.Trainer(cfg, par, seed=s, **kw)
            out.append(tr.backward(tr.forward(tok, tgt), tok, 1))
        return tr, {k: np.mean([g[k] for g in out], axis=0) for k in out[0]}

    _, Gf = grads()
    tr, Gl = grads(lora=4, lora_par=lp)
    real = lambda n: IH.real_mat({n: tr.st[n].P, n + ".e": tr.st[n].e}, n)  # noqa: E731
    for l in range(cfg.NL):
        for s in IH.SITES:
            W = f"{l}.{s}"
            assert cos(Gl[W + ".lb"], Gf[W] @ real(W + ".la").T) > 0.95, W
            assert cos(Gl[W + ".la"], real(W + ".lb").T @ Gf[W]) > 0.95, W


# ---------------------------------------------------------------- the tern trainer (examples/hybrid_int_train.tern)

import subprocess  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402

from tern import target  # noqa: E402
from tern.compiler import build  # noqa: E402
from test_hybrid_int import PROG, check_state, lines_of, run  # noqa: E402

SITE_BITS = {"qkv": 1, "o": 2, "xy": 4, "C": 8}


def reference(d, steps, total, warmup, r, sites=IH.SITES, lr_lora=None):
    cfg = IH.Cfg.load(d)
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")), seed=0, steps=total, warmup=warmup, lora=r,
                    lora_sites=sites, lr_mult=None if lr_lora is None else {"lora": IH.lr_q(lr_lora)})
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    lines = []
    for s in range(steps):
        i = tr.step(toks[s % len(toks)], tgts[s % len(tgts)])
        lines.append(f"step {s + 1} loss {i['loss']} sat {i['sat']} {i['sat_fwd']} {i['sat_g']} gmul {i['gmul']} "
                     f"clips {i['clips']}")
    return lines, tr.state()


def steps_cmd(d, steps, total, warmup, opts):
    return [str(PROG), "steps", str(d), str(steps), str(total), str(warmup), "0", str(IH.LR)] + opts


@pytest.mark.parametrize("r,sites,lr", [(4, IH.SITES, None), (3, ("o", "C"), "0.5")])
def test_interpreter_matches_reference(tmp_path, r, sites, lr):
    """The tensor code in the interpreter == the spec: step lines, every parameter and rule state (the base's
    unchanged, the adapters')."""
    d = make_dir(tmp_path / "m", seed=3)
    lines, state = reference(d, 3, 10, 2, r, sites, lr)
    opts = [f"lora={r}", "lora_sites=" + ",".join(sites)] + ([f"lr_lora={lr}"] if lr else [])
    out = run([sys.executable, "-m", "tern"] + steps_cmd(d, 3, 10, 2, opts), {"TERN_DEVICE": "cpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.mark.parametrize("cq,sites", [(127, IH.SITES), (45, ("qkv", "C"))])
def test_interpreter_gpu_kernels_match_reference(tmp_path, cq, sites):
    """The GPU path in the interpreter's simulation of the kernels (races, divergent barriers, the matrix units'
    exactness checked) == the spec: the adapters' products on the GEMM kernel, the cube site's on the pair code's limbs
    (CQ 127) and in one pass (CQ 45), their rule on the CPU after each step's batch."""
    d = make_dir(tmp_path / "m", seed=7)
    if cq != 127:
        np.save(d / "cfg.npy", np.append(np.load(d / "cfg.npy"), cq))
    lines, state = reference(d, 2, 10, 2, 3, sites)
    out = run([sys.executable, "-m", "tern"] + steps_cmd(d, 2, 10, 2, ["lora=3", "lora_sites=" + ",".join(sites)]),
              {"TERN_DEVICE": "gpu"}, t=1800)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@pytest.fixture(scope="module")
def cpu_exe(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("compiled programs don't run here")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def test_compiled_matches_reference(tmp_path, cpu_exe):
    d = make_dir(tmp_path / "m", seed=4)
    lines, state = reference(d, 4, 10, 2, 4)
    out = run([str(cpu_exe)] + steps_cmd(d, 4, 10, 2, ["lora=4"])[1:], {"TERN_DEVICE": "cpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def load_state_dir(cfg, d, lora=0, sites=IH.SITES):
    """A state directory's parameters for the spec (the base's and, with lora, the adapters')."""
    par = {}
    for n, _, _ in IH.mat_names(cfg) + IH.lora_names(cfg, lora, sites):
        par[n] = np.load(d / f"{n}.npy").astype(np.int64)
        par[n + ".e"] = np.load(d / f"{n}.e.npy").astype(np.int64)
    for n in IH.gain_names(cfg):
        par[n] = np.load(d / f"{n}.npy").astype(np.int64)
    return par


def test_train_resume_eval(tmp_path, cpu_exe):
    """train with lora= from a base checkpoint: the base's tensors stay the checkpoint's, a run stopped and resumed
    writes the same adapters as one that was not, and eval of an adapted checkpoint is its logged val loss and the
    spec's."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(6)
    rng.integers(0, 70, 20000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 3000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=128", f"data={data}"]
    env = {"TERN_DEVICE": "cpu"}
    cap = ["perl", "-e", "alarm 600; exec @ARGV", str(cpu_exe)]
    base, a, b = tmp_path / "base", tmp_path / "a", tmp_path / "b"
    run(cap + ["train", str(base), "tokens=640"] + shape + common, env)
    ck = base / "step_00010"
    lo = [f"from={ck}", "tokens=640", "ckpt_every=4", "lora=3", "lora_sites=qkv,o,C"] + common
    out = run(cap + ["train", str(a)] + lo, env)
    assert "lora: rank 3 on qkv,o,C" in out
    run(cap + ["train", str(b)] + lo + ["stop=6"], env)
    out = run(cap + ["train", str(b)] + lo, env)
    assert "resumed" in out and "from " + str(b / "resume_00006") in out
    assert list(np.load(a / "lora.npy")) == [3, 1 + 2 + 8]
    fa = sorted(p.name for p in (a / "step_00010").iterdir())
    assert "0.qkv.la.npy" in fa and "1.C.lb.m.npy" in fa and "lora.npy" in fa and "0.xy.la.npy" not in fa
    for f in fa:
        assert (a / "step_00010" / f).read_bytes() == (b / "step_00010" / f).read_bytes(), f
        if not f.endswith((".m.npy", ".r2hi.npy", ".r2lo.npy", ".ct.npy")) and ".l" not in f and f != "lora.npy":
            assert np.array_equal(np.load(a / "step_00010" / f), np.load(ck / f)), f      # the base, unchanged
    assert len(list(b.glob("resume_*"))) == 1
    st = a / "step_00010"
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap + ["eval", str(st)] + common, env)
    assert float(out.split()[-1]) == float(val)
    cfg = IH.Cfg.load(a)
    par = load_state_dir(cfg, st, 3, ("qkv", "o", "C"))
    tr = IH.Trainer(cfg, par, lora=3, lora_sites=("qkv", "o", "C"), lora_par=par)
    tot, n = tr.evaluate(np.fromfile(data / "valid.bin", np.uint16).astype(np.int64), 128)
    assert abs(tot / n / 65536 - float(val)) < 1e-4
    # without the adapters (lora=0 on eval's state is not an option: from= with lora=0 drops them)
    base_tr = IH.Trainer(cfg, par)
    assert base_tr.evaluate(np.fromfile(data / "valid.bin", np.uint16).astype(np.int64), 128)[0] != tot


def test_bake_spec_identity_and_effect(tmp_path):
    """B = 0 bakes to the base, bit for bit; trained adapters bake into masters whose forward is close to the adapted
    model's (closer than the base's)."""
    cfg, par, toks, tgts = small(tmp_path)
    lp = IH.lora_init(cfg, 4, IH.SITES, 0)
    same = IH.bake_lora(cfg, par, lp, 4, IH.SITES)
    assert all(np.array_equal(same[k], par[k]) for k in par)
    tr = IH.Trainer(cfg, par, steps=30, warmup=2, lora=4)
    for _ in range(30):
        tr.step(toks[0], tgts[0])
    out = tr.params()
    baked = IH.bake_lora(cfg, par, out, 4, IH.SITES)
    la = tr.forward(toks[0], tgts[0])["loss"].sum()
    lb = IH.Trainer(cfg, baked).forward(toks[0], tgts[0])["loss"].sum()
    l0 = IH.Trainer(cfg, par).forward(toks[0], tgts[0])["loss"].sum()
    assert abs(lb - la) < 0.25 * abs(l0 - la), (l0, la, lb)


def test_bake_interpreter_matches_spec(tmp_path):
    d = make_dir(tmp_path / "m", seed=5)
    run([sys.executable, "-m", "tern"] + steps_cmd(d, 3, 10, 2, ["lora=2", "lora_sites=o,C"]), {"TERN_DEVICE": "cpu"})
    run([sys.executable, "-m", "tern", str(PROG), "bake", str(d / "tern"), str(d / "baked")], {"TERN_DEVICE": "cpu"})
    cfg = IH.Cfg.load(d)
    st = load_state_dir(cfg, d / "tern", 2, ("o", "C"))
    want = IH.bake_lora(cfg, st, st, 2, ("o", "C"))
    got = load_state_dir(cfg, d / "baked")
    for n in got:
        assert np.array_equal(got[n], want[n]), n
    assert not (d / "baked" / "0.o.la.npy").exists() and not (d / "baked" / "lora.npy").exists()
    assert not np.array_equal(got["1.C"], st["1.C"])


@pytest.fixture(scope="module")
def metal_exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


@pytest.mark.parametrize("device", ["gpu", "auto"])
def test_compiled_metal_matches_reference(tmp_path, metal_exe, device):
    """Compiled, the GPU path on Metal (one batch per step, the adapters stepped on the CPU after it) == the spec."""
    d = make_dir(tmp_path / "m", seed=8)
    lines, state = reference(d, 4, 10, 2, 4)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(metal_exe)] + steps_cmd(d, 4, 10, 2, ["lora=4"])[1:],
              {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")
