"""grow/ with the next model's training features (docs/grow.md "Training features"): a trit E (etrit=1, with its
update state: accumulators, scalars, r2), two-trit queries (qlevels=4, RUN/qlevels.npy), YaRN (RUN/rope.npy), block
diffusion (mixed=, a command-line choice: nothing in the files), and 3^11 tokens (a two-level head, uint32 token
files). For each: grown in depth / FFN width / d_model the logits are the source's bit for bit (the forward with the
run's qlevels and RoPE), the files are carried, the spec's trainer loads the grown checkpoint with the feature on and
trains it, and grown by nothing it continues exactly as the source (every state file carried). The compiled trainer
(CPU): a run with every feature, grown, evaluates to the source's val loss, branches bit for bit as the source when
grown by nothing, and branch= / from= from_opt=1 load the trit update's state of the grown checkpoint."""

import numpy as np
import pytest

from grow import core as G
from grow.__main__ import main as grow_main
from tern import intref_hybrid as IH

from test_grow import SMALL, exe, float_params, run, same_logits, trained, windows  # noqa: F401

MIX = dict(mixed=2, dmode="bd3", dlen=10, dblock=5, dbatch=2)     # block diffusion every other step (B T 40 = 2 x 2 x 10)
FEATURES = {
    "etrit": dict(etrit=1),                         # trit E: its update state E.tacc / E.tst / E.tr2hi / E.tr2lo
    "qlevels": dict(qlevels=4),                     # two-trit queries: RUN/qlevels.npy
    "yarn": dict(yarn=40, yarn_t0=20),              # YaRN's RoPE tables: RUN/rope.npy
    "mixed": MIX,                                   # block diffusion: nothing in the files, trained on as before
    "all": dict(etrit=1, qlevels=4, yarn=40, yarn_t0=20, **MIX),
}
RUN_KW = ("mixed", "dmode", "dlen", "dblock", "dbatch")     # the features given on the command line (not in files)


def eval_fields(out):
    """The fields of the first loss line ("eval DIR DATA LOSS ...") of hybrid_int_train eval's output."""
    return next(ln.split() for ln in out.splitlines() if ln.startswith("eval "))


def feed(tr, rng):
    """One step of random tokens: a block-diffusion step's dbatch dlen clean tokens, else an AR step's windows."""
    if tr.is_diff(tr.t + 1):
        tok = rng.integers(0, tr.cfg.V, (tr.dcfg.B * tr.dcfg.L,))
        return tr.step(tok, tok)
    w = rng.integers(0, tr.cfg.V, (tr.cfg.N + 1,))
    return tr.step(w[:-1], w[1:])


def featured(d, kw, cfg=SMALL, steps=3, seed=0, groups=None):
    """A checkpoint d/run/step_0000S after S steps of the spec's trainer with the features kw (a trit E: E ternarized
    first, as the trainer's etrit=1 does)."""
    rng = np.random.default_rng(seed)
    c = IH.Cfg(*cfg)
    par = IH.from_float(c, float_params(cfg, rng), **({} if groups is None else dict(groups=groups)))
    if kw.get("etrit"):
        par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    tr = IH.Trainer(c, par, seed=seed, steps=20, warmup=2, groups=groups, **kw)
    for _ in range(steps):
        feed(tr, rng)
    step = d / "run" / f"step_{steps:05d}"
    G.save_trainer(tr, step)
    return step


@pytest.fixture(scope="module", params=list(FEATURES))
def feat(request, tmp_path_factory):
    kw = FEATURES[request.param]
    return request.param, kw, featured(tmp_path_factory.mktemp(request.param), kw)


def run_kw(kw):
    return {k: v for k, v in kw.items() if k in RUN_KW}


@pytest.mark.parametrize("grow_kw", [dict(layers=4, ffn=8), dict(dmodel=48, layers=3, ffn=7)])
def test_features_grown(feat, tmp_path, grow_kw):
    """Grown in depth / FFN width / d_model, a checkpoint of each feature computes the source's logits bit for bit
    (the reference forward with the run's qlevels and RoPE), carries the feature's files (the run files, a trit E's
    update state widened with zero columns), and the spec's trainer loads it with the feature on and trains it."""
    name, kw, src = feat
    out = tmp_path / "g" / "step_00003"
    c = G.grow(str(src), str(out), **grow_kw)
    tok = windows(70)
    assert np.array_equal(G.logits(src, tok), G.logits(out, tok))
    for f, key in (("qlevels.npy", "qlevels"), ("rope.npy", "yarn")):
        have = (src.parent / f).exists()
        assert have == (key in kw) == (out.parent / f).exists()
        if have:
            assert (out.parent / f).read_bytes() == (src.parent / f).read_bytes()
    assert G.has_etrit(str(out)) == bool(kw.get("etrit"))
    tr = G.load_trainer(str(out), steps=20, warmup=2, seed=0, **run_kw(kw))
    assert (tr.qlevels, tr.yarn, tr.yarn_t0, tr.mixed) == (kw.get("qlevels", 0), kw.get("yarn", 0),
                                                           kw.get("yarn_t0", 0), kw.get("mixed", 0))
    if kw.get("etrit"):
        acc0, v0, r0 = G.read_etrit(str(src))
        acc, v, r2 = G.read_etrit(str(out))
        assert acc.shape == (70, c.D) and np.array_equal(acc[:, :32], acc0) and not acc[:, 32:].any()
        assert v == v0 and r2 == r0 and v0[0] == 3 and r0 > 0 and acc0.any()
        assert tr.tst.t == 3 and np.array_equal(tr.tst.acc, acc)
        assert IH.is_trit_master(np.load(out / "E.npy"))
    rng = np.random.default_rng(7)
    losses = [feed(tr, rng)["loss"] for _ in range(6)]
    assert all(np.isfinite(losses))
    if kw.get("etrit"):
        assert IH.is_trit_master(tr.st["E"].P) and tr.tst.t == 9
        if c.D > 32:                                  # E's new columns: the trit update reached them
            assert tr.tst.acc[:, 32:].any()


def test_features_identity_continues(feat, tmp_path):
    """Grown by nothing (the same shape), the checkpoint continues exactly as the source: two steps of the spec's
    trainer from each give the same integers in every parameter and every rule and trit-update state, so every file
    the training state needs is carried."""
    name, kw, src = feat
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out))
    states = []
    for s in (src, out):
        tr = G.load_trainer(str(s), steps=20, warmup=2, seed=0, **run_kw(kw))
        rng = np.random.default_rng(8)
        for _ in range(2):
            feed(tr, rng)
        states.append(tr.state())
    assert states[0].keys() == states[1].keys()
    assert ("E.tacc" in states[0]) == bool(kw.get("etrit"))
    for k in states[0]:
        assert np.array_equal(states[0][k], states[1][k]), k


def test_features_check_has_teeth(tmp_path):
    """The check reads the run's qlevels and YaRN tables: without them the logits differ (so the equality above is
    the features' forward); grow's CLI --check passes with all of them."""
    src = featured(tmp_path / "s", FEATURES["all"])
    tok = windows(70)
    ref = G.logits(src, tok)
    for f in ("qlevels.npy", "rope.npy"):
        p = src.parent / f
        keep = p.read_bytes()
        p.unlink()
        assert not np.array_equal(G.logits(src, tok), ref), f
        p.write_bytes(keep)
    out = tmp_path / "g" / "step_00003"
    grow_main([str(src), str(out), "--dmodel", "48", "--layers", "3", "--check", "2", "--check-len", "20"])


def test_run_files_from_the_step_dir(tmp_path):
    """A checkpoint holding the run files itself (scripts/trit_e_ckpt.py links them into OUT): grow finds them there
    (the trainer's run_file order) and writes them into the new run dir; a resume dir's mixed= loss sums are carried."""
    src = featured(tmp_path / "s", FEATURES["all"])
    alone = tmp_path / "alone" / "ck"
    alone.mkdir(parents=True)
    for f in src.iterdir():
        (alone / f.name).symlink_to(f)
    for f in ("cfg.npy", "qlevels.npy", "rope.npy"):
        (alone / f).symlink_to(src.parent / f)
    for f in ("recent_d.npy", "recent_dn.npy", "state.npy", "recent.npy"):
        np.save(alone / f, np.arange(3, dtype=np.int64))
    out = tmp_path / "g" / "step_00003"
    G.grow(str(alone), str(out), layers=3)
    for f in ("qlevels.npy", "rope.npy"):
        assert (out.parent / f).read_bytes() == (src.parent / f).read_bytes()
    for f in ("recent_d.npy", "recent_dn.npy", "state.npy", "recent.npy"):
        assert np.array_equal(np.load(out / f), np.arange(3))
    tok = windows(70)
    assert np.array_equal(G.logits(src, tok), G.logits(out, tok))


def test_etrit_opt_reset(tmp_path):
    """opt reset: no trit-update state is written (the trainer and load_trainer start a fresh one: etrit then is a
    command-line choice again), and E stays ternary."""
    src = featured(tmp_path / "s", FEATURES["etrit"])
    out = tmp_path / "g" / "step_00003"
    G.grow(str(src), str(out), dmodel=48, opt="reset")
    assert not G.has_etrit(str(out)) and IH.is_trit_master(np.load(out / "E.npy"))
    tr = G.load_trainer(str(out), steps=20, warmup=2, etrit=1)
    assert tr.tst.t == 0 and not tr.tst.acc.any()


def test_cfg_entries_carried(tmp_path):
    """cfg.npy entries past the known twelve (a later model change: hook for attention windows) are carried unchanged
    after the grown shape; a plain cfg stays Cfg.vec()'s."""
    src = trained(tmp_path / "s", steps=1)
    c2 = IH.Cfg(70, 48, 3, 3, 6, 4, 2, 20, 127, 0, 32, 0)
    assert G.grown_cfg_vec(str(src), c2).tolist() == c2.vec().tolist() == [70, 48, 3, 3, 6, 4, 2, 20, 127, 0, 32]
    np.save(src.parent / "cfg.npy", np.array(SMALL + [127, 0, 0, 0, 1024, 5], np.int64))
    assert G.grown_cfg_vec(str(src), c2).tolist() == [70, 48, 3, 3, 6, 4, 2, 20, 127, 0, 32, 0, 1024, 5]
    assert G.layer_sources(G.layer_plan(2, 4)) == [0, 0, 1, 1]


# ---------------------------------------------------------------- 3^11 tokens (two-level head, uint32 token files)

V311 = 3 ** 11
CFG311 = [V311, 16, 1, 2, 4, 1, 2, 16, 127, 0, 16, 243]   # 243 groups of 729 (tests/test_vocab_3_11.py's)


@pytest.fixture(scope="module")
def src311(tmp_path_factory):
    from tern import intref_head2 as H2
    groups = H2.balanced_groups(V311, 243, np.random.default_rng(11).permutation(V311))
    return featured(tmp_path_factory.mktemp("v311"), dict(qlevels=4), cfg=CFG311, steps=2, seed=11, groups=groups)


def test_vocab_3_11(src311, tmp_path):
    """A 3^11-token two-level model (ids past 65535) grows exactly: logits and group scores the source's."""
    out = tmp_path / "g" / "step_00002"
    c = G.grow(str(src311), str(out), dmodel=32, layers=2, ffn=5)
    assert (c.V, c.NG, c.D, c.D0) == (V311, 243, 32, 16)
    tok = np.random.default_rng(12).integers(65536, V311, (2, 16))
    (la, ga), (lb, gb) = G.scores(src311, tok), G.scores(out, tok)
    assert la.shape == (32, V311) and np.array_equal(la, lb) and np.array_equal(ga, gb)
    tr = G.load_trainer(str(out), steps=20, warmup=2)
    rng = np.random.default_rng(13)
    for _ in range(2):
        assert np.isfinite(feed(tr, rng)["loss"])


def test_vocab_3_11_compiled_eval(src311, tmp_path, exe):
    """The compiled trainer's eval of the grown 3^11 checkpoint on a uint32 token file == the source's."""
    from ternary import corpus as TC
    d = tmp_path / "data"
    d.mkdir()
    TC.set_dtype(d, "uint32")
    rng = np.random.default_rng(14)
    TC.write_tokens(d / "train.bin", rng.integers(0, V311, 4000).tolist())
    TC.write_tokens(d / "valid.bin", rng.integers(60000, V311, 600).tolist())
    out = tmp_path / "g" / "step_00002"
    G.grow(str(src311), str(out), dmodel=32, layers=2)
    ev = [eval_fields(run([str(exe), "eval", str(s), f"data={d}", "eval_tokens=128"])) for s in (src311, out)]
    assert ev[0][3] == ev[1][3] and float(ev[0][3]) > 0


# ---------------------------------------------------------------- the compiled trainer with every feature

def test_compiled_trainer_features(tmp_path, exe):
    """examples/hybrid_int_train.tern (CPU) trains a run with a trit E, two-trit queries, YaRN and block diffusion;
    grown, its eval is the source's; grown by nothing, branch= from it continues bit for bit as branch= from the source
    (every state file carried: the trit update's too); grown in depth / width, branch= and from= from_opt=1 load the
    trit update's state and train on with every feature."""
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(15)
    rng.integers(0, 70, 4000).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, 70, 600).astype(np.uint16).tofile(d / "valid.bin")
    mixed = ["mixed=2", "dlen=10", "dblock=5", "etrit=1"]
    base = tmp_path / "base"
    o = run([str(exe), "train", str(base), f"data={d}", "vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6",
             "batch=2", "seq=20", "tokens=400", "sched=wsd", "eval_tokens=80", "qlevels=4", "rope=yarn", "yarn=40",
             *mixed])
    assert "etrit: E ternarized" in o and "mixed: every step" in o and "YaRN" in o and "quantized" in o
    s10 = base / "step_00010"
    assert (s10 / "E.tacc.npy").exists() and np.load(base / "qlevels.npy").tolist() == [4]
    assert np.load(base / "rope.npy").tolist() == [20, 40]
    ev0 = eval_fields(run([str(exe), "eval", str(s10), f"data={d}", "eval_tokens=160"]))[3]

    same = tmp_path / "same" / "step_00010"
    G.grow(str(s10), str(same))
    brs = []
    for i, s in enumerate((s10, same)):
        br = tmp_path / f"br{i}"
        o = run([str(exe), "train", str(br), f"branch={s}", f"data={d}", "decay_tokens=80", "eval_tokens=80", *mixed])
        assert "the trit update's state of" in o and "branched" in o
        brs.append(br / "step_00012")
    names = sorted(p.name for p in brs[0].glob("*.npy"))
    assert names == sorted(p.name for p in brs[1].glob("*.npy")) and "E.tacc.npy" in names
    for n in names:
        assert np.array_equal(np.load(brs[0] / n), np.load(brs[1] / n)), n

    g = tmp_path / "g" / "step_00010"
    G.grow(str(s10), str(g), layers=3, ffn=7, dmodel=48)
    assert eval_fields(run([str(exe), "eval", str(g), f"data={d}", "eval_tokens=160"]))[3] == ev0
    same_logits(s10, g, T=20)
    o = run([str(exe), "train", str(tmp_path / "gbr"), f"branch={g}", f"data={d}", "decay_tokens=80",
             "eval_tokens=80", *mixed])
    assert "the trit update's state of" in o and "YaRN" in o and "quantized" in o
    last = tmp_path / "gbr" / "step_00012"
    assert np.load(last / "E.tacc.npy").shape == (70, 48) and np.load(last / "E.tst.npy")[0] == 12
    assert IH.is_trit_master(np.load(last / "E.npy"))
    ft = tmp_path / "ft"
    o = run([str(exe), "train", str(ft), f"from={g}", "from_opt=1", f"data={d}", "tokens=200", "lr=4000000",
             "eval_tokens=80", "seed=2", *mixed])
    assert "the trit update's state of" in o and "its optimizer state" in o and "quantized" in o and "YaRN" in o
    lf = sorted(ft.glob("step_*"))[-1]
    assert np.load(lf / "E.tst.npy")[0] == 10 + 5
