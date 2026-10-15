"""Sparse autoencoders on the integer hybrid LM (docs/sae.md): the activation dump (examples/hybrid_int_train.tern
`acts`: reference == interpreter (tensor code, the gpu kernels' simulation) == compiled CPU == GPU on a toy model),
the spliced loss (`splice`: an exact dump injected back gives the model's own loss bit for bit), the SAE variants
(sae/model.py: TopK and ternary codes recover synthetic sparse data; codes are exactly k-sparse ternary), the
feature report and the triadic code export."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from sae import acts as A
from test_hybrid_int import PROG, ROOT, make_dir, needs_metal, on_metal, run

TOY = [70, 32, 3, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """A toy checkpoint (one training step from random parameters: d/tern, cfg d/cfg.npy) and a token file."""
    d = tmp_path_factory.mktemp("toy")
    make_dir(d, cfg=TOY, batches=1)
    run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "cpu"})
    np.random.default_rng(0).integers(0, TOY[0], 1000).astype(np.uint16).tofile(d / "toks.bin")
    return d


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    from tern.compiler import build
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def acts(cmd, toy, out, device, **kw):
    opts = dict(dict(layer=1, tokens=150, shard_windows=3, bin=toy / "toks.bin", out=out), **kw)
    return run(cmd + ["acts", str(toy / "tern")] + [f"{k}={v}" for k, v in opts.items()], {"TERN_DEVICE": device})


def check_dump(toy, out, layer=1, site="resid", skip=0, tokens=150):
    dm = A.Dump(out)
    assert dm.site == site and dm.layer == layer and dm.skip == skip
    x, u, tok, off = A.reference(toy / "tern", toy / "toks.bin", layer, tokens, site=site, skip=skip)
    assert dm.rows == len(x) and dm.n_shards == -(-dm.windows // 3)
    got = np.concatenate([np.asarray(dm.raw(i)[0]) for i in range(dm.n_shards)]).astype(np.int64)
    units = [dm.raw(i)[1] for i in range(dm.n_shards)]
    if dm.fmt == "i16s":
        q, s = A.i16s(x)
        assert np.array_equal(got, q) and np.array_equal(np.concatenate(units), s)
        real = np.concatenate([dm.real(i) for i in range(dm.n_shards)])
        assert np.abs(real - x / 65536.0).max() <= np.abs(x / 65536.0).max(axis=1).max() * 2.0**-14
    elif dm.fmt == "int8":
        assert np.array_equal(got, x) and np.array_equal(np.concatenate(units), u)
    else:
        assert np.array_equal(got, x)
    assert np.array_equal(np.concatenate([dm.tok(i) for i in range(dm.n_shards)]), tok)
    assert np.array_equal(np.concatenate([dm.off(i) for i in range(dm.n_shards)]), off)
    assert (np.concatenate([dm.pos(i) for i in range(dm.n_shards)]) >= skip).all()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["cfg"] == TOY and meta["rows"] == len(x)


VARIANTS = [dict(site="resid", fmt="i16s", layer=1), dict(site="mid", fmt="i16s", layer=0, skip=3),
            dict(site="ffn_in", layer=2), dict(site="resid", fmt="int32", layer=2)]


@pytest.mark.parametrize("v", VARIANTS, ids=lambda v: "-".join(str(x) for x in v.values()))
def test_acts_interpreter_cpu(toy, tmp_path, v):
    """The tensor code: every site and format == the reference (the int16 rows' real values within 2^-14 of the row max)."""
    acts([sys.executable, "-m", "tern", str(PROG)], toy, tmp_path / "a", "cpu", **v)
    check_dump(toy, tmp_path / "a", layer=v["layer"], site=v["site"], skip=v.get("skip", 0))


def test_acts_interpreter_gpu_kernels(toy, tmp_path):
    """The gpu kernels' simulation (TERN_DEVICE=gpu in the interpreter)."""
    acts([sys.executable, "-m", "tern", str(PROG)], toy, tmp_path / "a", "gpu", tokens=60, layer=1)
    check_dump(toy, tmp_path / "a", tokens=60)


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_acts_compiled(toy, tmp_path, exe, device):
    for i, v in enumerate(VARIANTS):
        acts([str(exe)], toy, tmp_path / f"a{i}", device, **v)
        check_dump(toy, tmp_path / f"a{i}", layer=v["layer"], site=v["site"], skip=v.get("skip", 0))


def splice(cmd, toy, inp, device, **kw):
    opts = dict({"in": inp, "bin": toy / "toks.bin"}, **kw)
    out = run(cmd + ["splice", str(toy / "tern")] + [f"{k}={v}" for k, v in opts.items()], {"TERN_DEVICE": device})
    return {ln.split()[0]: ln.split() for ln in out.splitlines() if ln.startswith(("splice ", "clean "))}


def ref_loss(toy, windows):
    """The reference's loss sum (Q16) over the first windows of toks.bin (each window's next tokens as targets)."""
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    cfg = H.Cfg.load(toy)
    _, par = HD.load_params(toy / "tern", cfg)
    tr = H.Trainer(H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, cfg.T, cfg.CQ), par)
    data = np.fromfile(toy / "toks.bin", np.uint16).astype(np.int64)
    T = cfg.T
    return sum(int(tr.forward(data[w * T:w * T + T], data[w * T + 1:w * T + T + 1])["loss"].sum()) for w in range(windows))


def splice_checks(cmd, toy, tmp_path, device):
    for layer in (0, 2):                    # (layer 2 = NL - 1: only the final norm and the head after it)
        d = tmp_path / f"x{layer}"
        acts(cmd, toy, d, device, layer=layer, fmt="int32", tokens=100)      # 5 windows: a partial last batch
        r = splice(cmd, toy, d, device, clean=1, losses=tmp_path / "l.npy")
        want = ref_loss(toy, 5)
        assert int(r["splice"][-1]) == want and int(r["clean"][-1]) == want
        assert np.load(tmp_path / "l.npy").sum() == want and len(np.load(tmp_path / "l.npy")) == 100
    # an altered residual changes the loss; the compact (i16s) dump nearly keeps it
    dm = A.Dump(tmp_path / "x0")
    A.write_like(dm, tmp_path / "zero", [np.zeros_like(dm.q16(i)) for i in range(dm.n_shards)])
    z = splice(cmd, toy, tmp_path / "zero", device)
    assert int(z["splice"][-1]) != want
    acts(cmd, toy, tmp_path / "c", device, layer=0, tokens=100)
    c = splice(cmd, toy, tmp_path / "c", device)
    assert abs(float(c["splice"][-3]) - want / 65536 / 100) < 0.01


def test_splice_interpreter(toy, tmp_path):
    """An exact dump spliced back == the model's loss (the reference's, bit for bit), at layer 0 and the last layer."""
    splice_checks([sys.executable, "-m", "tern", str(PROG)], toy, tmp_path, "cpu")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_splice_compiled(toy, tmp_path, exe, device):
    splice_checks([str(exe)], toy, tmp_path, device)


# ---------------------------------------------------------------- the SAEs (MLX on the CPU: small shapes)

@pytest.fixture(autouse=True)
def mlx_cpu():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)


def fit(kind, signed, m=96, steps=3000, seed=1, **kw):
    from sae import synth
    from sae import train as T
    rows, D = synth.sparse_data(20000, 32, 48, 3, signed=signed, seed=seed)
    p, cfg, _ = T.train(rows, 32, m, 3, kind=kind, steps=steps, batch=256, lr=1e-3, quiet=True, dead_tokens=20000,
                        **kw)
    ev, _ = synth.sparse_data(4000, 32, 48, 3, signed=signed, seed=seed)    # (the same dictionary, new rows)
    return p, cfg, D, ev


@pytest.mark.parametrize("kind,signed,fvu", [("topk", False, 0.05), ("trit", True, 0.15), ("trit2", True, 0.12)])
def test_sae_recovers_synthetic_dictionary(kind, signed, fvu):
    """48 unit atoms in 32 dimensions, 3 per row: TopK on non-negative coefficients, the ternary SAEs on ternary codes
    times a per-row scale (the data they model exactly) find every atom (a decoder row of |cos| > 0.9) and
    reconstruct held-out rows; the codes have exactly k nonzeros on the variant's levels."""
    from sae import metrics as MT
    from sae import model as SM
    from sae import synth
    p, cfg, D, ev = fit(kind, signed)
    assert synth.recovered(D, np.array(p["W_dec"])) >= 0.95
    met = MT.evaluate(p, cfg, ev)
    assert met["fvu"] < fvu, met
    idx, vals, score, s = SM.encode(p, cfg, ev.x[:500])
    assert idx.shape == (500, 3) and (np.diff(idx, axis=1) > 0).all()     # k distinct latents, sorted
    if kind == "topk":
        assert (vals >= 0).all() and s is None
    else:
        allowed = {-1.0, 1.0} if kind == "trit" else {-2.0, -1.0, 1.0, 2.0}
        assert set(np.unique(vals)) <= allowed and met["exactly_k"] and met["l0"] == 3
        assert (s >= 0).all() and set(met["levels"]) <= {"1", "2"}
    np.testing.assert_allclose(np.linalg.norm(np.array(p["W_dec"]), axis=1), 1.0, atol=1e-4)


OPTIONS = [("topk", dict(select="batch"), 0.06), ("topk", dict(matryoshka=(24, 48), b_dec="median"), 0.05),
           ("trit", dict(pre_norm=True, anneal=0.5), 0.1), ("trit", dict(gain=True, resample_every=300), 0.2),
           ("trit2", dict(pre_norm=True, anneal=0.5, gain=True), 0.2), ("trit", dict(select="batch"), 0.25)]


@pytest.mark.parametrize("kind,kw,fvu", OPTIONS, ids=lambda v: str(v) if not isinstance(v, dict) else
                         "-".join(f"{k}={x}" for k, x in v.items()))
def test_sae_options_recover_synthetic_dictionary(kind, kw, fvu):
    """The options (BatchTopK, Matryoshka prefixes, geometric-median b_dec, trit's pre_norm / annealing / gain /
    resampling) still find every atom of the synthetic data; BatchTopK's inference threshold gives about k nonzeros
    per row; a save / load round trip keeps the buffers (theta, rms) and the options."""
    import tempfile
    from sae import metrics as MT
    from sae import model as SM
    from sae import synth
    p, cfg, D, ev = fit(kind, kind != "topk", steps=2000, **kw)
    # (exactly 3 atoms per row: a batch-level k only hurts the ternary codes here)
    assert synth.recovered(D, np.array(p["W_dec"])) >= (0.85 if kind != "topk" and "select" in kw else 0.95)
    met = MT.evaluate(p, cfg, ev)
    assert met["fvu"] < fvu, met
    if kw.get("select") == "batch":
        assert float(p["theta"]) > 0 and 2.5 < met["l0"] < 3.5, met
    else:
        assert met["l0"] == 3 if kind != "topk" else met["l0"] <= 3
    with tempfile.TemporaryDirectory() as td:
        SM.save(f"{td}/s.npz", p, cfg)
        q, c2, _ = SM.load(f"{td}/s.npz")
    assert c2 == cfg and set(q) == set(p)
    np.testing.assert_array_equal(SM.reconstruct(p, cfg, ev.x[:64]), SM.reconstruct(q, c2, ev.x[:64]))


def test_batch_cut_and_geometric_median():
    """BatchTopK's cut is the batch's (B k)-th largest score; Weiszfeld's geometric median ignores far outliers
    (the mean does not); an SAE saved before the options existed loads with their defaults."""
    import mlx.core as mx
    from sae import model as SM
    z = mx.random.normal((64, 16384), key=mx.random.key(1))
    for k in (8, 32):
        want = np.sort(np.array(z).reshape(-1))[-64 * k]
        assert float(SM.batch_cut(z, k)) == want
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(1000, 4)), 1e4 + rng.normal(size=(30, 4))])
    assert np.abs(SM.geometric_median(x)).max() < 0.2 and np.abs(x.mean(axis=0)).max() > 100
    cfg = SM.Config(d=4, m=8, k=2, kind="trit")
    meta = {k: v for k, v in vars(cfg).items() if k not in ("select", "gain", "pre_norm", "matryoshka")}
    assert SM.Config(**meta) == cfg


def test_sae_save_load_and_learned_scale(tmp_path):
    """save / load round trip; the learned per-token scale trains too."""
    from sae import model as SM
    from sae import synth
    from sae import train as T
    rows, _ = synth.sparse_data(4000, 16, 24, 2, signed=True, seed=3)
    p, cfg, h = T.train(rows, 16, 32, 2, kind="trit", scale="learned", steps=300, batch=128, lr=1e-3, quiet=True,
                        log_every=100)
    assert h[-1]["fvu"] < h[0]["fvu"]
    SM.save(tmp_path / "s.npz", p, cfg, dict(min_pos=1))
    q, c2, meta = SM.load(tmp_path / "s.npz")
    assert c2 == cfg and meta["min_pos"] == 1
    np.testing.assert_array_equal(SM.reconstruct(p, cfg, rows.x[:64]), SM.reconstruct(q, c2, rows.x[:64]))


def test_end_to_end_on_toy_model(toy, tmp_path):
    """A dump of the toy model (interpreter), an SAE trained on it with the CLI, its metrics, the spliced loss in the
    integer model (sae/splice.py: clean == the dump's own rows for an int32 dump), the feature report and the triadic
    export with its memory demo."""
    from sae import features as FT
    from sae import model as SM
    from sae import splice as SP
    from sae import train as T
    from sae import triadic as TR
    interp = [sys.executable, "-m", "tern", str(PROG)]
    acts(interp, toy, tmp_path / "d", "cpu", layer=0, fmt="int32", tokens=900, shard_windows=15)   # 45 windows
    T.main(["--acts", str(tmp_path / "d"), "--kind", "trit", "--m", "64", "--k", "4", "--steps", "150", "--batch",
            "128", "--lr", "3e-3", "--device", "cpu", "--min-pos", "1", "--out", str(tmp_path / "s.npz"),
            "--log-every", "50"])
    met = json.loads((tmp_path / "s.npz.metrics.json").read_text())
    assert met["l0"] == 4 and met["exactly_k"] and met["fvu"] < 1 and met["layer"] == 0
    assert "same_token" in met["overlap"] and "adjacent" in met["overlap"]
    assert len((tmp_path / "s.npz.log.jsonl").read_text().splitlines()) == 3

    SP.main(["--sae", str(tmp_path / "s.npz"), "--acts", str(tmp_path / "d"), "--windows", "6", "--exe", "interp",
             "--device", "cpu", "--mlx-device", "cpu", "--work", str(tmp_path / "w")])
    r = json.loads((tmp_path / "s.npz.splice.json").read_text())
    assert r["clean"] == r["dump"] and r["tokens"] == 120 and r["min_pos"] == 1
    assert r["sae"] != r["clean"] and r["mean_ablation"] != r["clean"] and r["loss_recovered"] is not None
    # rows below min_pos are kept: position 0 of the spliced rows is the dump's
    w = A.Dump(tmp_path / "w" / "sae")
    assert np.array_equal(w.q16(0)[w.pos(0) == 0], A.Dump(tmp_path / "d").q16(0)[w.pos(0) == 0])

    p, cfg, meta = SM.load(tmp_path / "s.npz")
    rep = FT.report(p, cfg, A.Dump(tmp_path / "d"), rows=500, n_features=6, top=3, ctx=4, min_pos=1)
    assert len(rep["features"]) == 6 and rep["rows"] == 500
    f = rep["features"][0]
    assert set(f["polarities"]) == {"+", "-"} and f["freq"] > 0
    ex = [e for pol in f["polarities"].values() for e in pol["top"]]
    assert ex and all("[[" in e["text"] for e in ex) and all(len(pol["top"]) <= 3 for pol in f["polarities"].values())
    assert FT.markdown(rep).startswith("# SAE features: trit")

    out = TR.export(p, cfg, A.Dump(tmp_path / "d"), rows=800, n_tokens=5, per_token=10, min_pos=1)
    np.savez(tmp_path / "c.npz", **out)
    c = TR.load_codes(tmp_path / "c.npz")
    assert c["n"] == 64 and c["p"] == 4 and len(c["tokens"]) == 5
    for pos, sg in c["occurrences"] + c["tokens"]:
        assert len(pos) == 4 and (np.diff(pos) > 0).all() and set(np.unique(sg)) <= {-1, 1} and sg.dtype == np.int8
    res = TR.demo(tmp_path / "c.npz")
    assert res["own_exact"] == 1.0 and 0 <= res["occurrence_exact"] <= 1


def test_topk_two_stage_selection():
    """The two-stage top-k of wide rows selects the same set as a full argpartition."""
    import mlx.core as mx
    from sae import model as SM
    z = mx.random.normal((64, 16384), key=mx.random.key(0))
    for k in (32, 64, 300):
        got = np.sort(np.array(SM.topk_idx(z, k)), axis=1)
        want = np.sort(np.argsort(-np.array(z), axis=1)[:, :k], axis=1)
        assert np.array_equal(got, want)


def test_sparse_cube_matches_dense():
    """The demo's sparse counter cube == a dense one (triadic/structured.py's C += x (x) y (x) z, top-p read)."""
    from sae import triadic as TR
    rng = np.random.default_rng(0)
    n, p = 30, 4
    code = lambda: TR.sortc(rng.choice(n, p, replace=False), rng.choice([-1, 1], p))
    facts = [(code(), code(), code()) for _ in range(40)]
    sc = TR.SparseCube(n)
    C = np.zeros((n, n, n), np.int64)
    for x, y, z in facts:
        sc.write(x, y, z)
        C[np.ix_(x[0], y[0], z[0])] += x[1][:, None, None] * y[1][None, :, None] * z[1][None, None, :]
    sc.seal()
    for x, y, _ in facts[:10]:
        r = (x[1][:, None, None] * y[1][None, :, None] * C[np.ix_(x[0], y[0])]).sum(axis=(0, 1))
        top = np.argsort(-np.abs(r), kind="stable")[:p]
        want = TR.sortc(top, np.sign(r[top]))
        got = sc.read(x, y, p)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
