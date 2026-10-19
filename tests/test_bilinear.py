"""bilinear/ (docs/bilinear.md): the triadic FFN read as a bilinear form, on tiny random hybrid checkpoints.

The hooked forward is the training forward bit for bit; u . y = sqrt(D0) a^T M_u b^ (up to the cube's roundings: its
units' rshr and the Q16 output); the exact pair attribution sums to the cube's accumulator projection and, with its
rounding term, to the actual output bit for bit; the SVD view sums to the bilinear form; an ablation of all of M_u's
singular pairs removes the FFN's output along u; the global spectra and the CLI run."""

import json
import subprocess
import sys

import numpy as np
import pytest

from bilinear import core as BC
from bilinear import validate as BV
from test_dla import hybrid_ckpt
from tern import intref_hybrid_decode as HD

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 2]


@pytest.fixture(scope="module", params=[(1, 127, 0), (4, 45, 0), (1, 127, 24)])
def model(request, tmp_path_factory):
    kvq, cq, d0 = request.param
    d = hybrid_ckpt(tmp_path_factory.mktemp("bil"), kvq=kvq, cq=cq)
    if d0:
        cfgv = list(np.load(d.parent / "cfg.npy"))
        cfgv += [127] * (9 - len(cfgv)) + [0] * (10 - max(len(cfgv), 9)) + [d0]
        np.save(d.parent / "cfg.npy", np.array(cfgv[:11], np.int64))
    return BC.Model.load(d, tokenizer=False)


def test_forward_is_the_training_forward(model):
    lg, _, _ = model.forward(IDS)
    ref = HD.train_logits(model.cfg, model.par, IDS)
    assert np.array_equal(lg, ref)
    last, _, _ = model.forward(IDS, rows=[len(IDS) - 1])
    assert np.array_equal(last[0], ref[-1])


def test_M_u_identity(model):
    rng = np.random.default_rng(0)
    _, tapes, _ = model.forward(IDS, keep=True)
    for l in range(model.NL):
        u = rng.standard_normal(model.D)
        L = tapes[l]
        a, b = model.code_values(L)
        M = BC.M_u(model, l, u)
        bil = model.sqd * np.einsum("ti,ij,tj->t", a, M, b)
        # the same through the full cube in real arithmetic: sqrt(D0) C (a (x) b)
        C = model.C(l)
        pair = (a[:, :, None] * b[:, None, :]).reshape(len(IDS), -1)
        assert np.allclose(bil, model.sqd * (pair @ C.T) @ u, rtol=1e-10, atol=1e-10)
        # and the model's integer output (Q16): only the cube's roundings apart
        act = (L["y"] / 65536.0) @ u
        tol = 1e-4 * (np.abs(L["y"] / 65536.0) @ np.abs(u)) + np.abs(u).sum() / 65536.0
        assert np.all(np.abs(act - bil) <= tol), (act, bil)


def test_pair_attribution_exact(model):
    rng = np.random.default_rng(1)
    _, tapes, _ = model.forward(IDS, keep=True)
    for l in range(model.NL):
        for t in (0, 4, len(IDS) - 1):
            u = rng.standard_normal(model.D)
            ui, _ = BC.int_direction(u)
            L = dict(tapes[l], layer=l)
            c, P, R, A = BC.pair_attribution(model, L, t, ui)
            assert len(c) == model.F ** 2
            assert sum(c) == P and A * (1 << 22) == P + R               # bit for bit (also asserted inside)
            assert abs(R) <= (1 << 21) * int(np.abs(ui).sum())
            # P is the exact projection of the accumulator: sum_d u_d acc_d mult_d
            assert P == sum(int(x) * int(a) * int(m) for x, a, m in zip(ui, L["acc"][t], L["mult"][t]))
    r = BC.attribute(model, IDS, 1, rng.standard_normal(model.D), pos=-1, top=5, tapes=tapes)
    assert r["exact"] and len(r["pairs"]) == 5
    assert abs(sum(r["row_marginal"]) - r["value"]) <= 1e-9 * (1 + abs(r["value"]))
    # the weight-based (SVD) view of the same value: sqrt(D0) a^T M_u b^ = sum over singular components
    assert r["svd_view"]["total"] == pytest.approx(r["value"], rel=1e-3, abs=1e-3)
    c = r["concentration"]
    assert 1 <= c["abs_n50"] <= c["abs_n90"] <= model.F ** 2


def test_concentration():
    c = BC.concentration([10, -2, 1, 1, 0])
    assert c["abs_n50"] == 1 and c["net_n50"] == 1 and c["net_n90"] == 1 and c["n_nonzero"] == 4
    c = BC.concentration([4, 4, 4, -6, 2])
    assert c["net_n50"] == 1 and c["net_n90"] == 2 and c["cancel"] == pytest.approx(20 / 8)


def test_svd_and_labels(model):
    u = model.logit_direction(7)
    r = BC.svd_pairs(model, 0, u, top=2, n_labels=3)
    M = BC.M_u(model, 0, u)
    assert r["fro"] == pytest.approx(np.linalg.norm(M))
    assert r["sigma1"] == pytest.approx(np.linalg.svd(M, compute_uv=False)[0])
    assert np.allclose((r["U"] * r["S"]) @ r["Vt"], M)
    p = r["pairs"][0]
    assert len(p["a_tokens"]["+"]) == 3 and p["a_tokens"]["+"][0]["cos"] >= p["a_tokens"]["-"][0]["cos"]
    st = BC.spectrum_stats(r["S"] ** 2)
    assert 1 <= st["eff_rank"] <= model.F and st["rank50"] <= st["rank90"] <= st["rank99"] <= model.F
    w = BC.weight_analysis(model, u, top=1)
    assert len(w) == model.NL and json.dumps(w)


def test_global_structure(model):
    g = BC.global_structure(model, 0)
    for mode, n in (("mode_d", model.D), ("mode_a", model.F), ("mode_b", model.F)):
        assert g[mode]["n"] == n and 1 <= g[mode]["eff_rank"] <= n
        assert list(g[mode]["energy_top"].values()) == sorted(g[mode]["energy_top"].values())
    # the three unfoldings hold the same energy
    C = model.C(0)
    assert g["fro"] == pytest.approx(np.linalg.norm(C))
    rb = BC.random_baseline(model.D, model.F)
    assert rb["mode_d"]["eff_rank"] > 0.5 * model.D


def test_ablation_hooks(model):
    """Removing all F singular pairs of M_u at a layer removes that layer's output along u (up to Q16 rounding); the
    random components of the baseline carry exactly their share a^T M_u b of M_u."""
    u = model.logit_direction(3)
    l = 1
    _, tapes, _ = model.forward(IDS, keep=True)
    comps = BV.top_components(model, {l: u}, model.F)
    hk = BV.hooks(model, u, comps)
    seen = {}

    def spy(ll, L):
        dy = hk[ll](ll, L)
        seen["y"] = (L["y"] + dy) / 65536.0
        return dy

    model.forward(IDS, hooks={l: spy})
    y0 = tapes[l]["y"] / 65536.0
    tol = 1e-4 * (np.abs(y0) @ np.abs(u)) + np.abs(u).sum() / 65536.0
    assert np.all(np.abs(seen["y"] @ u) <= tol)
    assert np.abs(tapes[l]["y"] / 65536.0 @ u).max() > 10 * np.abs(u).sum() / 65536.0
    rnd = BV.random_components(model, {l: u}, 3, np.random.default_rng(0))
    M = BC.M_u(model, l, u)
    for s, a, b in rnd[l]:
        assert s == pytest.approx(a @ M @ b) and np.linalg.norm(a) == pytest.approx(1)
    # a hook that changes nothing leaves the logits bit for bit
    lg, _, _ = model.forward(IDS, hooks={l: lambda ll, L: None})
    assert np.array_equal(lg, HD.train_logits(model.cfg, model.par, IDS))


def test_cli(tmp_path):
    ckpt = str(hybrid_ckpt(tmp_path))
    out = tmp_path / "w.json"
    run = lambda *a: subprocess.run([sys.executable, "-m", "bilinear", *a], capture_output=True, text=True)  # noqa
    r = run("weights", ckpt, "--token", "7", "--top", "1", "--json", str(out))
    assert r.returncode == 0, r.stderr
    assert len(json.loads(out.read_text())["layers"]) == 2
    r = run("attrib", ckpt, "--ids", "0,5,9,3", "--token", "7", "--layer", "0")
    assert r.returncode == 0 and "exact" in r.stdout, r.stderr
    r = run("global", ckpt, "--layers", "0")
    assert r.returncode == 0 and "random" in r.stdout, r.stderr
