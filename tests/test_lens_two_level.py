"""The lens on a two-level-head model with quantized queries and YaRN tables (the next6 shape, tiny): every tool's
forward is tern/intref_hybrid.py Trainer.forward's (q_quant after RoPE with q's YaRN table), and what it reads as
logits is the exact two-level log-probability (tern/intref_head2.py: logprobs = logprob of every token). Each test runs
twice: without and with local / global attention (window.npy: local heads of windows 3 and 5 plus a sink; every tool's
attention is the layer's windowed one, IH.ckpt_lcfg)."""

import numpy as np
import pytest

from chat.engine import HybridRefBackend
from lens import attribution as A
from lens import dictionaries as Dm
from lens import dla as DLA
from lens import head_survey as HS
from lens import inspector as I
from lens import neuron_graph as NG
from lens import numerics as NU
from lens import patching as P
from lens import sinks as S
from lens import tuned_lens as TL
from lens import weak as W
from tern import intref_head2 as H2
from tern import intref_hybrid as IH

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4, 50, 8]
V, NGR, D, NL, F, QL = 96, 8, 32, 2, 6, 4


WINDOW = IH.window_layout(NL, 2, heads=[[3, 0], [5, 2]], sinks=1)


@pytest.fixture(scope="module", params=["global", "window"])
def ckpt(tmp_path_factory, request):
    """RUN/cfg.npy with NG, groups.npy, qlevels.npy (two trits) and rope.npy (YaRN over T0 = 8 to 32), RUN/step_00001;
    "window": RUN/window.npy too."""
    run = tmp_path_factory.mktemp("lens2")
    if request.param == "window":
        np.save(run / "window.npy", WINDOW)
    cfgv = [V, D, NL, 2, F, 4, 1, 16, 127, 0, D, NGR]
    rng = np.random.default_rng(7)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.3, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    groups = H2.balanced_groups(V, NGR, rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    par["grp"] = rng.integers(-32512, 32513, (NGR, D))
    par["grp.e"] = par["E.e"][:NGR] * 2
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    np.save(run / "groups.npy", groups)
    np.save(run / "qlevels.npy", np.array([QL], np.int64))
    np.save(run / "rope.npy", np.array([8, 32], np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


@pytest.fixture(scope="module")
def backend(ckpt):
    return HybridRefBackend(ckpt)


def spec(cfg, par, ids, qlevels=None, window="ckpt"):
    """Trainer.forward with the checkpoint's yarn / groups / qlevels / windows: (flat logits, group scores, log p) Q16."""
    T = len(ids)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=cfg.NG)
    L, t0 = cfg.yarn
    tr = IH.Trainer(c, par, yarn=L, yarn_t0=t0, groups=cfg.groups, qlevels=cfg.qlevels if qlevels is None else qlevels,
                    window=cfg.window if window == "ckpt" else window)
    f = tr.forward(np.asarray(ids, np.int64), np.zeros(T, np.int64))
    return f["logits"], f["gl"], f, H2.logprobs(f["gl"], f["logits"], cfg.groups)


def test_logprobs_are_logprob(backend):
    cfg, par = backend.cfg, backend.par
    assert cfg.NG == NGR and cfg.qlevels == QL and cfg.yarn == (32, 8)
    lg, gl, _, lp = spec(cfg, par, IDS)
    for v in range(0, V, 7):
        assert np.array_equal(lp[:, v], H2.logprob(gl, lg, np.full(len(IDS), v), cfg.groups))
    p = H2.full_dist(gl, lg, cfg.groups) / 2.0 ** 30
    assert np.abs(np.exp(lp / 65536.0) - p).max() < 1e-3
    # the queries' quantization and the YaRN tables change the model: the test sees both
    assert not np.array_equal(spec(cfg, par, IDS, qlevels=0)[3], lp)
    if cfg.window is not None:             # (and the windows)
        assert np.array_equal(cfg.window, WINDOW) and not np.array_equal(spec(cfg, par, IDS, window=None)[3], lp)


def test_trace(backend):
    cfg, par = backend.cfg, backend.par
    lg, gl, f, lp = spec(cfg, par, IDS)
    tr = I.trace(backend, IDS)
    assert tr.head == "two-level" and tr.qlevels == QL
    assert np.array_equal(np.rint(tr.logits * 65536).astype(np.int64), lp)
    assert np.array_equal(np.rint(tr.lens[-1] * 65536).astype(np.int64), lp)
    assert np.array_equal(np.rint(tr.scores * 65536).astype(np.int64), lg + gl[:, cfg.groups])
    for l, Ly in enumerate(f["layers"]):
        c = IH.ckpt_lcfg(cfg, IH.Cfg(V, D, NL, 2, F, 4, 1, len(IDS), D0=D), l)
        assert np.array_equal(tr.attn[l], IH.probs(Ly["q"], Ly["k"], c)[0] / 2.0 ** 15)
    s = tr.summary(lambda ids: [str(i) for i in ids])
    assert s["head"] == "two-level" and abs(sum(p for _, p in s["positions"][0]["top"])) <= 1 + 1e-3


def test_patching_and_weak(backend):
    cfg, par = backend.cfg, backend.par
    rows = [IDS, IDS[::-1]]
    want = [spec(cfg, par, r)[3] for r in rows]
    lg, rec = P.reference(backend).forward(np.array(rows), record=True)
    for k in range(2):
        assert np.array_equal(lg[k], want[k])
    ref = W.HybridRefH(cfg, par)
    lg2, _ = ref.forward(np.array(rows))
    assert np.array_equal(lg2, lg)
    out = P.ablate(backend, IDS, "0.attn")
    assert out["base"]["top"] and out["kl"] >= 0
    sw = P.patch_sweep(backend, IDS, IDS[:5] + [2] + IDS[6:], kinds=("resid",))
    assert np.isfinite(np.asarray(sw["maps"]["resid"]["data"], float)).all()


def test_dictionaries_and_neuron_ablation(backend):
    cfg, par = backend.cfg, backend.par
    lp = spec(cfg, par, IDS)[3]
    got = Dm.spliced_logits(backend, IDS, "resid.0", lambda x: x)
    assert np.array_equal(np.rint(got * 65536).astype(np.int64), lp)
    got = NG.ablate(backend, IDS, {})
    assert np.array_equal(np.rint(got * 65536).astype(np.int64), lp)
    U = Dm.unembed(backend)
    tr = I.trace(backend, IDS)
    fq_real = tr.x[-1]                     # the head rows are s_v's: E_v + G_g(v)
    G = IH.w8(par["grp"]) * (par["grp.e"] / 2.0 ** 32)[:, None]
    E = IH.w8(par["E"]) * (par["E.e"] / 2.0 ** 32)[:, None]
    assert np.allclose(U, E + G[cfg.groups]) and fq_real.shape[1] == D


def test_head_survey(backend, ckpt):
    m = HS.HybridModel(ckpt)
    Pr = m.attention(IDS)
    tr = I.trace(backend, IDS)
    for l in range(NL):
        assert np.allclose(Pr[l], tr.attn[l])


def test_dla(backend):
    tr = I.trace(backend, IDS)
    for pos in (3, len(IDS) - 1):
        out = DLA.dla(backend, tr, pos)
        assert out["head"].startswith("two-level")
        assert abs(out["error"]) <= out["bound"] + 1e-9
        assert abs(out["actual"] - tr.scores[pos][out["target"]["id"]]) < 1e-12
        assert out["target"]["id"] == int(np.argmax(tr.logits[pos]))
        for p in out["parts"]:
            if p["kind"] == "attn":
                assert abs(p.get("heads_error", 0)) < 1e-2


def test_graphs(backend):
    tr = I.trace(backend, IDS)
    lin = A.linearize(backend, IDS)
    assert np.allclose(lin.logits(), tr.scores, atol=0.05 * np.abs(tr.scores).max())
    g = NG.neuron_graph(backend, IDS)
    assert g["target"]["head"] == "two-level"
    st = g["stats"]
    assert abs(st["head_gap"]) < 0.05 * max(1.0, abs(st["true_value"]))


def test_numerics_and_sinks(backend):
    tr = I.trace(backend, IDS)
    out = NU.numerics(backend, IDS)
    assert out["kv"]["qlevels"] == QL and all("q" in L for L in out["kv"]["layers"])
    assert any(s["name"] == "group_logits" for s in out["sites"])
    lg, P_ = NU.forward_hybrid(backend.cfg, backend.par, IDS)
    assert np.array_equal(lg, spec(backend.cfg, backend.par, IDS)[0])
    assert len(S.sinks(tr)["heads"]) == NL * 2


def test_tuned_lens_readout(backend):
    tr = I.trace(backend, IDS)
    ro = TL.readout(backend)
    assert ro.G is not None
    z = ro.logits(tr.x[-1])
    assert np.abs(np.exp(TL.log_softmax(z)) - np.exp(tr.logits)).max() < 0.02
    # loss_grad's gradient through the two-level head, against finite differences
    rng = np.random.default_rng(0)
    h = np.asarray(tr.x[1][:4], np.float64) + rng.normal(0, 0.05, (4, D))
    lp = tr.logits[:4]
    _, g = TL.loss_grad(ro, h, lp)
    for _ in range(4):
        i, j = rng.integers(4), rng.integers(D)
        e = np.zeros_like(h)
        e[i, j] = 1e-5
        fd = (TL.loss_grad(ro, h + e, lp)[0] - TL.loss_grad(ro, h - e, lp)[0]) / 2e-5
        assert abs(fd - g[i, j]) < 1e-5 + 1e-3 * abs(fd)
