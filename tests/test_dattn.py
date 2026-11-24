"""Depth attention in the integer hybrid's spec (tern/intref_hybrid.py depth_mix, Trainer(dattn=, dmix=)): the integer
mix and its backward against the float derivative, dattn=0 unchanged, and steps that train."""
import numpy as np

from tern import intref_hybrid as IH


class _C:
    H, DH = 2, 16


def _float_ref(q, k, v, srcs, G):
    f = lambda a: a.astype(float) / 4096  # noqa: E731
    N, M = q.shape[0], 1 + len(srcs)
    Ks = np.stack([f(k)] + [f(a) for a, _ in srcs]).reshape(M, N, 2, 16)
    Vs = np.stack([f(v)] + [f(b) for _, b in srcs]).reshape(M, N, 2, 16)
    qr = f(q).reshape(N, 2, 16)
    S = (qr[None] * Ks).sum(-1) / 4
    P = np.exp(S - S.max(0))
    P /= P.sum(0)
    g = G.astype(float).reshape(1, N, 2, 16)
    dP = (g * Vs).sum(-1)
    dS = P * (dP - (P * dP).sum(0)) / 4
    return (P, (P[..., None] * Vs).sum(0).reshape(N, -1), (P[..., None] * g).reshape(M, N, -1),
            (dS[..., None] * Ks).sum(0).reshape(N, -1), (dS[..., None] * qr[None]).reshape(M, N, -1))


def _close(a, b, tol=1e-3):
    assert np.linalg.norm(a - b) <= tol * np.linalg.norm(b)


def test_depth_mix_matches_float():
    rng = np.random.default_rng(0)
    N, D = 50, 32
    q, k = rng.integers(-3000, 3000, (N, D)), rng.integers(-3000, 3000, (N, D))
    v = rng.integers(-4000, 4000, (N, D))
    srcs = [(rng.integers(-3000, 3000, (N, D)), rng.integers(-4000, 4000, (N, D))) for _ in range(2)]
    G = rng.integers(-(1 << 24), 1 << 24, (N, D))
    vm, p = IH.depth_mix(q, k, v, srcs, _C)
    dv, dvs, dq, dk, dks = IH.depth_mix_bwd(G, q, k, v, srcs, p, _C)
    P, vmr, dV, dqr, dK = _float_ref(q, k, v, srcs, G)
    assert np.abs(p / 32768 - P).max() < 1e-4
    _close(vm / 4096, vmr)
    for a, b in zip([dv] + dvs, dV):
        _close(a, b)
    _close(dq, dqr)
    for a, b in zip([dk] + dks, dK):
        _close(a, b)


def test_sources():
    assert IH.dattn_sources(1, 2) == [] and IH.dattn_sources(3, 2) == [1] and IH.dattn_sources(5, 2) == [3, 1]
    assert IH.dattn_sources(4, 0) == []


def _trainer(cfg, **kw):
    rng = np.random.default_rng(3)
    V, D, NL, F = cfg.V, cfg.D, cfg.NL, cfg.F
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    return IH.Trainer(cfg, IH.from_float(cfg, np.concatenate(parts).astype(np.float32)), steps=12, warmup=2, **kw)


def test_trainer_dattn():
    cfg = IH.Cfg(40, 32, 4, 2, 6, 4, 2, 16)
    rng = np.random.default_rng(1)
    w = rng.integers(0, 40, (4, cfg.N + 1))
    runs = {}
    for name, kw in [("off", {}), ("zero", dict(dattn=0)), ("soft", dict(dattn=2)), ("unif", dict(dattn=2, dmix="uniform"))]:
        tr = _trainer(cfg, **kw)
        runs[name] = [tr.step(w[s % 4, :-1], w[s % 4, 1:])["loss"] for s in range(12)]
        runs[name + ".state"] = tr.state()
    assert runs["off"] == runs["zero"]
    for n in ("soft", "unif"):
        assert runs[n][0] != runs["off"][0]          # the mix changes the forward from step 1
        assert runs[n][-1] < runs[n][0]              # and the steps train
    a, b = runs["soft.state"], runs["off.state"]
    assert any(not np.array_equal(a[n], b[n]) for n in a if n.startswith("0.qkv"))   # layer 0 gets layer 2's gradient
