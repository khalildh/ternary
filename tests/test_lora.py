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
