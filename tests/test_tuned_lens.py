"""The tuned lens (lens/tuned_lens.py, docs/tuned_lens.md): the float readout is the integer head, the gradient through
the final norm and head is the finite-difference one, the identity translator is the logit lens, training lowers the
KL below the logit lens', the lens is saved and found again, the CLI trains one from a text file and the server adds
it to the inspector's summary, positions and /api/tuned."""

import json
import threading
import urllib.request

import numpy as np
import pytest

from lens import inspector as I
from lens import tuned_lens as TL
from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from test_chat import post, tiny_tokenizer
from test_int_forward import random_float_model
from tern import intref as R

TEXT = ("Once upon a time there was a little cat. The cat liked to play in the sun. One day the cat saw a dog. "
        "The dog was big and the cat was small. They played in the sun all day and then went home to sleep. ") * 6


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(3, vocab=61, layers=3)))
    return path


def windows(n, T=24, V=61, seed=0):
    rng = np.random.default_rng(seed)
    return [list(rng.integers(0, V, T)) for _ in range(n)]


def test_readout_is_the_integer_head(model):
    """The float64 final norm + tied head reads the inspector's logit lens (the integer head) to within its int8
    quantization, on every layer."""
    b = RefBackend(model)
    ro = TL.readout(b)
    tr = I.trace(b, windows(1, 30)[0])
    for l in range(tr.n_layers):
        z = tr.lens[l]
        assert np.abs(ro.logits(tr.x[l + 1]) - z).max() < 0.02 * np.abs(z).max()
        assert (ro.logits(tr.x[l + 1]).argmax(-1) == z.argmax(-1)).mean() > 0.9


def test_readout_hybrid(tmp_path):
    """The same for the integer hybrid (E rows times their scales E.e, gain gf)."""
    from tern import intref_hybrid as IH
    cfgv = [70, 32, 2, 2, 6, 1, 1, 16]
    V, D, NL, H, F = cfgv[:5]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(tmp_path / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = tmp_path / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    b = HybridRefBackend(d)
    ro = TL.readout(b)
    tr = I.trace(b, [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18])
    for l in range(tr.n_layers):
        z = tr.lens[l]
        assert np.abs(ro.logits(tr.x[l + 1]) - z).max() < 0.03 * np.abs(z).max() + 1e-3
    assert TL.lens_path(d) == d / TL.FILE


@pytest.mark.parametrize("kind", ["full", "lowrank", "diag"])
def test_gradient_finite_differences(kind):
    """loss_grad's gradient (through the RMSNorm and the head) and the translators' parameter gradients equal central
    differences of the loss."""
    rng = np.random.default_rng(1)
    N, D, V = 5, 7, 11
    ro = TL.Readout(rng.uniform(0.5, 1.5, D), rng.normal(0, 1, (V, D)), eps=1e-3)
    h = rng.normal(0, 1.3, (N, D))
    logp = TL.log_softmax(rng.normal(0, 2, (N, V)))
    tr = TL.Translator(D, kind, rank=3, scale=1.7, rng=rng)
    for k in tr.p:
        tr.p[k] += rng.normal(0, 0.1, tr.p[k].shape)
    loss, g = TL.loss_grad(ro, h, logp)
    eps = 1e-6
    num = np.zeros_like(h)
    for i in np.ndindex(h.shape):
        e = np.zeros_like(h)
        e[i] = eps
        num[i] = (TL.loss_grad(ro, h + e, logp)[0] - TL.loss_grad(ro, h - e, logp)[0]) / (2 * eps)
    assert np.allclose(g, num, atol=1e-7, rtol=1e-5)
    f = lambda: TL.loss_grad(ro, tr(h), logp)[0]                  # noqa: E731
    grads = tr.grads(h, TL.loss_grad(ro, tr(h), logp)[1])
    for k, v in tr.p.items():
        for i in list(np.ndindex(v.shape))[:40]:
            old = v[i]
            v[i] = old + eps
            up = f()
            v[i] = old - eps
            down = f()
            v[i] = old
            assert abs(grads[k][i] - (up - down) / (2 * eps)) < 1e-6 + 1e-5 * abs(grads[k][i]), (k, i)
    assert np.allclose(tr(h), h @ tr.A().T + tr.b())


def test_identity_is_the_logit_lens(model):
    """The untrained lens (A = I, b = 0) reads what the logit lens reads: the same top token almost everywhere and the
    same KL to the final distribution to 1e-2."""
    b = RefBackend(model)
    X, Z, lens_kl = TL.collect(b, windows(4))
    ident = TL.TunedLens.identity(X.shape[0], TL.readout(b))
    assert np.allclose(TL.evaluate(ident, X, Z), lens_kl / X.shape[1], atol=1e-2)
    tr = I.trace(b, windows(1)[0])
    for l in range(tr.n_layers):
        assert (ident.logits(l, tr.x[l + 1]).argmax(-1) == tr.lens[l].argmax(-1)).mean() > 0.9


@pytest.mark.parametrize("kind,rank,lr", [("full", 0, 3e-3), ("lowrank", 8, 1e-2), ("diag", 0, 1e-2)])
def test_training_beats_the_logit_lens(model, kind, rank, lr):
    """On its training windows the tuned lens' KL is below the logit lens' on every layer but the last (where the
    logit lens is the model's output, and the tuned lens stays within the float readout's error of it); training is
    deterministic per seed."""
    b = RefBackend(model)
    X, Z, lens_kl = TL.collect(b, windows(8))
    logit = lens_kl / X.shape[1]
    lens = TL.train(TL.readout(b), X, Z, steps=60, lr=lr, batch=128, seed=3, kind=kind, rank=rank)
    tuned = TL.evaluate(lens, X, Z)
    assert np.all(tuned[:-1] < 0.8 * logit[:-1]), (tuned, logit)
    assert logit[-1] == 0 and tuned[-1] < 1e-2
    again = TL.train(TL.readout(b), X, Z, steps=60, lr=lr, batch=128, seed=3, kind=kind, rank=rank)
    assert np.array_equal(lens.A, again.A) and np.array_equal(lens.b, again.b)


def test_save_load(model, tmp_path):
    b = RefBackend(model)
    assert TL.load(model) is None and TL.for_backend(b) is None
    X, Z, _ = TL.collect(b, windows(2))
    lens = TL.train(TL.readout(b), X, Z, steps=5, seed=1)
    lens.meta.update(model=model.name, tokens=int(X.shape[1]), kl_logit=[1.0, 0.5, 0.0], kl_tuned=[0.5, 0.2, 0.0])
    lens.save(TL.lens_path(model))
    got = TL.load(model)
    assert got.n_layers == 3 and got.meta["tokens"] == X.shape[1]
    assert np.allclose(got.A, lens.A, atol=1e-6) and np.allclose(got.b, lens.b, atol=1e-6)
    h = X[1, :5].astype(np.float64)
    assert np.allclose(got.logits(1, h), lens.logits(1, h), atol=1e-4)
    assert TL.for_backend(b) is not None
    # another model in the same directory (its name), or the same file retrained (its head), has none
    other = tmp_path / "other.npz"
    np.savez(other, **R.quantize_model(random_float_model(4, vocab=61, layers=3)))
    assert TL.load(other) is None
    np.savez(model, **R.quantize_model(random_float_model(5, vocab=61, layers=3)))
    assert TL.load(model) is None


def test_cli_text(tmp_path, capsys):
    """python -m lens.tuned_lens train --text: trains on the text's windows, prints the held-out KL table, saves
    <model dir>/tuned_lens.npz; show prints the table."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    path = tmp_path / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    (tmp_path / "story.txt").write_text(TEXT)
    assert TL.main(["train", "--model", str(path), "--text", str(tmp_path / "story.txt"), "--tokenizer",
                    str(tmp_path / "tok.json"), "--windows", "6", "--len", "16", "--steps", "20"]) == 0
    out = capsys.readouterr().out
    assert "logit lens  tuned lens" in out and (tmp_path / TL.FILE).exists()
    lens = TL.load(path)
    assert lens.meta["tokens"] == 6 * 16 and len(lens.meta["kl_tuned"]) == 2 and lens.meta["source"] == "text story.txt"
    TL.main(["show", "--model", str(path)])
    t = json.loads(capsys.readouterr().out)
    assert t["available"] and [r["layer"] for r in t["layers"]] == [0, 1] and t["kind"] == "full"


def test_server_tuned(tmp_path):
    """With a tuned lens next to the model: /api/inspect's layers carry tuned_top / tuned_p / tuned_next_p (with
    their pieces), /api/inspect/pos carries `tuned` (top 8 per layer), /api/tuned the KL table; without one, none of
    them and available false."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    path = tmp_path / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(path), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    get = lambda p: json.loads(urllib.request.urlopen(base + p).read())          # noqa: E731
    try:
        assert get("/api/tuned")["available"] is False
        s = json.loads(post(base + "/api/inspect", {"text": "the cat"}))
        assert "tuned_p" not in s["layers"][0] and "tuned_lens" not in s
        assert "tuned" not in get(f"/api/inspect/pos?trace={s['trace']}&pos=1")
        b = chat.get()
        X, Z, k = TL.collect(b, windows(4, 16, tok.vocab))
        lens = TL.train(TL.readout(b), X, Z, steps=10)
        lens.meta.update(model=path.name, tokens=int(X.shape[1]), kl_logit=(k / X.shape[1]).tolist(),
                         kl_tuned=TL.evaluate(lens, X, Z).tolist())
        lens.save(TL.lens_path(path))
        t = get("/api/tuned")
        assert t["available"] and len(t["layers"]) == 2 and t["layers"][0]["tuned_kl"] == lens.meta["kl_tuned"][0]
        s = json.loads(post(base + "/api/inspect", {"text": "the cat sat"}))
        T = len(s["tokens"])
        for l, Ly in enumerate(s["layers"]):
            assert len(Ly["tuned_top"]) == len(Ly["tuned_p"]) == len(Ly["tuned_next_p"]) == T
            assert Ly["tuned_next_p"][-1] is None and all(0 < p <= 1 for p in Ly["tuned_p"])
            assert all(str(i) in s["pieces"] for i in Ly["tuned_top"])
        tr = chat.trace(s["trace"])
        p = TL.np.exp(TL.log_softmax(lens.logits(0, tr.x[1])))
        assert np.allclose(s["layers"][0]["tuned_p"], p.max(-1), atol=1e-4)
        assert s["tuned_lens"]["tokens"] == X.shape[1]
        d = get(f"/api/inspect/pos?trace={s['trace']}&pos=2")
        assert len(d["tuned"]) == 2 and all(len(r) == TL.POS_TOP for r in d["tuned"])
        assert d["tuned"][0][0][0] == s["layers"][0]["tuned_top"][2]
        assert all(str(i) in d["pieces"] for r in d["tuned"] for i, _ in r)
    finally:
        httpd.shutdown()
