"""The trained cross-model NLA (lens/nla_train.py, nla/mlx_nla.py, docs/nla_train.md).

numpy (always): FVE, GRPO's group-normalized advantages, the clipped objective's gradient sign and clipping, the KL
estimators, the reward, batching and padding, the adapter's shapes, claim flips, diversity, the grounding summary, the
explanations.jsonl selection and the data built from a model's traces.
MLX (skipped without MLX and mlx-lm): a tiny random-init reader through SFT (losses fall), GRPO (finite rewards),
save / load, load_trained(...).verbalize / reconstruct shapes, the CLI and the server endpoint."""

import json
import threading
import urllib.error

import numpy as np
import pytest

from lens import nla_train as N
from chat.engine import RefBackend
from test_chat import post, tiny_tokenizer
from test_int_forward import random_float_model
from tern import intref as R

TEXT = ("Once upon a time there was a little cat. The cat liked to play in the sun. One day the cat saw a dog. "
        "The dog was big and the cat was small. They played in the sun all day and then went home to sleep. ") * 6

mlx = pytest.mark.skipif(not N.mlx_available(), reason="needs MLX and mlx-lm")


# ------------------------------------------------------------------ numpy

def test_fve():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 8))
    mean = a.mean(0)
    assert N.fve(a, a, mean) == pytest.approx(1.0)
    assert N.fve(np.broadcast_to(mean, a.shape), a, mean) == pytest.approx(0.0)
    noisy = a + 0.1 * rng.normal(size=a.shape)
    f = N._fve_local(noisy, a, mean)
    assert 0.9 < f < 1.0 and N.fve(noisy, a, mean) == pytest.approx(f)
    rows = N.fve_rows(noisy, a, mean)
    assert rows.shape == (20,) and N.fve_rows(noisy[3], a[3], mean) == pytest.approx(rows[3])
    assert N.fve(noisy[3], a[3], mean) == pytest.approx(rows[3])            # one vector: the same per vector
    assert N.fve_rows(2 * a - mean, a, mean) == pytest.approx(np.zeros(20))  # |a - a_hat| = |a - mean|


def test_grpo_advantages():
    r = np.array([[1.0, 2.0, 3.0, 6.0], [0.5, 0.5, 0.5, 0.5], [-1.0, 1.0, -1.0, 1.0]])
    A = N.grpo_advantages(r)
    assert A.shape == r.shape
    assert np.allclose(A.mean(1), 0, atol=1e-9)
    assert np.allclose(A[[0, 2]].std(1), 1, atol=1e-4)
    assert np.all(A[1] == 0)                                    # no signal in a group of equal rewards
    assert np.argmax(A[0]) == 3 and np.allclose(A[2], [-1, 1, -1, 1], atol=1e-4)


def _grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def test_clipped_loss_gradient_sign_and_clipping():
    old = np.log(np.full((2, 3), 0.3))
    mask = np.array([[1, 1, 1], [1, 1, 0]], np.float64)
    adv = np.array([1.0, -2.0])
    # at the sampling policy (ratio 1): loss = -(sum_t A mask) / sum mask, gradient -A / sum mask per real token
    assert N.clipped_pg_loss(old, old, adv, mask) == pytest.approx(-(3 * 1 - 2 * 2) / 5)
    g = _grad(lambda lp: N.clipped_pg_loss(lp, old, adv, mask), old.copy())
    assert np.all(g[0] < 0)                     # A > 0: raising the tokens' log-probability lowers the loss
    assert np.all(g[1, :2] > 0) and g[1, 2] == 0  # A < 0: lowering it does; the padding has no gradient
    assert np.allclose(g[0], -1 / 5) and np.allclose(g[1, :2], 2 / 5)
    # clipped: ratio above 1 + eps with A > 0, or below 1 - eps with A < 0: no gradient
    lp = old.copy()
    lp[0] += 0.5                                  # ratio e^0.5 > 1.2
    lp[1] -= 0.5                                  # ratio e^-0.5 < 0.8
    g = _grad(lambda x: N.clipped_pg_loss(x, old, adv, mask, clip=0.2), lp)
    assert np.allclose(g, 0)
    # the other side is not clipped (the pessimistic min keeps the unclipped term)
    lp = old.copy()
    lp[0] -= 0.5
    g = _grad(lambda x: N.clipped_pg_loss(x, old, adv, mask, clip=0.2), lp)
    assert np.all(g[0] < 0)


def test_kl_estimators():
    rng = np.random.default_rng(1)
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.2, 0.3, 0.5])
    kl = float((p * np.log(p / q)).sum())
    x = rng.choice(3, size=(200000, 1), p=p)
    lp, lq, m = np.log(p)[x], np.log(q)[x], np.ones((200000, 1))
    for kind in ("k1", "k3"):
        k = N.kl_estimate(lp, lq, m, kind)
        assert k.shape == (200000,) and k.mean() == pytest.approx(kl, rel=0.03)
    assert np.all(N.kl_estimate(lp, lq, m, "k3") >= 0)
    assert np.allclose(N.kl_estimate(lp, lp, m, "k3"), 0)
    two = N.kl_estimate(np.log([[0.5, 0.5]]), np.log([[0.25, 0.25]]), np.array([[1.0, 0.0]]), "k1")
    assert two == pytest.approx([np.log(2)])                   # masked tokens do not count
    with pytest.raises(ValueError):
        N.kl_estimate(lp, lq, m, "k2")


def test_rewards():
    r = N.rewards([0.5, -5.0, 0.9], [10, 10, 64], [0.0, 0.0, 1.0], 64, len_penalty=0.1, beta=0.5)
    assert r == pytest.approx([0.5 - 0.1 * 10 / 64, -1.0 - 0.1 * 10 / 64, 0.9 - 0.1 - 0.5])


def test_batching():
    rng = np.random.default_rng(0)
    it = N.minibatches(10, 4, rng)
    seen = np.concatenate([next(it) for _ in range(5)])                 # 20 rows: two epochs exactly
    assert len(seen) == 20 and sorted(seen[:10]) == list(range(10)) and sorted(seen[10:]) == list(range(10))
    assert len(next(N.minibatches(3, 8, rng))) == 3
    ids, mask = N.pad([[5, 6, 7], [1], []], pad_id=9)
    assert ids.tolist() == [[5, 6, 7], [1, 9, 9], [9, 9, 9]] and mask.sum(1).tolist() == [3, 1, 0]
    assert ids.dtype == np.int32 and mask.dtype == np.float32
    assert N.pad([[1, 2, 3]], length=2)[0].tolist() == [[1, 2]]
    assert N.truncate_at_eos([4, 5, 0, 0, 0], {0}) == [4, 5, 0] and N.truncate_at_eos([4, 5], {0}) == [4, 5]


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_adapter_shapes(kind):
    D, E, k = 12, 32, 3
    sh = N.adapter_shapes(kind, D, E, k, hidden=20)
    p = N.adapter_init(sh, np.random.default_rng(0))
    assert {n: v.shape for n, v in p.items()} == sh
    if kind == "linear":
        assert sh == {"w": (D, k * E), "b": (k * E,)}
    else:
        assert sh["w1"] == (D, 20) and sh["w2"] == (20, k * E)
    z = np.random.default_rng(1).normal(size=(5, D))
    out = N.adapter_apply(p, z, k, emb_rms=2.0)
    assert out.shape == (5, k, E)
    assert np.allclose(out, 2.0 * N.adapter_apply(p, z, k, emb_rms=1.0))
    assert np.allclose(out[1], N.adapter_apply(p, z[1:2], k, emb_rms=2.0)[0])       # row by row
    if kind == "linear":
        assert 1.0 < np.sqrt((out ** 2).mean()) < 3.0      # unit-variance z -> soft tokens about emb_rms in size
    with pytest.raises(ValueError):
        N.adapter_shapes("conv", D, E, k)


def test_normalize():
    rng = np.random.default_rng(0)
    a = rng.normal(3, 2, size=(50, 4))
    a[:, 2] = 7.0                                                        # a constant dimension
    mean, std = a.mean(0), N.std_floor(a.std(0))
    assert std[2] > 0
    z = N.normalize(a, mean, std)
    assert np.allclose(N.denormalize(z, mean, std), a) and np.allclose(z[:, [0, 1, 3]].std(0), 1)


def test_flip_claim():
    rng = np.random.default_rng(0)
    t, rule = N.flip_claim("The current token is ' cat' and next ' sat'.", pool=[" cat", " dog"], rng=rng)
    assert rule == "quote" and t == "The current token is ' dog' and next ' sat'."
    t, rule = N.flip_claim("A positive mood at the start of a story.")
    assert rule == "antonym" and t == "A negative mood at the start of a story."
    t, rule = N.flip_claim("High tension.")
    assert t == "Low tension."
    t, rule = N.flip_claim("The model predicts a name here.")
    assert rule == "negation" and t == "The model does not predict a name here."
    assert N.flip_claim("Story about cats and dogs.") == (None, None)
    assert N.flip_claim("Only 'x' quoted", pool=["x"])[1] != "quote"     # nothing else to put there


def test_diversity_and_degenerate():
    assert N.is_degenerate("") and N.is_degenerate("cat cat") and N.is_degenerate("the the the the dog")
    assert N.is_degenerate("a b c a b c a b c a b c")
    assert not N.is_degenerate("The current token is a noun after an article.")
    d = N.diversity(["a b c d", "a b c d", "x y z w"])
    assert d["unique"] == pytest.approx(2 / 3) and d["degenerate"] == 0
    assert d["distinct1"] == pytest.approx(8 / 12)


def test_grounding():
    g = N.grounding([0.5, 0.5, 0.5, 0.2], [0.1, 0.49, None, 0.3], thresh=0.02)
    assert g["flippable"] == 3 and g["grounded"] == pytest.approx(1 / 3)
    assert g["mean_drop"] == pytest.approx((0.4 + 0.01 - 0.1) / 3)
    assert N.grounding([0.1], [None])["grounded"] is None


def test_notes(tmp_path):
    m = tmp_path / "m.npz"
    d = N.nla_dir(m)
    d.mkdir()
    recs = [{"ids": [0, 1, 2], "pos": 2, "layer": 1, "explanation": "template", "fve": 0.6, "source": "template"},
            {"ids": [0, 1, 2], "pos": 2, "layer": 1, "explanation": "claude low", "fve": 0.1, "source": "claude"},
            {"ids": [0, 1, 2], "pos": 2, "layer": 1, "explanation": "claude high", "fve": 0.3, "source": "claude"},
            {"ids": [0, 1, 2], "pos": 1, "layer": 1, "explanation": "other", "fve": None, "source": "template"},
            {"ids": [0, 1, 2], "pos": 1, "layer": 0, "explanation": "layer 0", "fve": 0.9, "source": "claude"}]
    (d / N.NOTES).write_text("\n".join(json.dumps(r) for r in recs) + "\nnot json\n")
    got = N.read_notes(m, 1)
    assert len(got) == 4
    best = {r["pos"]: r["explanation"] for r in N.best_notes(got)}
    assert best == {2: "claude high", 1: "other"}
    assert N.trained_dir(m) == tmp_path / "nla" / "trained"
    assert N.split_key([0, 1, 2], 2, 0.5) == N.split_key([0, 1, 2], 2, 0.5)
    assert N.find_trained(m) is None


@pytest.fixture
def target(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    path = tmp_path / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(5, vocab=tok.vocab, dim=32, heads=2, ffn=48, layers=2)))
    (tmp_path / "story.txt").write_text(TEXT)
    return path, tok


def test_build_data(target):
    path, tok = target
    from lens import inspector as I
    b = RefBackend(path)
    rng = np.random.default_rng(0)
    ids = [0] + tok.encode(TEXT)
    windows = [ids[i:i + 16] for i in range(0, 160, 16)]
    pos = N.sample_positions(windows, 3, rng)
    assert all(len(p) == 3 and 0 not in p for p in pos)
    notes = [{"ids": windows[0], "pos": 5, "layer": 1, "explanation": "a note", "fve": 0.2, "source": "claude"}]
    tr, he = N.build_data(b, tok.pieces, 1, windows, pos, notes, heldout=0.3)
    assert len(tr) + len(he) == 31 and len(he) in (9, 10) and tr.A.shape == (len(tr), 32)
    i = next(i for i, n in enumerate(tr.notes + he.notes) if n is not None)
    data = tr if i < len(tr) else he
    i = i % len(tr) if data is tr else i - len(tr)
    assert data.warm_texts()[i] == "a note" and data.warm_texts("template")[i] != "a note"
    t0 = I.trace(b, windows[0])
    assert np.allclose(data.A[i], t0.x[2][5])                         # the residual after layer 1
    assert all("The current token is '" in s for s in tr.templates)
    k = tr.ids.index(windows[1]) if windows[1] in tr.ids else None
    if k is not None:
        assert tok.pieces([windows[1][tr.pos[k]]])[0].replace("\n", "\\n") in tr.templates[k]
    A = N.collect_targets(b, windows[:2], 1, pos[:2])
    assert A.shape == (6, 32)


# ------------------------------------------------------------------ MLX

@mlx
def test_mlx_end_to_end(target):
    """SFT lowers the AV's and the AR's losses on a fixed batch; GRPO steps give finite rewards; save / load gives
    the same reconstructions; load_trained verbalizes and reconstructs with the right shapes."""
    from nla.mlx_nla import NLA
    path, tok = target
    b = RefBackend(path)
    ids = [0] + tok.encode(TEXT)
    windows = [ids[i:i + 16] for i in range(0, 128, 16)]
    pos = N.sample_positions(windows, 2, np.random.default_rng(0))
    tr, _ = N.build_data(b, tok.pieces, 1, windows, pos, [], heldout=0.0)
    mean, std = tr.A.mean(0), N.std_floor(tr.A.std(0))
    Z = N.normalize(tr.A, mean, std)[:8]
    texts = tr.templates[:8]
    nla = NLA.create("tiny:32:2", D=32, layer=1, k=2, adapter="mlp", hidden=32, lora_rank=4, max_new=12,
                     tokenizer=tok.path, model_name=path.name)
    nla.set_stats(mean, std)
    nla.make_optimizers(3e-3, 3e-3)
    av = [nla.sft_av_step(Z, texts) for _ in range(6)]
    ar = [nla.ar_step(texts, Z) for _ in range(6)]
    assert av[-1] < av[0] and ar[-1] < ar[0], (av, ar)
    before = ((nla.reconstruct(tr.templates) - N.normalize(tr.A, mean, std)) ** 2).mean()
    lam, f = nla.fit_ar_probe(tr.templates, N.normalize(tr.A, mean, std))       # the AR's linear-probe warm start
    after = ((nla.reconstruct(tr.templates) - N.normalize(tr.A, mean, std)) ** 2).mean()
    assert np.isfinite(f) and lam > 0 and after < before, (before, after)
    nla.make_optimizers(1e-3, 1e-3)
    nla.snapshot_ref()
    for step in range(2):
        st = nla.grpo_step(Z[:2], tr.A[:2], mean, std, G=3, max_new=8, train_ar=step == 1)
        assert all(np.isfinite(st[k]) for k in ("reward", "fve", "kl", "loss")) and st["kl"] >= 0
    out = N.trained_dir(path)
    nla.save(out)
    t = N.load_trained(path, 1)
    assert t is not None and N.load_trained(path, 0) is None
    a = tr.A[0]
    s = t.verbalize(a, 3, 1.0)
    assert len(s) == 3 and all(isinstance(x, str) for x in s)
    r = t.reconstruct(["the cat", "a dog", ""])
    assert r.shape == (3, 32) and np.all(np.isfinite(r))
    assert np.allclose(r, N.denormalize(nla.reconstruct(["the cat", "a dog", ""]), mean, std), atol=1e-4)
    assert t.fve(s, a).shape == (3,)
    assert t.cfg["reader"] == "tiny:32:2" and t.layer == 1
    t.nla.save(path.parent / "again")                     # a loaded NLA saves again (the tiny reader's files too)
    again = NLA.load(path.parent / "again")
    assert np.allclose(again.reconstruct(["the cat"]), nla.reconstruct(["the cat"]), atol=1e-5)
    cut = nla.truncate_texts(["the cat sat on the mat"] * 20, 1.0, np.random.default_rng(0))
    assert all(len(c) < len("the cat sat on the mat") for c in cut)
    ev = N.evaluate(t.nla, tr, mean, std, n_samples=1)
    assert {"fve_av_ar_greedy", "fve_template", "fve_mean", "grounding", "diversity_greedy"} <= set(ev)


@mlx
def test_mlx_cli_and_server(target, tmp_path):
    """The CLI trains a tiny reader end to end and logs every stage; the server explains a traced position."""
    from chat.server import Chat, serve
    path, tok = target
    rc = N.main(["train", "--model", str(path), "--tokenizer", tok.path, "--text", str(tmp_path / "story.txt"),
                 "--reader", "tiny:32:1", "--windows", "6", "--len", "16", "--positions", "2", "--k", "2",
                 "--adapter", "linear", "--lora-rank", "4", "--sft-steps", "3", "--batch", "4", "--rl-steps", "2",
                 "--rl-batch", "2", "--group", "2", "--max-new", "6", "--eval-samples", "1", "--heldout", "0.34"])
    assert rc == 0
    log = [json.loads(line) for line in (N.trained_dir(path) / N.LOG).read_text().splitlines()]
    stages = [r["stage"] for r in log]
    assert stages[:2] == ["data", "config"] and stages.count("sft") >= 2 and "rl" in stages
    assert stages[-1] == "eval" and "eval_sft" in stages
    assert np.isfinite(log[-1]["fve_av_ar_greedy"]) and log[-1]["fve_mean"] == pytest.approx(0, abs=1.0)

    chat = Chat(RefBackend(path), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        s = json.loads(post(base + "/api/inspect", {"text": "the cat"}))
        out = json.loads(post(base + "/api/nla/trained_explain", {"trace": s["trace"], "pos": 1, "layer": 1, "n": 2}))
        assert len(out["explanations"]) == 2 and all(np.isfinite(e["fve"]) for e in out["explanations"])
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/nla/trained_explain", {"trace": s["trace"], "pos": 1, "layer": 0})
        assert e.value.code == 404
    finally:
        httpd.shutdown()
