"""NLA-lite (chat/nla.py, docs/nla.md) on a tiny random integer transformer: FVE, the ridge closed form, the
reconstructor against the mean baseline on template explanations, views without context tokens, best-of-n with a fake
`claude` (tests/fake_claude.py), the explanations.jsonl CONTRACT, the grounding check on a planted claim, the
endpoints and the MCP tools against a live server, the CLI."""

import json
import re
import shutil
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_chat import post
from test_int_forward import random_float_model

from chat import claude as C
from lens import dictionaries as D
from lens import nla as NL
from chat.engine import RefBackend
from ternary.tokens import BOS, Tokenizer
from chat.server import Chat, serve
from tern import intref as R

FAKE = Path(__file__).resolve().parent / "fake_claude.py"
CONTRACT_KEYS = {"ids", "pos", "layer", "explanation", "fve", "source", "time"}


def nla_tokenizer(path, vocab=400):
    """A BPE tokenizer that knows the words of the template explanations (as a real model's tokenizer would), so
    an explanation is tens of tokens, not hundreds of characters."""
    from tokenizers import Tokenizer as T
    from tokenizers import decoders, models, pre_tokenizers, trainers
    tok = T(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = ["Once upon a time there was a little cat. The cat liked to play in the sun.",
            ('Layer 1 state. Next token: predicts " the" (21%); predicts " a" (8%). Tuned: tuned lens says " cat". '
             'Units: mlp.1.17+ at 80% of its max, promoting " sun"; mlp.0.3- promoting " dog". Features: feature '
             'resid.1:12 (" play"). Norm typical (1.02x typical). Norm high. Norm low. Attends to the previous token; '
             "attends to itself; attends 3 tokens back. This state predicts the next word. note aside also indeed "
             'overall simply notably plainly briefly in short 0 1 2 3 4 5 6 7 8 9 %. This activation after layer 1: it '
             'is about to write " the"; unit mlp.1.4+ fires, pushing toward " cat"; feature 3 is active (it writes '
             '" sun"); its norm is unusually large; its norm is unusually small; its norm is ordinary. " a" | " the" '
             '| mlp.0.2- -> " dog" | norm high')]
    tok.train_from_iterator(text * 20, trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path))
    return Tokenizer(path)


def make_model(d, tok, damp=0.2, seed=7):
    """A random model whose layers are damped (weight scales x damp): the residual stream stays close to the
    embedding, so the logit lens says something about it."""
    z = random_float_model(seed, vocab=tok.vocab)
    for k in z:
        if k.endswith(".scale"):
            z[k] = z[k] * damp
    np.savez(d / "m.npz", **R.quantize_model(z))
    return d / "m.npz"


def word_pieces(pieces):
    """The context's word pieces (a space, then 2+ letters): JSON of the views can contain such a string only as a
    value (its keys and separators never put a letter after a space)."""
    return {p for p in pieces if len(p) >= 3 and p[0] == " " and p[1:].isalpha()}


def windows(tok, n, T, seed=0):
    rng = np.random.default_rng(seed)
    return [[BOS] + rng.integers(1, tok.vocab, T - 1).tolist() for _ in range(n)]


@pytest.fixture(scope="module")
def boot(tmp_path_factory):
    """A bootstrapped NLA at layer 1: stats, template explanations of 40 windows x 4 positions, the ridge AR, the
    evaluation."""
    d = tmp_path_factory.mktemp("nla")
    tok = nla_tokenizer(d / "tok.json")
    path = make_model(d, tok)
    b = RefBackend(path)
    N = NL.NLA(b, tok, 1)
    W = windows(tok, 40, 16)
    quiet = lambda *a: None
    fit = NL.bootstrap(N, W, "sample:4", 1, log=quiet)
    ev = NL.evaluate(N, ground_n=2, log=quiet)
    return SimpleNamespace(dir=d, path=path, tok=tok, backend=b, N=N, windows=W, fit=fit, ev=ev)


def copy_model(boot, d):
    """The bootstrapped model's files in a directory of their own (tests that write explanations)."""
    for f in ("m.npz", "tok.json"):
        shutil.copy(boot.dir / f, d / f)
    shutil.copytree(boot.dir / "nla", d / "nla")
    (d / "nla" / "explanations.jsonl").unlink()
    return d / "m.npz"


# ------------------------------------------------------------------ FVE, ridge

def test_fve():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(20, 8))
    mean = A.mean(0)
    assert NL.fve(A, A, mean) == pytest.approx(1.0)
    assert NL.fve(np.broadcast_to(mean, A.shape), A, mean) == pytest.approx(0.0)
    half = mean + 0.5 * (A - mean)                               # half the deviation: 1 - 1/4 per row
    assert np.allclose(NL.fve(half, A, mean, rows=True), 0.75)
    assert NL.fve(A[3], A[3], mean) == pytest.approx(1.0)        # one row, (D,)
    worse = mean - (A - mean)                                    # the mirror image: 1 - 4
    assert NL.fve(worse, A, mean) == pytest.approx(-3.0)
    assert NL.fve_pooled(half, A, mean) == pytest.approx(0.75)


def test_ridge_closed_form():
    rng = np.random.default_rng(1)
    for N, F in ((50, 12), (10, 30)):                            # the primal and the dual form
        X, Y = rng.normal(size=(N, F)), rng.normal(size=(N, 3))
        lam = 0.37
        W = NL.ridge(X, Y, lam)
        # the same minimizer from least squares on the augmented system [X; sqrt(lam N) I] W = [Y; 0]
        Xa = np.vstack([X, np.sqrt(lam * N) * np.eye(F)])
        Ya = np.vstack([Y, np.zeros((F, 3))])
        assert np.allclose(W, np.linalg.lstsq(Xa, Ya, rcond=None)[0], atol=1e-10)
        g = -2 * X.T @ (Y - X @ W) + 2 * lam * N * W                # the gradient vanishes
        assert np.abs(g).max() < 1e-8
    # the reconstructor recovers a linear map from its features
    W0 = rng.normal(size=(6, 4))
    Phi = rng.normal(size=(200, 6))
    A = Phi @ W0 + 3.0
    r = NL.Reconstructor.__new__(NL.Reconstructor)
    r.kind, r.layer, r.meta = "ridge", 0, {}
    r.fit(Phi, A, lam=1e-8)
    assert NL.fve(r.predict_phi(Phi), A, A.mean(0)) > 0.999999


# ------------------------------------------------------------------ the AR against the baselines

def test_reconstructor_beats_mean(boot):
    ev = boot.ev
    f = ev["fve"]
    assert f["mean"] == pytest.approx(0.0)
    assert f["AR: template (every sample)"] > 0.02                 # held out: the AR beats the mean
    assert f["logit lens only"] > 0.05
    assert f["oracle: true context (cheating)"] > 0.9            # the leak upper bound
    assert ev["n_heldout"] > 10 and ev["n_train_targets"] > 50
    assert boot.fit["kind"] == "ridge" and boot.fit["n"] == ev["n_train_targets"]
    saved = json.loads((boot.dir / "nla" / "eval.L1.json").read_text())
    assert saved["fve"] == pytest.approx(f)
    r = NL.Reconstructor.load(boot.path, 1, boot.backend, boot.tok)
    assert r is not None and r.meta["layer"] == 1 and NL.Reconstructor.load(boot.path, 0, boot.backend, boot.tok) is None
    st = NL.load_stats(boot.path, 1)
    assert set(st) >= {"mean", "var", "n"} and st["mean"].shape == (64,) and st["n"] == 40 * 15
    _, _, A = NL.collect_targets(boot.backend, boot.windows, 1)
    assert np.allclose(st["mean"], A.mean(0)) and st["var"] == pytest.approx(((A - A.mean(0)) ** 2).sum(-1).mean())


def test_mlp_reconstructor(boot):
    rows = [r for r in NL.read_explanations(boot.path, 1) if not NL.is_heldout(r["ids"])]
    tg = NL.Targets(boot.backend, 1)
    M = NL.Reconstructor(boot.backend, boot.tok, 1, "mlp")
    A = np.stack([tg(r["ids"], r["pos"]) for r in rows])
    M.fit(M.phi([r["explanation"] for r in rows]), A, steps=300)
    assert M.predict([rows[0]["explanation"]]).shape == (1, 64) and np.isfinite(M.meta["val_fve"])


def test_collect_targets(boot):
    ids, pos, A = NL.collect_targets(boot.backend, boot.windows[:3], 1, "sample:5", seed=3)
    assert len(ids) == 15 and A.shape == (15, 64) and all(1 <= p < 16 for p in pos)
    for i, p, a in zip(ids, pos, A):
        assert len(i) == p + 1
        assert np.array_equal(a, D.trace(boot.backend, i).x[2][p])          # causal: the context up to t suffices
    with pytest.raises(ValueError):
        NL.collect_targets(boot.backend, boot.windows[:1], 1, "every:2")


# ------------------------------------------------------------------ views

def test_views_have_no_context_tokens(boot):
    text = "Once upon a time there was a little cat. The cat liked to play in the sun"
    ids = [BOS] + boot.tok.encode(text)
    tr = D.trace(boot.backend, ids)
    pieces = boot.tok.pieces
    ctx = word_pieces(pieces(ids[1:]))
    assert len(ctx) >= 3
    for t in (3, len(ids) - 1):
        v = boot.N.views(tr, t, attention=True)
        assert v["logit_lens"]["top"] and v["neurons"] and "of_median" in v["norm"]
        stripped = json.dumps(NL.strip_tokens(v), ensure_ascii=False)
        for p in ctx:
            assert p not in stripped, p                      # only the lens / dashboards' top tokens name tokens
        assert all(off >= 0 for L in v["attention"] for h in L["heads"] for off, _ in h)   # offsets only
        # nothing in the views reads the context's ids: other ids, the same activations -> the same views
        tr2 = D.trace(boot.backend, ids)
        tr2.ids = [5] * len(ids)
        assert boot.N.views(tr2, t, attention=True) == v
        # the leak that is allowed: the lens names tokens (sometimes the context's, which the activation carries)
        assert any(tok == p for tok, _ in v["logit_lens"]["top"] for p in pieces(range(boot.tok.vocab)))
    text = NL.template_text(v)
    assert text.startswith("Layer 1 state. Next token: predicts") and len(text.split()) < 120


# ------------------------------------------------------------------ verbalizer: best of n, the jsonl

def test_best_of_n_and_contract(boot, tmp_path, monkeypatch):
    path = copy_model(boot, tmp_path)
    b = RefBackend(path)
    N = NL.NLA(b, boot.tok, 1)
    log = tmp_path / "argv.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    N.verbalizer = NL.Verbalizer([sys.executable, str(FAKE)], timeout=60)
    w = boot.windows[5]
    tr = D.trace(b, w)
    out = N.explain(tr, 9, n=3, ground=False)
    ex = out["explanations"]
    assert out["mode"] == "claude" and len(ex) == 3
    assert all(e["text"].startswith("This state predicts") and e["fve"] is not None for e in ex)
    assert out["best"] == int(np.argmax([e["fve"] for e in ex]))                    # best of n keeps the max
    a = tr.x[2][9]
    assert np.allclose([e["fve"] for e in ex], N.recon.score([e["text"] for e in ex], a, N.stats["mean"]))
    runs = [json.loads(line)["argv"] for line in log.read_text().splitlines()]
    assert len(runs) == 3
    for argv in runs:                                   # claude -p as the panel runs it: inspector tools only
        assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--allowedTools") + 1] == C.ALLOWED
        assert argv[argv.index("--permission-mode") + 1] == "dontAsk" and "--strict-mcp-config" in argv
        prompt = argv[argv.index("-p") + 1]
        assert "<activation_views>" in prompt
        ctx = word_pieces(boot.tok.pieces(w[1:10]))
        views_json = prompt.split("<activation_views>")[1].split("</activation_views>")[0]
        stripped = json.dumps(NL.strip_tokens(json.loads(views_json)))
        assert not any(p in stripped for p in ctx)
    # the CONTRACT rows: all n appended, the best marked, round-trip
    rows = NL.read_explanations(path, 1)
    assert len(rows) == 3
    for r, e in zip(rows, ex):
        assert set(r) >= CONTRACT_KEYS and r["source"] == "claude" and r["explanation"] == e["text"]
        assert r["ids"] == w[:10] and r["pos"] == 9 and r["layer"] == 1 and r["fve"] == pytest.approx(e["fve"])
        assert r["views"] == out["views"] and isinstance(r["time"], float)
        assert np.array_equal(NL.Targets(b, 1)(r["ids"], r["pos"]), a)
    assert [r.get("best") for r in rows] == [i == out["best"] for i in range(3)]
    raw = (tmp_path / "nla" / "explanations.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in raw] == rows
    # offline: templates, the same path
    off = NL.verbalize(b, tr, 1, 9, n=4, tok=boot.tok, seed=1)
    assert off["mode"] == "template" and off["explanations"][0]["text"] == NL.template_text(off["views"])
    assert off["best"] == int(np.argmax([e["fve"] for e in off["explanations"]]))
    assert len(NL.read_explanations(path, 1, "template")) == 4


def test_clip_and_flip_parse(tmp_path):
    assert NL.clip_words(" ".join(["w"] * 80)).count("w") == NL.MAX_WORDS
    v = NL.Verbalizer([sys.executable, str(FAKE)], timeout=60)
    fl = v.flips('Predicts " the" and " a"; about purple elephants.')
    assert [c["claim"] for c in fl] == ['mentions " the"', 'mentions " a"', "about purple elephants"]
    assert fl[2]["variants"] == ['Predicts " the" and " a"; about green giraffes.']


# ------------------------------------------------------------------ grounding

class LensReader:
    """A reconstructor that reads ONLY the explanation's lens claims (predicts "tok" (p%)): a ridge map from the
    stated-probability-weighted sum of the tokens' embedding rows to the activation. Everything else in a text is
    invisible to it, so the flip audit has a known answer: a planted sentence is ungrounded."""

    def __init__(self, backend, tok, keys, views_a):
        self.E = D.unembed(backend)
        self.ids = {}
        for i, p in enumerate(tok.pieces(list(range(tok.vocab)))):
            self.ids.setdefault(json.dumps(p, ensure_ascii=False), i)
        X = self.feats([NL.render(NL.template_claims(views_a(k)[0], ("lens",)), 1) for k in keys])
        A = np.stack([views_a(k)[1] for k in keys])
        self.mx, self.ma = X.mean(0), A.mean(0)
        self.W = NL.ridge(X - self.mx, A - self.ma, 1e-2)
        self.meta = {"kind": "lens reader"}

    def feats(self, texts):
        out = []
        for t in texts:
            f = np.zeros(self.E.shape[1])
            for tok, p in re.findall(r'predicts ("(?:[^"\\]|\\.)*") \((\d+)%\)', t):
                if tok in self.ids:
                    f += (int(p) / 100 + 0.05) * self.E[self.ids[tok]]
            out.append(f)
        return np.stack(out)

    def score(self, texts, a, mean):
        pred = (self.feats(texts) - self.mx) @ self.W + self.ma
        return NL.fve(pred, np.broadcast_to(a, pred.shape), mean, rows=True)


def test_grounding_flags_planted_claim(boot):
    keys = sorted({(tuple(r["ids"]), r["pos"]) for r in NL.read_explanations(boot.path, 1)})
    seen = {}

    def views_a(k):
        if k not in seen:
            tr = D.trace(boot.backend, list(k[0]))
            seen[k] = (boot.N.views(tr, k[1], neurons=False), tr.x[2][k[1]])
        return seen[k]

    reader = LensReader(boot.backend, boot.tok, [k for k in keys if not NL.is_heldout(k[0])], views_a)
    N = NL.NLA(boot.backend, boot.tok, 1)
    N._recon, N._stats, N.reload = reader, boot.N.stats, lambda: N          # this AR, fixed
    planted, lens, fves = [], [], []
    for k in [k for k in keys if NL.is_heldout(k[0])][:8]:
        v, a = views_a(k)
        claims = NL.template_claims(v, ("lens",))
        tail = " It is about purple elephants."
        t = NL.render(claims, 1) + tail
        fl = NL.template_flips(claims, 1, boot.tok.pieces, boot.tok.vocab, 3, seed=0)
        fl = [{**c, "variants": [x + tail for x in c["variants"]]} for c in fl]
        fl.append({"claim": "about purple elephants", "kind": "planted",
                   "variants": [t.replace("purple elephants", w) for w in ("green giraffes", "red tigers", "blue whales")]})
        g = N.ground(t, a, fl)
        fves.append(g["fve"])
        assert g["fve"] == pytest.approx(N.score([t], a)[0]) and g["sigma"] == 0
        assert 0 <= g["grounded_fraction"] <= 1 and len(g["claims"]) == len(fl)
        for c in g["claims"]:
            assert c["drop"] == pytest.approx(g["fve"] - np.mean(c["fve_flipped"]), abs=1e-4)
            assert c["threshold"] == pytest.approx(max(NL.GROUND_MIN, NL.GROUND_REL * abs(g["fve"])), abs=1e-5)
            (planted if c["kind"] == "planted" else lens).append((c["grounded"], c["drop"]))
    assert np.mean(fves) > 0.1                           # the reader reconstructs
    assert all(d == 0 and not gr for gr, d in planted)   # the planted claim: its flip costs nothing
    assert sum(gr for gr, _ in lens) >= len(fves)        # the lens' claims carry the activation (the top one at least)
    # a fixed threshold: drops above it are grounded, whatever the noise
    assert N.ground(t, a, fl, threshold=-10.0)["grounded_fraction"] == 1.0


# ------------------------------------------------------------------ endpoints, MCP, CLI

@pytest.fixture
def served(boot, tmp_path):
    path = copy_model(boot, tmp_path)
    chat = Chat(RefBackend(path), Tokenizer(tmp_path / "tok.json"))
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", chat, path
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def status(url, body=None):
    try:
        post(url, body) if body is not None else get(url)
        return 200
    except urllib.error.HTTPError as e:
        return e.code


def test_endpoints(served, monkeypatch):
    base, chat, path = served
    s = get(base + "/api/nla")
    assert s["n_layers"] == 2 and not s["claude"]
    L1 = s["layers"][1]
    assert L1["stats"] and L1["reconstructor"]["layer"] == 1 and L1["eval"]["fve"]["mean"] == 0
    assert s["layers"][0]["reconstructor"] is None
    assert get(base + "/api/nla?layer=1")["layers"][0]["layer"] == 1
    tr = json.loads(post(base + "/api/inspect", {"text": "the cat liked to play in the sun"}))
    out = json.loads(post(base + "/api/nla/explain", {"trace": tr["trace"], "pos": 4, "layer": 1, "n": 3}))
    assert out["mode"] == "template" and len(out["explanations"]) == 3 and out["pos"] == 4
    assert all(isinstance(e["fve"], float) for e in out["explanations"])
    assert out["best"] == int(np.argmax([e["fve"] for e in out["explanations"]]))
    assert out["baselines"]["oracle: true context (cheating)"] > 0.9
    g = out["grounding"]
    assert g["claims"] and 0 <= g["grounded_fraction"] <= 1
    assert get(base + "/api/nla")["layers"][1]["explanations"] == {"template": 3}
    # no AR at layer 0: explanations without FVE, and a hint
    o0 = json.loads(post(base + "/api/nla/explain", {"trace": tr["trace"], "pos": 2, "layer": 0, "n": 1}))
    assert o0["explanations"][0]["fve"] is None and "bootstrap" in o0["hint"]
    assert status(base + "/api/nla/explain", {"trace": "gone", "pos": 1}) == 400
    assert status(base + "/api/nla/explain", {"trace": tr["trace"], "pos": 99}) == 400
    assert status(base + "/api/nla/explain", {"trace": tr["trace"], "pos": 1, "layer": 5}) == 400
    # with --claude: the verbalizer is claude (the fake), grounding by its flips
    chat.claude = C.Claude(base, command=[sys.executable, str(FAKE)], timeout=60)
    oc = json.loads(post(base + "/api/nla/explain", {"trace": tr["trace"], "pos": 4, "layer": 1, "n": 2}))
    assert oc["mode"] == "claude" and all(e["text"].startswith("This state predicts") for e in oc["explanations"])
    assert oc["grounding"]["claims"] and all(c["claim"].startswith("mentions ") for c in oc["grounding"]["claims"])
    assert get(base + "/api/nla")["claude"]
    assert NL.read_explanations(path, 1, "claude")[0]["views"] == oc["views"]


def test_mcp_tools(served):
    from test_chat_claude import Stdio
    base, _, _ = served
    c = Stdio(base)
    try:
        c.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
        tools = {t["name"] for t in c.rpc("tools/list")["result"]["tools"]}
        assert {"nla_explain", "nla_status"} <= tools
        st, err = c.tool("nla_status", layer=1)
        assert not err and st["layers"][0]["reconstructor"]["layer"] == 1
        tr, _ = c.tool("inspect", text="the cat")
        out, err = c.tool("nla_explain", trace=tr["trace"], pos=2, layer=1, n=2)
        assert not err and out["mode"] == "template" and len(out["explanations"]) == 2
        assert "variants" not in json.dumps(out["grounding"]) and out["views"]["layer"] == 1
        _, err = c.tool("nla_explain", trace="nope", pos=1)
        assert err
    finally:
        c.close()


def test_cli(boot, tmp_path, capsys):
    path = copy_model(boot, tmp_path)
    txt = tmp_path / "t.txt"
    txt.write_text("Once upon a time there was a little cat. The cat liked to play in the sun. " * 6)
    common = ["--model", str(path), "--tokenizer", str(tmp_path / "tok.json"), "--layer", "1", "--text", str(txt),
              "--windows", "6", "--len", "16"]
    NL.main(["stats", *common])
    assert NL.load_stats(path, 1)["n"] > 0
    NL.main(["collect", *common, "--positions", "sample:2"])
    z = np.load(tmp_path / "nla" / "targets.L1.npz")
    assert z["A"].shape[1] == 64 and len(z["pos"]) == len(z["ids"])
    NL.main(["verbalize", *common, "--offline", "--n", "2", "--count", "2", "--split", "any"])
    assert len(NL.read_explanations(path, 1, "template")) == 4
    assert "pos" in capsys.readouterr().out
