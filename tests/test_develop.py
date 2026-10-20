"""Neuron development across checkpoints (lens/develop.py, docs/neuron_development.md): a tiny integer-hybrid run of
three checkpoints (perturbed parameters, the last two identical) and a series of integer-transformer .npz exports.
The cached activations at each step are a direct trace of that checkpoint; drift is 1 between identical checkpoints;
facet shares sum to 1; find ranks a planted broadening unit first; the endpoints."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from lens import develop as D
from lens import inspector as I
from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from test_chat import tiny_tokenizer
from test_int_forward import random_float_model
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD

V = 300                                          # the tiny tokenizer's vocabulary
HCFG = [V, 32, 2, 2, 6, 1, 1, 24]                # V D NL H F KVQ B T


def hybrid_params(seed, cfgv):
    V_, D_, NL, H, F = cfgv[:5]
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V_ * D_)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D_), rng.normal(0, 0.15, 3 * D_ * D_), rng.normal(0, 0.05, D_ * D_),
                  1 + rng.normal(0, 0.1, D_), rng.uniform(-D_ ** -0.5, D_ ** -0.5, 2 * F * D_),
                  rng.normal(0, 0.05, F * F * D_)]
    parts.append(1 + rng.normal(0, 0.1, D_))
    return np.concatenate(parts).astype(np.float32)


def save_step(run, name, cfg, par):
    d = run / name
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


@pytest.fixture(scope="module")
def hrun(tmp_path_factory):
    """RUN/cfg.npy and RUN/step_00100, step_00200, step_00300: a random float model, then perturbed, then the same."""
    run = tmp_path_factory.mktemp("hrun")
    cfg = IH.Cfg(*HCFG)
    np.save(run / "cfg.npy", np.array(HCFG, dtype=np.int64))
    flat = hybrid_params(3, HCFG)
    flat2 = flat + np.random.default_rng(9).normal(0, 0.05, flat.size).astype(np.float32)
    save_step(run, "step_00100", cfg, IH.from_float(cfg, flat))
    save_step(run, "step_00200", cfg, IH.from_float(cfg, flat2))
    save_step(run, "step_00300", cfg, IH.from_float(cfg, flat2))
    return run


@pytest.fixture(scope="module")
def iseries(tmp_path_factory):
    """Three .npz exports of one integer model: the second perturbed (some codes flipped), the third its copy."""
    d = tmp_path_factory.mktemp("iser")
    f = random_float_model(4, vocab=V, layers=2)
    g = {k: v.copy() for k, v in f.items()}
    rng = np.random.default_rng(1)
    for i in range(2):
        for n in ("mlp.gate_proj", "mlp.up_proj"):
            c = g[f"layers.{i}.{n}.codes"]
            m = rng.random(c.shape) < 0.2
            c[m] = rng.integers(-1, 2, m.sum())
    for name, z in (("m_step100", f), ("m_step200", g), ("m_step300", g)):
        np.savez(d / f"{name}.npz", **R.quantize_model(z))
    np.savez(d / "other.npz", **R.quantize_model(random_float_model(2, vocab=V, layers=1)))   # another shape
    return d


def windows(n=5, T=12, seed=0):
    rng = np.random.default_rng(seed)
    return D.Windows([[0] + rng.integers(1, V, T - 1).tolist() for _ in range(n)] + [[0, 5, 6, 7, 8]])


def test_series_discovery(hrun, iseries):
    s = D.Series.of(hrun / "step_00200")
    assert s.kind == "hybrid" and s.names == ["step_00100", "step_00200", "step_00300"] and s.steps == [100, 200, 300]
    assert s.units == 2 * HCFG[4] and s.F == HCFG[4] and s.root == hrun
    assert s.parse_unit("y2") == HCFG[4] + 2 and s.unit_name(HCFG[4] + 2) == "y2" and s.parse_unit(3) == 3
    with pytest.raises(ValueError):
        s.parse_unit("x99")
    assert s.subsample(2) == [0, 2] and s.subsample(5) == [0, 2]
    t = D.Series.of(iseries / "m_step100.npz")
    assert t.kind == "int" and t.names == ["m_step100", "m_step200", "m_step300"] and t.units == 96
    assert len(D.Series.of(iseries / "other.npz")) == 1
    assert D.Series.of([iseries / "m_step100.npz", iseries / "m_step300.npz"]).steps == [100, 300]


def test_acts_are_a_direct_trace(hrun, iseries):
    w = windows()
    for s in (D.Series.of(hrun), D.Series.of(iseries / "m_step200.npz")):
        for i in range(len(s)):
            for l in range(s.n_layers):
                a = D.acts(s, i, l, w)
                assert a.shape == (w.n_tokens, s.units)
                for k, win in enumerate(w.windows):
                    got = a[w.starts[k]:w.starts[k + 1]]
                    if s.kind == "hybrid":                  # the code times its half's scale, from the trainer's tape
                        cfg, par = HD.load_params(str(s.paths[i]))
                        c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(win), cfg.CQ)
                        L = IH.Trainer(c, par).forward(np.asarray(win), np.zeros(len(win), np.int64))["layers"][l]
                        F = cfg.F
                        want = np.concatenate([IH.rshr(L["c8"][:, :F] * L["ac"][:, :1], 16),
                                               IH.rshr(L["c8"][:, F:] * L["ac"][:, 1:], 16)], axis=1)
                        assert np.array_equal(got, want), (i, l, k)
                        tr = I.trace_hybrid(cfg, par, win)          # its signs are the inspector's codes'
                        assert np.all((np.sign(got) == np.sign(tr.ffn[l])) | (got == 0))
                    else:
                        tr = I.trace_int(R.IntModel(dict(np.load(s.paths[i]))), win)
                        assert np.array_equal(got / s.scale, tr.ffn[l]), (i, l, k)
        # from the cache: the same, without computing
        f = D.cache_dir(s, w) / f"{s.names[0]}.L0.npz"
        assert f.exists() and (s.root / "develop" / "latest").read_text() == w.key
        assert np.array_equal(D.acts(s, 0, 0, w), D.compute(s.ref(0), w, 0))
        assert D.latest(s).key == w.key


@pytest.mark.parametrize("which", ["hybrid", "int"])
def test_develop_one_unit(hrun, iseries, which):
    s = D.Series.of(hrun if which == "hybrid" else iseries / "m_step100.npz")
    w = windows()
    out = D.develop(s, 1, 3, w, k=8)
    assert [st["name"] for st in out["steps"]] == s.names and out["drift"][0] is None
    a = [D.acts(s, i, 1, w)[:, 3] for i in range(3)]
    assert out["max"][0] == a[0].max() / s.scale and out["min"][2] == a[2].min() / s.scale
    # identical checkpoints: drift 1; different ones: less
    assert out["drift"][2] == {"overlap_pos": 1.0, "overlap_neg": 1.0, "corr": 1.0}
    assert out["drift"][1]["corr"] < 1
    for pole in ("pos", "neg"):
        sh = out["facets"][pole]["shares"]
        assert len(sh) == 3 and all(abs(sum(r) - 1) < 1e-12 for r in sh)
        assert len(out["facets"][pole]["facets"]) <= D.MAX_FACETS
        assert all(len(t) == 8 for t in out["top"][pole])
    # the top + example is the max, and its context marks it
    ex = out["top"]["pos"][1][0]
    assert ex["act"] == pytest.approx(out["max"][1], abs=1e-5) and ex["acts"][ex["max_pos"]] == ex["act"]
    assert w.windows[ex["w"]][ex["p"]] == ex["ids"][ex["max_pos"]]
    tops = [e["act"] for e in out["top"]["neg"][0]]
    assert tops == sorted(tops) and tops[0] == pytest.approx(out["min"][0], abs=1e-5)
    assert D.develop(s, 0, 0, w, every=2)["steps"][-1]["name"] == s.names[-1]


def test_cluster_and_entropy():
    w = D.Windows([[1, 2, 3, 4, 5, 6, 7, 3, 9, 3]])
    facets, shares, labels = D.cluster(w, [[2, 7, 9], [2, 4]])          # token 3 thrice, then 3 and 5
    assert labels[0] == [0, 0, 0] and labels[1] == [0, 1] and shares == [[1.0, 0.0], [0.5, 0.5]]
    assert facets[0]["tokens"][0] == [3, 4] and facets[1]["first"] == 1
    assert D.entropy([0.5, 0.5]) == 1.0 and D.entropy([1.0, 0.0]) == 0.0


def test_find_ranks_a_planted_broadening_unit(hrun):
    s = D.Series.of(hrun)
    rng = np.random.default_rng(4)
    wins = [[0] + rng.integers(8, V, 31).tolist() for _ in range(8)]
    for win in wins:
        win[2::5] = [7] * len(win[2::5])                                  # token 7 recurs, in varied contexts
    w = D.Windows(wins)
    N, U, planted = w.n_tokens, s.units, 5
    first = rng.integers(-60, 60, (N, U))
    last = first + rng.integers(-20, 20, (N, U))
    narrow = np.flatnonzero(w.flat == 7)                                 # one token's positions: one facet
    first[:, planted] = 0
    first[narrow, planted] = 120
    last[:, planted] = 0
    last[rng.choice(N, 40, replace=False), planted] = 120                 # many tokens: broad
    d = D.register(s, w)
    for i, a in ((0, first), (2, last)):
        np.savez_compressed(d / f"{s.names[i]}.L0.npz", a=a)
    out = D.find(s, 0, w, k=12, top=5)
    top = out["units"][0]
    assert top["unit"] == planted and top["pole"] == "pos" and top["entropy_first"] == 0.0
    assert top["score"] > 1 and top["facets_last"] > top["facets_first"] == 1
    assert out["first"]["name"] == "step_00100" and out["last"]["name"] == "step_00300" and out["n_units"] == U


def test_endpoints(tmp_path, hrun):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    assert tok.vocab <= V
    chat = Chat(HybridRefBackend(hrun / "step_00300"), tok,
                models={"one": lambda: RefBackend(_single(tmp_path, tok.vocab))})
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=120) as r:
            return json.loads(r.read())

    try:
        info = get("/api/develop")
        assert info["available"] and len(info["checkpoints"]) == 3 and info["kind"] == "hybrid"
        ids = ",".join(map(str, [0] + tok.encode("the cat liked to play in the sun")))
        d = get(f"/api/develop?layer=1&unit=x2&ids={ids}")
        assert d["unit_name"] == "x2" and len(d["steps"]) == 3 and d["drift"][2]["corr"] == 1.0
        assert all(str(t) in d["pieces"] for st in d["top"]["pos"] for ex in st for t in ex["ids"])
        # with a built window set it is the default
        D.register(D.Series.of(hrun), windows())
        d2 = get("/api/develop?layer=0&unit=4&every=2")
        assert d2["windows"] == 6 and len(d2["steps"]) == 2
        f = get("/api/develop/find?layer=0")
        assert len(f["units"]) == 12 and f["units"][0]["score"] >= f["units"][-1]["score"]
        one = get("/api/develop?model=one&layer=0&unit=1")
        assert not one["available"] and "step_" in one["hint"]
        for path, msg in (("/api/develop?layer=5&unit=0", "layer 5"), ("/api/develop?layer=0&unit=x77", "x77")):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(path)
            assert e.value.code == 400 and msg in json.loads(e.value.read())["error"]
    finally:
        httpd.shutdown()


def _single(tmp_path, vocab):
    d = tmp_path / "single"
    d.mkdir()
    np.savez(d / "m.npz", **R.quantize_model(random_float_model(7, vocab=vocab)))
    return d / "m.npz"


def test_cli(tmp_path, iseries, capsys):
    txt = tmp_path / "t.txt"
    txt.write_text("Once upon a time there was a little cat. The cat liked to play in the sun. " * 6)
    tok = tmp_path / "tok.json"
    tiny_tokenizer(tok)
    run = [str(iseries / f"m_step{s}.npz") for s in (100, 200, 300)]
    common = ["--run", *run, "--text", str(txt), "--tokenizer", str(tok), "--windows", "4", "--len", "16"]
    assert D.main([*common, "--layer", "1", "--unit", "7"]) == 0
    out = capsys.readouterr().out
    assert "m_step300" in out and "facets" in out and "[[" in out
    assert D.main(["find", *common, "--layer", "0", "--top", "3", "--json"]) == 0
    f = json.loads(capsys.readouterr().out)
    assert len(f["units"]) == 3
    assert D.main(["build", *common]) == 0
