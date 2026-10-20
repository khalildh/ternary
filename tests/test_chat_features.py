"""The inspector's sparse-dictionary features and attribution graphs over HTTP (chat/server.py; docs/chat.md,
Inspector): /api/dicts, /api/dict/features, /api/dict/feature, /api/inspect/features and /api/graph, their shapes and
their errors (no dictionaries, no transcoders, no lens.dictionaries module, bad ids).

The dictionaries here are made up, in the agreed layout (<model dir>/dictionaries/<site>.npz + <site>.json). When
lens/dictionaries.py or lens/attribution.py are not there, minimal stand-ins (below) take their place in sys.modules
for these tests only; the real modules replace them."""

import importlib.util
import json
import sys
import threading
import types
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from test_chat import post, tiny_tokenizer
from test_int_forward import random_float_model

from chat.engine import RefBackend
from chat.server import Chat, serve
from tern import intref as R

DIM, FFN, LAYERS = 64, 96, 2


# ------------------------------------------------------------------ fake dictionaries in the agreed layout

def make_dictionary(model_dir, site, vocab, F=48, k=6, seed=0, n_features=None, arch=None):
    """<model_dir>/dictionaries/<site>.npz (W_enc (d_in, F), b_enc, W_dec (F, d_out), b_dec, pre_bias, k, kind, site)
    and <site>.json (the meta with a dashboard per feature). n_features: how many features have a dashboard. arch
    "trit": a ternary-code SAE (sae/: signed activations, the meta's kind "trit", explanations per polarity)."""
    rng = np.random.default_rng(seed)
    kind, layer = ("sae" if site.startswith("resid.") else "transcoder"), int(site.split(".")[1])
    d_in = d_out = DIM
    d = Path(model_dir) / "dictionaries"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{site}.npz", W_enc=rng.normal(0, 1, (d_in, F)).astype(np.float32),
             b_enc=rng.normal(0, 0.1, F).astype(np.float32), W_dec=rng.normal(0, 0.1, (F, d_out)).astype(np.float32),
             b_dec=np.zeros(d_out, np.float32), pre_bias=np.zeros(d_in, np.float32), k=np.array(k),
             kind=np.array(kind), site=np.array(site), arch=np.array(arch or ""))
    if arch == "trit" and importlib.util.find_spec("lens.dictionaries"):
        # the real adapter reads a ternary-code SAE in sae/model.py's format (the legacy layout is TopK only)
        from lens.dictionaries import Dictionary
        z = dict(np.load(d / f"{site}.npz"))
        p = {n: z[n] for n in ("W_enc", "b_enc", "W_dec", "b_dec")}
        p["W_dec"] = p["W_dec"] / np.linalg.norm(p["W_dec"], axis=1, keepdims=True)
        p["W_enc"] = p["W_dec"].T.copy()                     # aligned: the least-squares scale stays positive
        Dictionary.from_sae(p, {"d": d_in, "m": F, "k": k, "kind": "trit", "norm": 1.0}, site=site).save(
            d / f"{site}.npz")
    feats = []
    for i in range(F if n_features is None else n_features):
        lg = rng.normal(0, 1, vocab)
        order = np.argsort(-lg)
        examples = []
        for _ in range(3):
            ids = rng.integers(0, vocab, 12).tolist()
            a = rng.normal(0, 1, 12)
            acts = (np.sign(a) * (np.abs(a) > 0.8) if arch == "trit" else np.maximum(a, 0)).round(3).tolist()
            examples.append({"ids": ids, "acts": acts, "max_pos": int(np.argmax(np.abs(acts)))})
        f = {"id": i, "density": float(rng.uniform(0, 0.2)) if i % 7 else 0.0,
             "mean_act": float(rng.uniform(0.1, 1)), "max_act": float(rng.uniform(1, 5)),
             "top_logits": [[int(t), float(lg[t])] for t in order[:10]],
             "bottom_logits": [[int(t), float(lg[t])] for t in order[::-1][:10]], "examples": examples}
        if i % 3 == 0:                                      # some features have autointerp explanations and scores
            f["explanation"] = ({"+": f"the word 'cat' after an article (#{i})", "-": "commas in lists"}
                                if arch == "trit" else f"tokens about animals (#{i})")
            f["scores"] = {"detection": 0.81, "sign_coherence": 0.4} if arch == "trit" else {"detection": 0.77}
        if arch == "trit":
            f["pos"], f["neg"] = int(rng.integers(10, 1000)), int(rng.integers(0, 1000))
        feats.append(f)
    meta = {"site": site, "kind": arch or kind, "layer": layer, "d_in": d_in, "d_out": d_out, "F": F, "k": k,
            "tokens_trained": 123456, "metrics": {"fvu": 0.21, "l0": float(k), "dead_frac": 0.03, "delta_nll": 0.12},
            "features": feats}
    (d / f"{site}.json").write_text(json.dumps(meta))


# ------------------------------------------------------------------ stand-ins for lens.dictionaries / lens.attribution

class StandInDictionary:
    """lens.dictionaries.Dictionary's contract: site, kind, layer, k, F, d_in, d_out, meta, encode."""

    @classmethod
    def load(cls, path, model=None):
        z, d = np.load(path), cls()
        d.W_enc, d.b_enc, d.W_dec, d.b_dec, d.pre_bias = (z[n] for n in ("W_enc", "b_enc", "W_dec", "b_dec", "pre_bias"))
        d.k, d.kind, d.site, d.arch = int(z["k"]), str(z["kind"]), str(z["site"]), str(z["arch"])
        d.layer = int(d.site.split(".")[1])
        d.d_in, d.F = d.W_enc.shape
        d.d_out = d.W_dec.shape[1]
        d.meta = json.loads(Path(path).with_suffix(".json").read_text())
        return d

    def encode(self, x):
        pre = (np.asarray(x, np.float32) - self.pre_bias) @ self.W_enc + self.b_enc
        out = np.zeros_like(pre)
        if self.arch == "trit":                             # the k largest |pre| as their signs times a scale
            keep = np.argsort(-np.abs(pre), axis=-1)[:, :self.k]
            sel = np.take_along_axis(pre, keep, -1)
            np.put_along_axis(out, keep, np.sign(sel) * np.abs(sel).mean(-1, keepdims=True), -1)
            return out
        keep = np.argsort(-pre, axis=-1)[:, :self.k]
        np.put_along_axis(out, keep, np.maximum(np.take_along_axis(pre, keep, -1), 0), -1)
        return out


def standin_find(model_path):
    p = Path(model_path)
    d = (p if p.is_dir() else p.parent) / "dictionaries"
    return {f.stem: f for f in sorted(d.glob("*.npz"))} if d.is_dir() else {}


def standin_graph(backend, ids, transcoders, pos=-1, target=None, node_threshold=0.8, edge_threshold=0.98,
                  max_nodes=200, pieces=None):
    """A small graph of the agreed shape: embeddings of every position, each transcoder's most active features at the
    last few positions, an error node per layer, the target's logit; edges up the layers."""
    from lens import inspector
    tr = inspector.trace(backend, ids)
    T, pos = len(ids), pos % len(ids)
    p = inspector.softmax(tr.logits[pos])
    tgt = int(np.argmax(p)) if target is None else int(target)
    pc = pieces or (lambda xs: [str(x) for x in xs])
    nodes = [{"id": f"E{t}", "type": "embedding", "layer": -1, "pos": t, "feature": None, "activation": None,
              "influence": 0.3 + 0.7 * (t == pos), "label": f"{pc([ids[t]])[0]!r} @{t}"} for t in range(T)]
    edges, below = [], [f"E{t}" for t in range(max(0, pos - 3), pos + 1)]
    for layer in sorted(transcoders):
        acts = transcoders[layer].encode(tr.mid[layer])
        here = []
        for t in range(max(0, pos - 3), pos + 1):
            for f in np.argsort(-acts[t])[:2]:
                if acts[t, f] > 0:
                    nid = f"F{layer}.{t}.{f}"
                    nodes.append({"id": nid, "type": "feature", "layer": layer, "pos": t, "feature": int(f),
                                  "activation": float(acts[t, f]), "influence": float(min(1, acts[t, f] / 10)),
                                  "label": f"ffn.{layer}#{int(f)}"})
                    here.append(nid)
                    edges += [{"source": s, "target": nid, "weight": float(np.sin(len(edges)))} for s in below[-3:]]
        err = f"R{layer}.{pos}"
        nodes.append({"id": err, "type": "error", "layer": layer, "pos": pos, "feature": None, "activation": None,
                      "influence": 0.2, "label": f"error L{layer} @{pos}"})
        edges.append({"source": err, "target": here[-1] if here else "E0", "weight": 0.1})
        below = here or below
    nodes.append({"id": "L", "type": "logit", "layer": tr.n_layers, "pos": pos, "feature": tgt, "activation": None,
                  "influence": 1.0, "label": f"logit {pc([tgt])[0]!r} p {p[tgt]:.2f}"})
    edges += [{"source": s, "target": "L", "weight": (-1) ** i * 0.5} for i, s in enumerate(below)]
    return {"pos": pos, "target": {"id": tgt, "logit": float(tr.logits[pos, tgt]), "prob": float(p[tgt])},
            "tokens": list(ids), "n_layers": tr.n_layers, "nodes": nodes[:max_nodes], "edges": edges,
            "replacement_score": 0.71, "completeness": 0.86}


def install_standins(monkeypatch):
    """Put the stand-ins in sys.modules where lens/dictionaries.py, lens/attribution.py are missing (undone with
    the monkeypatch)."""
    import lens
    if importlib.util.find_spec("lens.dictionaries") is None:
        m = types.ModuleType("lens.dictionaries")
        m.find, m.Dictionary = standin_find, StandInDictionary
        monkeypatch.setitem(sys.modules, "lens.dictionaries", m)
        monkeypatch.setattr(lens, "dictionaries", m, raising=False)
    if importlib.util.find_spec("lens.attribution") is None:
        m = types.ModuleType("lens.attribution")
        m.graph = standin_graph
        m.load_transcoders = lambda path: {d.layer: d for d in map(StandInDictionary.load, standin_find(path).values())
                                           if d.kind == "transcoder"}
        monkeypatch.setitem(sys.modules, "lens.attribution", m)
        monkeypatch.setattr(lens, "attribution", m, raising=False)


def feature_server(tmp_path, sites=("resid.0", "ffn.0", "resid.1", "ffn.1"), extra_models=(), trit=("resid.1",)):
    """A served model (in tmp_path/main/) with dictionaries at `sites` (those in `trit` ternary-code SAEs);
    extra_models: (name, sites) of more models."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    models = {}
    for name, ss in [("main", sites), *extra_models]:
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
        for i, s in enumerate(ss):
            make_dictionary(tmp_path / name, s, tok.vocab, seed=i, arch="trit" if s in trit else None)
        models[name] = (lambda p: lambda: RefBackend(p))(tmp_path / name / "m.npz")
    main = models.pop("main")()
    chat = Chat(main, tok, models=models, name="main")
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return chat, tok, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def get(base, path):
    return json.loads(urllib.request.urlopen(base + path).read())


def status(fn):
    with pytest.raises(urllib.error.HTTPError) as e:
        fn()
    return e.value.code, json.loads(e.value.read())


# ------------------------------------------------------------------ tests

def test_dictionary_endpoints(tmp_path, monkeypatch):
    install_standins(monkeypatch)
    chat, tok, httpd, base = feature_server(tmp_path, extra_models=[("bare", ())])
    try:
        d = get(base, "/api/dicts?model=main")
        assert [s["site"] for s in d["sites"]] == ["resid.0", "ffn.0", "resid.1", "ffn.1"]
        s = d["sites"][1]
        assert (s["kind"], s["layer"], s["F"], s["k"]) == ("transcoder", 0, 48, 6)
        assert set(s["metrics"]) == {"fvu", "l0", "dead_frac", "delta_nll"} and "features" not in s
        assert (s["arch"], s["signed"]) == (None, False)
        t = d["sites"][2]                                       # resid.1: a ternary-code SAE (meta kind "trit")
        assert (t["kind"], t["arch"], t["signed"]) == ("sae", "trit", True)
        assert chat.dictionaries("main") is chat.dictionaries("main")            # loaded once

        page = get(base, "/api/dict/features?model=main&site=resid.1&offset=10&limit=5")
        assert page["total"] == 48 and [f["id"] for f in page["features"]] == [10, 11, 12, 13, 14]
        assert all(len(f["top_logits"]) == 5 and "examples" not in f for f in page["features"])
        assert all(str(t) in page["pieces"] for f in page["features"] for t, _ in f["top_logits"])
        f12 = page["features"][2]                               # explanations (per polarity), scores, + / - counts
        assert f12["explanation"]["+"] and f12["scores"]["detection"] == 0.81 and {"pos", "neg"} <= set(f12)
        assert "explanation" not in page["features"][0] and page["signed"]
        for key in ("density", "max_act"):
            p = get(base, f"/api/dict/features?model=main&site=ffn.0&limit=48&sort={key}")
            vals = [f[key] for f in p["features"]]
            assert vals == sorted(vals, reverse=True) and len(vals) == 48

        f = get(base, "/api/dict/feature?model=main&site=ffn.1&id=3")
        assert f["id"] == 3 and len(f["top_logits"]) == len(f["bottom_logits"]) == 10 and len(f["examples"]) == 3
        assert all(str(t) in f["pieces"] for ex in f["examples"] for t in ex["ids"])
        assert f["pieces"][str(f["top_logits"][0][0])] == tok.pieces([f["top_logits"][0][0]])[0]

        code, e = status(lambda: get(base, "/api/dicts?model=bare"))
        assert code == 404 and e["error"] == "no dictionaries for this model" and "lens.dictionaries train" in e["hint"]
        for bad, want in [("/api/dict/features?model=main&site=resid.9", 404),
                          ("/api/dict/features?model=main&site=ffn.0&sort=nope", 400),
                          ("/api/dict/feature?model=main&site=ffn.0&id=48", 400),
                          ("/api/dict/feature?model=main&site=ffn.0&id=x", 400),
                          ("/api/dicts?model=nope", 400)]:
            assert status(lambda bad=bad: get(base, bad))[0] == want, bad
    finally:
        httpd.shutdown()


def test_trace_features_and_graph(tmp_path, monkeypatch):
    install_standins(monkeypatch)
    chat, tok, httpd, base = feature_server(tmp_path, extra_models=[("sae_only", ("resid.0",)), ("bare", ())])
    try:
        s = json.loads(post(base + "/api/inspect", {"model": "main", "text": "the cat sat in the sun"}))
        T, tid = len(s["tokens"]), s["trace"]
        r = get(base, f"/api/inspect/features?trace={tid}&site=ffn.1&pos=3&feature=5")
        assert r["pos"] == 3 and r["kind"] == "transcoder" and len(r["active"]) == T
        assert 0 < len(r["features"]) <= 20 and all(f["act"] > 0 for f in r["features"])
        acts = [f["act"] for f in r["features"]]
        assert acts == sorted(acts, reverse=True) and len(r["feature"]["acts"]) == T
        assert all(str(t) in r["pieces"] for f in r["features"] for t, _ in f["top_logits"])
        # the activations are the dictionary's on the trace's inputs: the residual after layer 0 for resid.0
        rec = chat.traced(tid)
        want = chat.dictionary("main", "resid.0").encode(rec["trace"].x[1])
        r0 = get(base, f"/api/inspect/features?trace={tid}&site=resid.0&pos=0&feature=0")
        assert np.allclose(r0["feature"]["acts"], want[:, 0], atol=1e-5)
        assert r0["active"] == (want > 0).sum(-1).tolist()
        # a ternary-code SAE: signed activations, ranked by |activation|, every nonzero one counted
        rt = get(base, f"/api/inspect/features?trace={tid}&site=resid.1&pos=2")
        wt = chat.dictionary("main", "resid.1").encode(rec["trace"].x[2])
        assert rt["signed"] and rt["active"] == (wt != 0).sum(-1).tolist() == [6] * T
        assert sorted(f["act"] for f in rt["features"]) == sorted(wt[2][wt[2] != 0].tolist())
        assert any(f["act"] < 0 for f in rt["features"])
        for bad in (f"/api/inspect/features?trace={tid}&site=ffn.1&pos={T}",
                    f"/api/inspect/features?trace={tid}&site=ffn.1&pos=0&feature=999",
                    "/api/inspect/features?trace=gone&site=ffn.1&pos=0"):
            assert status(lambda bad=bad: get(base, bad))[0] == 400, bad
        assert status(lambda: get(base, f"/api/inspect/features?trace={tid}&site=ffn.7&pos=0"))[0] == 404

        g = json.loads(post(base + "/api/graph", {"trace": tid, "pos": T - 2}))
        assert g["pos"] == T - 2 and g["tokens"] == s["tokens"] and g["n_layers"] == 2 and g["trace"] == tid
        assert {"replacement_score", "completeness", "target", "nodes", "edges"} <= set(g)
        types_ = {n["type"] for n in g["nodes"]}
        assert {"embedding", "logit"} <= types_ <= {"embedding", "feature", "error", "logit"}
        ids = {n["id"] for n in g["nodes"]}
        assert all(e["source"] in ids and e["target"] in ids for e in g["edges"])
        assert str(g["target"]["id"]) in g["pieces"] and all(str(t) in g["pieces"] for t in s["tokens"])
        g2 = json.loads(post(base + "/api/graph", {"trace": tid, "pos": -1, "target": 7}))
        assert g2["target"]["id"] == 7 and g2["pos"] == T - 1

        for name, want in (("sae_only", 400), ("bare", 404)):
            t2 = json.loads(post(base + "/api/inspect", {"model": name, "text": "the cat"}))["trace"]
            code, e = status(lambda t2=t2: post(base + "/api/graph", {"trace": t2, "pos": 1, "kind": "features"}))
            assert code == want and e.get("hint") and ("transcoders" in e["error"]) == (name == "sae_only")
            # without transcoders the default is a native-neuron graph (lens/neuron_graph.py, tests/test_neuron_graph.py)
            assert json.loads(post(base + "/api/graph", {"trace": t2, "pos": 1}))["source"] == "neurons"
        assert status(lambda: post(base + "/api/graph", {"trace": tid, "pos": T}))[0] == 400
        assert status(lambda: post(base + "/api/graph", {"trace": "gone", "pos": 0}))[0] == 400
        # the existing views are untouched: a trace's details still come by its id
        assert get(base, f"/api/inspect/pos?trace={tid}&pos=1")["pos"] == 1
    finally:
        httpd.shutdown()


def test_without_the_modules(tmp_path, monkeypatch):
    """No lens/dictionaries.py, lens/attribution.py: the feature endpoints answer 501 with a hint, the rest works."""
    monkeypatch.setitem(sys.modules, "lens.dictionaries", None)
    monkeypatch.setitem(sys.modules, "lens.attribution", None)
    chat, tok, httpd, base = feature_server(tmp_path)
    try:
        code, e = status(lambda: get(base, "/api/dicts"))
        assert code == 501 and "dictionaries" in e["error"] and e["hint"]
        s = json.loads(post(base + "/api/inspect", {"text": "the cat"}))
        assert status(lambda: get(base, f"/api/inspect/features?trace={s['trace']}&site=ffn.0&pos=0"))[0] == 501
        assert status(lambda: post(base + "/api/graph", {"trace": s["trace"], "pos": 0}))[0] == 501
        assert get(base, f"/api/inspect/pos?trace={s['trace']}&pos=0")["pos"] == 0
    finally:
        httpd.shutdown()
