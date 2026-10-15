"""Neuron-pole dashboards and sign regimes (chat/neurons.py, docs/neurons.md): gate * up recomputed from the trace is
Trace.ffn exactly, the hybrid's code units and their cube directions reproduce its FFN, regime classification, the echo
flag on a planted neuron, pole dashboards (the top examples are the true extremes), shape statistics, the CLI, the
server's endpoints (the live trace endpoint without a build) and the MCP tools against a live server."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_chat import tiny_tokenizer
from test_int_forward import random_float_model

from chat import dictionaries as D
from chat import mcp_server as M
from chat import neurons as N
from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from tern import intref as R
from tern import intref_hybrid as IH

TEXT = "Once upon a time there was a little cat. The cat liked to play in the sun. A dog ran by and the cat hid. "


def make_hybrid(run, V=70, T=16):
    """A hybrid checkpoint as tests/test_hybrid_decode.py builds it (D 32, 2 layers, 2 heads, F 6, ternary K/V)."""
    run.mkdir(parents=True, exist_ok=True)
    cfgv = [V, 32, 2, 2, 6, 1, 1, T]
    V, Dm, NL, _, F = cfgv[:5]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * Dm)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, Dm), rng.normal(0, 0.15, 3 * Dm * Dm), rng.normal(0, 0.05, Dm * Dm),
                  1 + rng.normal(0, 0.1, Dm), rng.uniform(-Dm ** -0.5, Dm ** -0.5, 2 * F * Dm),
                  rng.normal(0, 0.05, F * F * Dm)]
    parts.append(1 + rng.normal(0, 0.1, Dm))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


def windows(n, T, V, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, V, T).tolist() for _ in range(n)]


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("int") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37)))
    return RefBackend(path)


@pytest.fixture(scope="module")
def hyb_backend(tmp_path_factory):
    return HybridRefBackend(make_hybrid(tmp_path_factory.mktemp("hyb")))


def test_gate_up_is_trace_ffn(int_backend):
    M_ = D._int_model(int_backend)
    for w in windows(3, 20, 37):
        tr = D.trace(int_backend, w)
        for l in range(tr.n_layers):
            s = N.site_acts(int_backend, tr, f"mlp.{l}")
            assert np.array_equal(s["h"] / 2.0 ** 16, tr.ffn[l])                       # exactly
            assert np.array_equal(R.imul(R.isilu(s["gate"], M_["silu"]), s["up"], R.MUL_SHIFT), s["h"])
            assert np.array_equal(s["reg"], N.regime(s["gate"], s["up"]))
            assert s["gate"].shape == s["up"].shape == tr.ffn[l].shape


def tape(cfg, par, ids):
    """tern/intref_hybrid.py Trainer.forward's tape on one window (what inspector.trace_hybrid runs)."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(ids), cfg.CQ)
    return IH.Trainer(c, par).forward(np.asarray(ids, np.int64), np.zeros(len(ids), np.int64))["layers"]


def test_hybrid_codes_and_directions(hyb_backend):
    cfg, par = D._hybrid(hyb_backend)
    F = int(cfg.F)
    for w in windows(2, 16, 70):
        tr = D.trace(hyb_backend, w)
        tp = tape(cfg, par, w)
        for l in range(tr.n_layers):
            c8, ac, mult = N.hybrid_codes(cfg, par, l, tr.mid[l])
            assert np.array_equal(c8, tp[l]["c8"]) and np.array_equal(ac, tp[l]["ac"])
            assert np.array_equal(c8 / float(cfg.CQ), tr.ffn[l])
            s = N.site_acts(hyb_backend, tr, f"codes.{l}")
            # the code value the cube multiplies: c8 ac / 2^32 (the forward's own integers), |value| <= 1
            want = np.concatenate([tp[l]["c8"][:, :F] * (tp[l]["ac"][:, :1] / 2.0 ** 32),
                                   tp[l]["c8"][:, F:] * (tp[l]["ac"][:, 1:] / 2.0 ** 32)], axis=1)
            assert s["reg"] is None and np.array_equal(s["act"], want)
            assert np.abs(s["act"]).max() <= 1 + 1e-6 and np.abs(s["act"]).max(-1).std() > 0   # magnitude varies
            # l2-normalized: per row and code, sum of value^2 ~ 1 (up to int8 rounding)
            for part in (slice(0, F), slice(F, 2 * F)):
                assert np.allclose((s["act"][:, part] ** 2).sum(-1), 1, atol=0.05)
            # each code's units, times their directions (the other code held fixed), add up to the FFN's output
            real = tr.x[l + 1] - tr.mid[l]
            for g, act in ((N.cube_unit_dirs(cfg, par, l, c8, mult), tr.ffn[l]),
                           (N.cube_unit_dirs(cfg, par, l, c8, mult, ac), s["act"])):
                for part in (slice(0, F), slice(F, 2 * F)):
                    y = np.einsum("tu,tur->tr", act[:, part], g[:, part])
                    assert np.abs(y - real).max() < 1e-3 * max(1.0, np.abs(real).max())


def test_regimes():
    gate = np.array([5, 5, -5, -5, 0, -1])
    up = np.array([3, -3, 3, -3, -1, 0])
    assert N.regime(gate, up).tolist() == [0, 1, 2, 3, 1, 2]
    assert [N.REGIMES[k] for k in N.regime(gate, up)] == ["++", "+-", "-+", "--", "+-", "-+"]
    assert N.regime_shares([3, 3, 0, 1]) == {"++": 0.25, "+-": 0.25, "-+": 0.0, "--": 0.5}
    # h = SiLU(gate) * up has the sign the regime says (SiLU < 0 for gate < 0)
    M_ = R.IntModel(R.quantize_model(random_float_model(1, vocab=17)))
    g = np.array([4000, 4000, -4000, -4000])
    u = np.array([3000, -3000, 3000, -3000])
    h = R.imul(R.isilu(g, M_["silu"]), u, R.MUL_SHIFT)
    assert np.sign(h).tolist() == [1, -1, -1, 1]


def planted(tmp_path, u=5, d0=3):
    """An integer model whose MLP unit u of layer 0 has gate < 0 and up < 0 on every token: the embedding's column d0
    is its rows' max (+127) and mlp_norm amplifies it, so the normed input's d0 entry is +127 everywhere and dominates
    gate and up of unit u, whose codes read -1 there (and a few small other entries)."""
    m = R.quantize_model(random_float_model(4, vocab=37))
    m["embed.q"][:, d0] = 127
    m["layers.0.mlp_norm"][d0] *= 16
    for k, extra in (("gate", (7, 11)), ("up", (13, 17))):
        c = m[f"layers.0.{k}.codes"]
        c[u] = 0
        c[u, d0] = -1
        c[u, list(extra)] = (1, -1)
    path = tmp_path / "m.npz"
    np.savez(path, **m)
    return RefBackend(path)


def test_echo_flag_on_a_planted_neuron(tmp_path):
    b = planted(tmp_path)
    ws = windows(6, 24, 37, seed=1)
    tr = D.trace(b, ws[0])
    s = N.site_acts(b, tr, "mlp.0")
    assert (s["gate"][:, 5] < 0).all() and (s["up"][:, 5] < 0).all() and (s["reg"][:, 5] == N.ECHO).all()
    meta, ex = N.build_site(b, ws, "mlp.0")
    u = meta["unit_list"][5]
    assert u["echo"] == 1.0 and u["echo_flag"] and u["pos"]["regimes"]["--"] == 1.0
    assert u["regimes"]["--"] == 1.0
    assert ex["count"][5, 2] == 0                         # no + example without the echo
    assert ex["count"][5, 0] > 0 and (ex["reg"][5, 0, 0][ex["ids"][5, 0, 0] >= 0] == N.ECHO).all()
    assert meta["summary"]["n_echo"] == sum(x["echo_flag"] for x in meta["unit_list"]) >= 1
    # an unplanted unit with a positive ++ top keeps examples without the echo
    others = [x for x in meta["unit_list"] if x["pos"]["regimes"]["++"] > 0.5]
    assert others and all(not x["echo_flag"] for x in others)
    k = others[0]["id"]
    assert ex["count"][k, 2] > 0


def test_pole_dashboards(int_backend, tmp_path):
    ws = windows(8, 24, 37, seed=2)
    traces = [D.trace(int_backend, w) for w in ws]
    A = np.concatenate([t.ffn[1] for t in traces])
    meta, ex = N.build_site(int_backend, ws, "mlp.1", traces=traces)
    N.save_site(tmp_path, meta, ex)
    S = N.Site(tmp_path / "mlp.1.json")
    assert meta["tokens"] == len(A) and meta["units"] == A.shape[1] == len(S.units)
    for u in range(0, A.shape[1], 7):
        pos, neg = S.examples(u, 0), S.examples(u, 1)
        col = A[:, u]
        if col.max() > 0:
            assert pos[0]["acts"][pos[0]["max_pos"]] == pytest.approx(col.max(), abs=1e-5)
            assert S.units[u]["pos"]["max"] == pytest.approx(col.max())
            peaks = [e["acts"][e["max_pos"]] for e in pos]
            assert peaks == sorted(peaks, reverse=True) and all(p > 0 for p in peaks)
        if col.min() < 0:
            assert neg[0]["acts"][neg[0]["max_pos"]] == pytest.approx(col.min(), abs=1e-5)
            assert S.units[u]["neg"]["max"] == pytest.approx(-col.min())
            assert all(e["acts"][e["max_pos"]] < 0 for e in neg)
        for e in pos + neg:
            assert len(e["ids"]) <= N.CTX and len(e["acts"]) == len(e["ids"]) == len(e["reg"])
            assert 0 <= e["max_pos"] <= N.CTX_BEFORE
        # the + and - poles' logits are each other's negation (one down column, signed by the pole)
        p, n = S.units[u]["pos"], S.units[u]["neg"]
        assert [t for t, _ in p["top_logits"]] == [t for t, _ in n["bottom_logits"]]
        sh = p["regimes"]
        assert sum(sh.values()) == pytest.approx(1.0, abs=1e-3) or p["max"] == 0
        assert sh["+-"] == sh["-+"] == 0.0                # a positive activation is ++ or --


def test_shape_statistics():
    v = np.concatenate([[1.0, 0.95, 0.9], np.full(97, 0.05)])           # a detector: three tokens, then little
    s = N.shape_stats(v, 1000)
    assert s["max"] == 1.0 and s["count"] == 100
    assert s["frac"] == {"50": 0.003, "10": 0.003, "1": 0.1}
    assert s["rate"] == pytest.approx(3.0)
    assert sum(s["hist"]) == 100 and s["hist"][0] == 97 and s["hist"][17:] == [1, 1, 1]
    assert s["cliff"]["rank"] == 3 and s["cliff"]["level"] == 0.9 and s["cliff"]["after"] == 0.05
    assert s["shape"] == "detector"
    d = N.shape_stats(np.linspace(1, 0.01, 500), 500)                    # a dial: graded
    assert d["shape"] == "dial" and d["cliff"]["drop"] < 0.3 and d["frac"]["50"] == pytest.approx(0.5, abs=0.01)
    z = N.shape_stats(np.zeros(10), 10)
    assert z["shape"] == "silent" and z["rate"] == 0 and z["cliff"] is None


def test_cli(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    model = tmp_path / "m" / "model.npz"
    model.parent.mkdir()
    np.savez(model, **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    text = tmp_path / "t.txt"
    text.write_text(TEXT * 10)
    assert N.main(["build", "--model", str(model), "--tokenizer", str(tmp_path / "tok.json"), "--text", str(text),
                   "--windows", "6", "--len", "32", "--layers", "1"]) == 0
    found = N.find(model)
    assert list(found) == ["mlp.1"] and found["mlp.1"].with_suffix(".npz").exists()
    j = json.loads(found["mlp.1"].read_text())
    assert j["site"] == "mlp.1" and j["kind"] == "swiglu" and j["tokens"] == 6 * 32 and len(j["unit_list"]) == j["units"]
    u = j["unit_list"][0]
    assert {"pos", "neg", "echo", "echo_flag", "regimes"} <= set(u) and len(u["pos"]["hist"]) == N.BINS
    # repeated text: no two examples of a pole share a context
    S = N.Site(found["mlp.1"])
    for k in range(j["units"]):
        ctx = [(e["max_pos"], tuple(e["ids"])) for e in S.examples(k, 0)]
        assert len(ctx) == len(set(ctx))


# ------------------------------------------------------------------ the server and the MCP tools

@pytest.fixture
def served(tmp_path):
    """A chat server: model "int" (mlp.0 built), model "hyb" (a hybrid, nothing built)."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    (tmp_path / "int").mkdir()
    path = tmp_path / "int" / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    b = RefBackend(path)
    N.build(b, [[0] + tok.encode(TEXT * 3)[:40]] * 2 + windows(4, 40, tok.vocab), ["mlp.0"], log=lambda *_: None)
    hyb = make_hybrid(tmp_path / "hyb", V=tok.vocab, T=64)
    chat = Chat(b, tok, models={"hyb": lambda: HybridRefBackend(hyb)}, name="int")
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", chat, tok
    httpd.shutdown()


def get(base, path):
    return json.loads(urllib.request.urlopen(base + path, timeout=60).read())


def status(base, path):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + path, timeout=60)
    return e.value.code, json.loads(e.value.read())


def inspect(base, text, model=None):
    req = urllib.request.Request(base + "/api/inspect", json.dumps({"text": text, "model": model}).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def test_endpoints(served):
    base, _, _ = served
    r = get(base, "/api/neurons")
    assert r["model"] == "int" and r["model_kind"] == "int" and r["regimes"] == ["++", "+-", "-+", "--"]
    assert [(s["site"], s["built"], s["kind"]) for s in r["sites"]] == [("mlp.0", True, "swiglu"),
                                                                       ("mlp.1", False, "swiglu")]
    assert r["sites"][0]["summary"]["n_units"] == r["sites"][0]["units"] == 96 and "hint" not in r
    h = get(base, "/api/neurons?model=hyb")
    assert h["model_kind"] == "hybrid" and [s["site"] for s in h["sites"]] == ["codes.0", "codes.1"]
    assert h["sites"][0]["units"] == 12 and not h["sites"][0]["built"] and "chat.neurons build" in h["hint"]

    for sort in ("max", "rate", "echo", "cliff", "id"):
        p = get(base, f"/api/neurons/units?site=mlp.0&sort={sort}&limit=10&offset=3")
        assert p["total"] == 96 and p["offset"] == 3 and len(p["units"]) == 10 and p["sort"] == sort
        assert all({"id", "name", "pos", "neg", "echo", "echo_flag"} <= set(u) for u in p["units"])
        assert all(str(t) in p["pieces"] for u in p["units"] for t, _ in u["pos"]["top_logits"])
    full = get(base, "/api/neurons/units?site=mlp.0&sort=max&limit=500")["units"]
    mx = [max(u["pos"]["max"], u["neg"]["max"]) for u in full]
    assert mx == sorted(mx, reverse=True)
    ec = [u["echo"] for u in get(base, "/api/neurons/units?site=mlp.0&sort=echo&limit=500")["units"]]
    assert ec == sorted(ec, reverse=True)

    u = get(base, "/api/neurons/unit?site=mlp.0&unit=7")
    assert u["id"] == 7 and u["name"] == "#7" and u["kind"] == "swiglu" and u["regime_names"][3] == "--"
    for p in ("pos", "neg"):
        assert {"max", "rate", "frac", "hist", "cliff", "shape", "top_logits", "bottom_logits", "examples",
                "regimes"} <= set(u[p])
        assert all(str(t) in u["pieces"] for e in u[p]["examples"] for t in e["ids"])
    assert "examples_noecho" in u["pos"] and get(base, "/api/neurons/unit?site=mlp.0&unit=%237")["id"] == 7

    assert status(base, "/api/neurons/units?site=mlp.1")[0] == 404
    c, e = status(base, "/api/neurons/unit?model=hyb&site=codes.0&unit=x1")
    assert c == 404 and "chat.neurons build" in e["hint"]
    assert status(base, "/api/neurons/units")[0] == 400                      # no site
    assert status(base, "/api/neurons/units?site=codes.0")[0] == 400        # not this model's sites
    assert status(base, "/api/neurons/units?site=mlp.0&sort=bogus")[0] == 400
    assert status(base, "/api/neurons/unit?site=mlp.0&unit=999")[0] == 400
    assert status(base, "/api/inspect/neurons?trace=nope&site=mlp.0&pos=0")[0] == 400


def test_live_trace_endpoint(served):
    base, chat, _ = served
    t = inspect(base, TEXT)
    T = len(t["tokens"])
    r = get(base, f"/api/inspect/neurons?trace={t['trace']}&site=mlp.0&pos=5&top=8")
    assert r["kind"] == "swiglu" and r["built"] and r["pos"] == 5 and len(r["units"]) == 8 and len(r["active"]) == T
    tr = chat.trace(t["trace"])
    row = tr.ffn[0][5]
    assert [u["unit"] for u in r["units"]] == np.argsort(-np.abs(row), kind="stable")[:8].tolist()
    for u in r["units"]:
        assert u["act"] == pytest.approx(row[u["unit"]], abs=1e-5) and u["pole"] == ("+" if u["act"] > 0 else "-")
        assert u["regime"] == N.REGIMES[2 * (u["gate"] < 0) + (u["up"] < 0)] and 0 < u["of_max"] <= 1 + 1e-9
    assert sum(r["regimes_here"].values()) == pytest.approx(1, abs=1e-3)
    k = r["units"][0]["unit"]
    one = get(base, f"/api/inspect/neurons?trace={t['trace']}&site=mlp.0&pos=5&unit={k}")["unit"]
    assert one["acts"] == pytest.approx(tr.ffn[0][:, k].tolist(), abs=1e-5) and len(one["reg"]) == T
    # not built: still live
    r1 = get(base, f"/api/inspect/neurons?trace={t['trace']}&site=mlp.1&pos=2")
    assert not r1["built"] and r1["units"] and all("of_max" not in u for u in r1["units"])
    # the hybrid: nothing built, signed code units
    th = inspect(base, TEXT, model="hyb")
    rh = get(base, f"/api/inspect/neurons?trace={th['trace']}&site=codes.1&pos=3&unit=y2")
    assert rh["kind"] == "codes" and not rh["built"] and "regimes_here" not in rh
    cfg, par = D._hybrid(chat.get("hyb"))
    tp = tape(cfg, par, th["tokens"])[1]
    want = tp["c8"][:, 8] * tp["ac"][:, 1] / 2.0 ** 32                   # unit y2 = column F + 2 = 8, the y half
    assert rh["unit"]["name"] == "y2" and rh["unit"]["acts"] == pytest.approx(want.tolist(), abs=1e-5)
    assert {u["name"][0] for u in rh["units"]} <= {"x", "y"} and any(u["pole"] == "-" for u in rh["units"])
    assert status(base, f"/api/inspect/neurons?trace={th['trace']}&site=mlp.0&pos=0")[0] == 400
    assert status(base, f"/api/inspect/neurons?trace={th['trace']}&site=codes.0&pos={len(th['tokens'])}")[0] == 400


def test_mcp_tools(served):
    base, _, _ = served
    srv = M.Server(M.Client(base))
    names = [t["name"] for t in srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]]
    assert {"neurons", "neuron_units", "neuron", "trace_neurons"} <= set(names)
    for n in ("neurons", "neuron_units", "neuron", "trace_neurons"):
        d = M.BY_NAME[n].description
        assert "pole" in d and (n == "neuron_units" or "echo" in d or n == "neurons")

    def call(name, **args):
        r = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": name, "arguments": args}})
        return json.loads(r["result"]["content"][0]["text"]), r["result"]["isError"]

    r, err = call("neurons")
    assert not err and r["sites"][0]["site"] == "mlp.0"
    r, err = call("neuron_units", site="mlp.0", sort="echo", limit=5)
    assert not err and len(r["units"]) == 5 and isinstance(r["units"][0]["pos"]["top_logits"][0][0], str)
    r, err = call("neuron", site="mlp.0", unit="3")
    assert not err and r["name"] == "#3" and "echo" in r["note"]
    ex = r["pos"]["examples"][0]
    assert "⟦" in ex["text"] and ex["regime"] in N.REGIMES and "hist" not in r["pos"]
    t = inspect(base, TEXT)
    r, err = call("trace_neurons", trace=t["trace"], site="mlp.0", pos=4)
    assert not err and r["units"] and "active_here" in r and "active" not in r
    r, err = call("neuron", site="mlp.1", unit="3")
    assert err
