"""sae/transcoder.py's transcoders in the chat inspector (chat/dictionaries.py TCDictionary, chat/attribution.py,
chat/server.py; docs/dictionaries.md, docs/transcoder.md): tiny tc-mlp / tc-sparse / tc-dense files in
sae/transcoder.py's save format (written with numpy), their numpy forward (against a per-row restatement, and against
sae.transcoder.forward where MLX is importable), the input transform on the integer hybrid (the FFN input bit for bit
as sae/acts.py dumps it; its linear form within half an int8 step), splicing, dashboards, attribution graphs (exact
totals for tc-mlp, the clear error for tc-sparse / tc-dense) and the server's endpoints."""

import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_chat import post, tiny_tokenizer

from chat import attribution as A
from chat import dictionaries as Dm
from chat.engine import HybridRefBackend
from chat.server import Chat, serve
from tern import intref_hybrid as IH

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 44, 2, 9]
D = 32


def make_hybrid(d, V=70, kvq=1, seed=3):
    """RUN/cfg.npy + RUN/step_00001 of a random hybrid (tests/test_hybrid_decode.py's construction); V D NL H F KVQ
    B T = V 32 2 2 6 kvq 1 16."""
    cfgv = [V, D, 2, 2, 6, kvq, 1, 16]
    _, _, NL, _, F = cfgv[:5]
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "cfg.npy", np.array(cfgv, dtype=np.int64))
    s = d / "step_00001"
    s.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(s / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(s / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(s / f"{n}.npy", par[n].astype(np.int64))
    return s


@pytest.fixture(scope="module")
def hyb(tmp_path_factory):
    return HybridRefBackend(make_hybrid(tmp_path_factory.mktemp("tc") / "run"))


def tc_params(kind, n, k=0, r=0, code="binary", pre_norm=True, gain=True, scale=False, skip=False, pairs=0, seed=0):
    """Random parameters of sae/transcoder.py's init_params layout (perturbed so every option matters) and the config
    fields."""
    rng = np.random.default_rng(seed)
    nrm = lambda *s, sd=1.0: rng.normal(0, sd, s).astype(np.float32)
    if kind == "dense":
        p = {"W_x": nrm(D, n, sd=D ** -0.5), "W_y": nrm(D, n, sd=D ** -0.5), "C": nrm(n * n, D, sd=0.3), "b": nrm(D, sd=0.1)}
    elif kind == "mlp":
        p = {"W_enc": nrm(D, n, sd=D ** -0.5), "b_enc": nrm(n, sd=0.1), "W_dec": nrm(n, D, sd=k ** -0.5),
             "b_dec": nrm(D, sd=0.1)}
        if skip:
            p["W_skip"] = nrm(D, D, sd=0.05)
    else:
        R = r or D
        p = {"W_x": nrm(D, n, sd=D ** -0.5), "b_x": nrm(n, sd=0.1), "W_y": nrm(D, n, sd=D ** -0.5),
             "b_y": nrm(n, sd=0.1), "C": nrm(n * n, R, sd=1 / k), "b_out": nrm(D, sd=0.1)}
        if r:
            p["U"] = nrm(r, D, sd=r ** -0.5)
        if gain:
            p["lg_x"], p["lg_y"] = nrm(n, sd=0.03), nrm(n, sd=0.03)
        if scale:
            p["w_s"], p["b_s"] = nrm(D, sd=0.1), np.array([math.log(math.e - 1.0)], np.float32)
        if pre_norm:
            p["rms_x"], p["rms_y"] = rng.uniform(0.5, 2, n).astype(np.float32), rng.uniform(0.5, 2, n).astype(np.float32)
    cfg = {"kind": kind, "d": D, "n": n, "k": k, "r": r, "code": code, "pre_norm": pre_norm, "gain": gain,
           "scale": scale, "skip": skip, "pairs": pairs, "norm_in": 0.7, "norm_out": 1.9}
    return p, cfg


SPARSE = [{"code": "binary"}, {"code": "trit"}, {"code": "trit", "r": 8}, {"code": "binary", "r": 8, "scale": True},
          {"code": "trit", "gain": False, "pre_norm": False, "scale": True}, {"code": "binary", "pairs": 10}]
SPARSE_IDS = ["binary", "trit", "trit-r8", "binary-r8-scale", "trit-plain-scale", "binary-pairs"]


def write(dirpath, name, kind, layer=1, n=None, k=None, seed=0, **kw):
    n = n or {"mlp": 48, "sparse": 12, "dense": 6}[kind]
    k = k if k is not None else {"mlp": 6, "sparse": 4, "dense": 0}[kind]
    p, cfg = tc_params(kind, n, k, seed=seed, **kw)
    dirpath.mkdir(parents=True, exist_ok=True)
    return Dm.write_transcoder(dirpath / name, p, cfg, {"layer": layer, "acts": "dump", "checkpoint": None})


def sparse_ref(p, cfg, hn):
    """sae.transcoder.forward (sparse, inference) restated row by row: the normalized output."""
    n, k = cfg["n"], cfg["k"]
    out = []
    for h in hn.astype(np.float64):
        codes = []
        for w in "xy":
            pre = h @ p["W_" + w] + p["b_" + w]
            if cfg["pre_norm"]:
                pre = pre / (p["rms_" + w] + 1e-6)
            sc = np.abs(pre) if cfg["code"] == "trit" else pre
            idx = np.argsort(-sc, kind="stable")[:k]
            v = np.where(pre[idx] >= 0, 1.0, -1.0) if cfg["code"] == "trit" else np.ones(k)
            if cfg["gain"]:
                v = v * np.exp(math.sqrt(cfg["d"]) * p["lg_" + w][idx])
            codes.append((idx, v, np.abs(pre[idx])))
        (ix, vx, sx), (iy, vy, sy) = codes
        cells = [(a, b, vx[i] * vy[j], sx[i] + sy[j]) for i, a in enumerate(ix) for j, b in enumerate(iy)]
        if cfg["pairs"]:
            cells = sorted(cells, key=lambda c: -c[3])[:cfg["pairs"]]
        o = sum(w * p["C"][a * n + b].astype(np.float64) for a, b, w, _ in cells)
        if cfg["r"]:
            o = o @ p["U"]
        if cfg["scale"]:
            o = o * np.logaddexp(h @ p["w_s"] + p["b_s"][0], 0.0)
        out.append(o + p["b_out"])
    return np.array(out)


# ------------------------------------------------------------------ format, loading, the forward

def test_files_load_and_are_found(hyb, tmp_path):
    s = make_hybrid(tmp_path / "run")
    dd = s / "dictionaries"
    write(dd, "l1-sparse-binary.npz", "sparse", layer=1)
    write(dd, "l0-mlp.npz", "mlp", layer=0, skip=True)
    with np.load(dd / "l0-mlp.npz") as z:                    # sae/transcoder.py's save layout
        cfg = json.loads(bytes(z["config"]).decode())
        assert set(cfg) == set(Dm.TC_DEFAULTS) | {"layer", "acts", "checkpoint"} and z["W_skip"].dtype == np.float32
    assert {k: v.name for k, v in Dm.find(s).items()} == {"ffn.0": "l0-mlp.npz", "ffn.1": "l1-sparse-binary.npz"}
    d = Dm.Dictionary.load(dd / "l1-sparse-binary.npz")      # bound to the checkpoint it lives in
    assert isinstance(d, Dm.TCDictionary) and (d.site, d.kind, d.code, d.F, d.k, d.units) == ("ffn.1", "transcoder",
                                                                                             "tc-sparse", 24, 4, 12)
    assert d.arch == "tc-sparse binary k4 n12" and not d.signed and not d.graphable and d.gm is not None
    assert d.meta["arch"] == d.arch and d.meta["config"]["kind"] == "sparse"
    m = Dm.Dictionary.load(dd / "l0-mlp.npz", model=hyb)
    assert (m.code, m.F, m.arch, m.graphable) == ("tc-mlp", 48, "tc-mlp k6 n48 skip", True)
    # unbound (no checkpoint around it): a clear error on use
    write(tmp_path / "loose", "x.npz", "mlp", layer=0)
    u = Dm.Dictionary.load(tmp_path / "loose" / "x.npz")
    assert u.site == "ffn.0" and u.gm is None
    with pytest.raises(ValueError, match="not bound to an integer hybrid"):
        u.encode(np.zeros((2, D)))


@pytest.mark.parametrize("opts", SPARSE, ids=SPARSE_IDS)
def test_sparse_forward(hyb, tmp_path, opts):
    p, cfg = tc_params("sparse", 12, 4, seed=1, **opts)
    f = Dm.write_transcoder(tmp_path / "t.npz", p, cfg, {"layer": 1})
    d = Dm.Dictionary.load(f, model=hyb)
    mid = Dm.trace(hyb, IDS).mid[1]
    hn = d.ffn_input(mid) * np.float32(cfg["norm_in"])
    y = d(mid)
    assert np.allclose(y, sparse_ref(p, cfg, hn) / cfg["norm_out"], rtol=1e-4, atol=1e-5)
    acts = d.encode(mid)                                     # 2n units: x then y, the gained code values
    assert acts.shape == (len(IDS), 24) and ((acts[:, :12] != 0).sum(1) == 4).all() and ((acts[:, 12:] != 0).sum(1) == 4).all()
    assert (acts < 0).any() == (opts["code"] == "trit")
    assert np.allclose(d.decode(acts, mid), y, rtol=1e-5, atol=1e-6)
    lev = d.levels(mid)
    assert set(np.unique(lev)) <= ({-1.0, 0.0, 1.0} if opts["code"] == "trit" else {0.0, 1.0})
    if not (opts.get("scale") or opts.get("pairs")):
        assert np.allclose(d.decode(acts), y, rtol=1e-5, atol=1e-6)
        # the unit directions: on one row, sum_a vx_a dir_a = the output less b_out (x side), and likewise for y
        for t in (0, 5):
            dirs = d.unit_directions(mid[t:t + 1])
            assert np.allclose(acts[t, :12] @ dirs[:12], y[t] - d.b_dec, atol=1e-5)
            assert np.allclose(acts[t, 12:] @ dirs[12:], y[t] - d.b_dec, atol=1e-5)
    else:
        with pytest.raises(ValueError, match="decode"):
            d.decode(acts)


def test_mlp_and_dense_forward(hyb, tmp_path):
    mid = Dm.trace(hyb, IDS).mid[0]
    p, cfg = tc_params("mlp", 48, 6, skip=True, seed=2)
    d = Dm.Dictionary.load(Dm.write_transcoder(tmp_path / "m.npz", p, cfg, {"layer": 0}), model=hyb)
    hn = d.ffn_input(mid).astype(np.float64) * cfg["norm_in"]
    pre = hn @ p["W_enc"] + p["b_enc"]
    z = np.where(pre >= np.sort(pre, 1)[:, -6:-5], np.maximum(pre, 0), 0)
    want = (z @ p["W_dec"] + p["b_dec"] + hn @ p["W_skip"]) / cfg["norm_out"]
    assert np.allclose(d(mid), want, atol=1e-5) and np.allclose(d.encode(mid), z, atol=1e-5)
    # decode leaves the skip term out; skip_out has it
    assert np.allclose(d.decode(d.encode(mid)) + d.skip_out(mid), d(mid), atol=1e-5)
    acts, gate = d.gate(mid)                                 # acts = gate * pre(x), pre on the FFN input
    assert np.allclose(acts, gate * d.pre(mid), atol=1e-5) and np.allclose(gate, gate.round(), atol=1e-5)
    p, cfg = tc_params("dense", 6, seed=3)
    dd = Dm.Dictionary.load(Dm.write_transcoder(tmp_path / "d.npz", p, cfg, {"layer": 0}), model=hyb)
    hn = dd.ffn_input(mid).astype(np.float64) * cfg["norm_in"]
    x, y = hn @ p["W_x"], hn @ p["W_y"]
    x, y = x / np.linalg.norm(x, axis=1, keepdims=True), y / np.linalg.norm(y, axis=1, keepdims=True)
    want = ((x[:, :, None] * y[:, None, :]).reshape(len(x), -1) @ p["C"] + p["b"]) / cfg["norm_out"]
    assert np.allclose(dd(mid), want, atol=1e-4)
    assert dd.F == 0 and not dd.has_features and dd.encode(mid).shape == (len(IDS), 0) and "dense" in dd.features_note
    with pytest.raises(ValueError, match="no features"):
        dd.decode(np.zeros((1, 0)))


@pytest.mark.skipif(not Dm.mlx_available(), reason="sae/transcoder.py needs MLX")
@pytest.mark.parametrize("kind,opts", [("mlp", {"skip": True}), ("dense", {})] + [("sparse", o) for o in SPARSE])
def test_against_sae_transcoder(hyb, tmp_path, kind, opts):
    import mlx.core as mx

    from sae import transcoder as ST
    f = write(tmp_path, "t.npz", kind, layer=1, seed=4, **opts)
    p, cfg, _ = ST.load(f)
    d = Dm.Dictionary.load(f, model=hyb)
    mid = Dm.trace(hyb, IDS).mid[1]
    h = d.ffn_input(mid)
    want = np.array(ST.forward(p, cfg, mx.array(h * cfg.norm_in))["y"]) / cfg.norm_out
    assert np.allclose(d(mid), want, rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------ the input transform on the hybrid

def test_input_is_the_models_ffn_input(tmp_path):
    """ffn_input(Trace.mid[l]) is what sae/acts.py dumps for site ffn_in (and in ffn_out's in / ina), bit for bit; the
    linear form (mid * in_gain) * in_scale(mid) is within half an int8 step of it."""
    from sae import acts as SA
    s = make_hybrid(tmp_path / "run")
    b = HybridRefBackend(s)
    toks = np.array([0, 5, 9, 3, 7, 7, 1, 30, 12, 44, 2, 9, 60, 61, 8, 1, 4, 4, 33, 2, 1, 0, 9, 13, 52, 18, 7, 66,
                     3, 3, 5, 6], np.uint16)
    binp = tmp_path / "t.bin"
    toks.tofile(binp)
    for layer in range(2):
        write(tmp_path / f"d{layer}", "t.npz", "mlp", layer=layer)
        d = Dm.Dictionary.load(tmp_path / f"d{layer}" / "t.npz", model=b)
        x, u, _, _ = SA.reference(s, binp, layer, 32, site="ffn_in")
        ex = {}
        SA.reference(s, binp, layer, 32, site="ffn_out", extra=ex)
        for w in range(2):
            mid = Dm.trace(b, toks[16 * w:16 * (w + 1)].tolist()).mid[layer]
            h = d.ffn_input(mid)
            dump = SA.to_real(x[16 * w:16 * (w + 1)], u[16 * w:16 * (w + 1)], "int8")
            assert h.dtype == np.float32 and np.array_equal(h, dump)
            assert np.array_equal(h, SA.to_real(ex["in"][16 * w:16 * (w + 1)], ex["ina"][16 * w:16 * (w + 1)], "int8"))
            lin = (mid * d.in_gain) * d.in_scale(mid)[:, None]
            step = u[16 * w:16 * (w + 1)] / 2.0 ** 24
            assert (np.abs(lin - h) <= 0.5 * step[:, None] * (1 + 1e-3) + 1e-7).all()
            assert np.abs(lin - h).max() > 0                 # the int8 rounding is real


def test_splice(hyb, tmp_path):
    """A tc-mlp exact on a window (feature t fires at position t only and writes position t's FFN output) reproduces
    the clean logits through spliced_logits; every kind gives a finite delta_nll."""
    tr = Dm.trace(hyb, IDS)
    for layer in range(2):
        f = write(tmp_path, f"e{layer}.npz", "mlp", layer=layer)
        d = Dm.Dictionary.load(f, model=hyb)
        H = d.ffn_input(tr.mid[layer]).astype(np.float64) * d.norm_in
        out = tr.x[layer + 1] - tr.mid[layer]
        T = len(IDS)
        p = {"W_enc": np.linalg.pinv(H), "b_enc": np.zeros(T), "W_dec": out * d.norm_out, "b_dec": np.zeros(D)}
        e = Dm.TCDictionary(p, dict(d.cfg, n=T, k=1), site=f"ffn.{layer}", gm=d.gm)
        assert np.array_equal(np.argmax(e.encode(tr.mid[layer]), 1), np.arange(T))
        assert np.abs(e(tr.mid[layer]) - out).max() < 0.25 / Dm.Q16
        assert np.array_equal(Dm.spliced_logits(hyb, IDS, f"ffn.{layer}", e), tr.logits)
    for kind, opts in (("mlp", {"skip": True}), ("sparse", {"code": "trit", "r": 8}), ("dense", {})):
        d = Dm.Dictionary.load(write(tmp_path, f"{kind}.npz", kind, layer=1, **opts), model=hyb)
        m = Dm.evaluate(hyb, d, [IDS, IDS[3:] + [4, 5]])
        assert math.isfinite(m["delta_nll"]) and m["delta_nll"] != 0 and math.isfinite(m["fvu"])
        assert (m["dead_frac"] is None) == (kind == "dense")


def test_dashboards(hyb, tmp_path):
    windows = [IDS, [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]]
    d = Dm.Dictionary.load(write(tmp_path, "m.npz", "mlp", layer=0), model=hyb)
    fs = Dm.dashboards(hyb, d, windows)
    assert len(fs) == 48 and all(len(f["top_logits"]) == 10 for f in fs if f["density"] > 0)
    assert all("token_entropy" in f for f in fs if f["density"] > 0) and "unit" not in fs[0]
    for code in ("binary", "trit"):
        s = Dm.Dictionary.load(write(tmp_path, f"s{code}.npz", "sparse", layer=1, code=code, r=8), model=hyb)
        fs = Dm.dashboards(hyb, s, windows)
        assert len(fs) == 24 and [f["unit"] for f in fs[:2]] + [fs[12]["unit"]] == ["x0", "x1", "y0"]
        live = [f for f in fs if f["density"] > 0]
        assert live and all(len(f["top_logits"]) == 10 and (f["examples"] or f["neg_examples"]) for f in live)
        assert all(f["top_logits"] == [] for f in fs if f["density"] == 0)
        assert sum(f["density"] for f in fs[:12]) == pytest.approx(4.0) == sum(f["density"] for f in fs[12:])
        assert ("neg_examples" in fs[0]) == (code == "trit") and "mean output direction" in s.meta["logit_effects"]
        # the logit effects are the unit directions' through the embedding
        W = s.unit_directions(Dm.collect(hyb, windows, ["ffn.1"])["ffn.1"][0])
        f0 = live[0]
        eff = W[f0["id"]].astype(np.float64) @ Dm.unembed(hyb).T
        assert f0["top_logits"][0][0] == int(np.argmax(eff))
    dd = Dm.Dictionary.load(write(tmp_path, "d.npz", "dense", layer=0), model=hyb)
    assert Dm.dashboards(hyb, dd, windows) == []


# ------------------------------------------------------------------ attribution

@pytest.mark.parametrize("skip", [False, True])
def test_graph_exact_with_tc_mlp(hyb, tmp_path, skip):
    lin = A.linearize(hyb, IDS)
    tcs = {l: Dm.Dictionary.load(write(tmp_path, f"g{l}{skip}.npz", "mlp", layer=l, skip=skip, seed=l), model=hyb)
           for l in range(2)}
    target = int(np.argmax(lin.trace.logits[-1]))
    at = A.Attribution(lin, tcs, target)
    assert len(at.feat_rows) == at.nF == 2 * 6 * len(IDS) - (at.f_act == 0).sum()
    w = lin.readout(target, at.pos)
    assert abs(at.rows[0].sum() - w @ lin.x[-1][at.pos]) < 1e-9 * max(1, abs(at.values[0]))
    fr = at.feat_rows
    assert np.allclose(at.values[1:] + at.f_const[fr], at.f_act[fr], rtol=0, atol=1e-9)
    for l in range(2):                                        # features + errors (skip, b_dec, error) = the FFN output
        sel = at.f_layer == l
        dec = np.zeros_like(lin.x[l + 1])
        np.add.at(dec, at.f_pos[sel], at.f_act[sel, None] * tcs[l].W_dec[at.f_feat[sel]])
        assert np.allclose(dec + at.err_ffn[l], lin.x[l + 1] - lin.mid[l], rtol=0, atol=1e-9)
        # the frozen in_scale factor: the linear pre-activation is the exact one up to the int8 rounding (c ~ 1)
        pre = tcs[l].pre(lin.mid[l])[at.f_pos[sel], at.f_feat[sel]]
        assert np.allclose(at.f_pre[sel], pre, rtol=0.02, atol=0.02)
        c = at.f_act[sel] / at.f_pre[sel]
        assert np.abs(c - 1).max() < 0.05 and np.abs(c - 1).max() > 0
    g = A.graph(hyb, IDS, tcs)
    assert g["notes"] == [] and any(n["type"] == "feature" for n in g["nodes"])
    json.dumps(g)


def test_graph_refuses_sparse_and_dense(hyb, tmp_path):
    mlp = Dm.Dictionary.load(write(tmp_path, "m.npz", "mlp", layer=0), model=hyb)
    sp = Dm.Dictionary.load(write(tmp_path, "s.npz", "sparse", layer=1, code="trit"), model=hyb)
    de = Dm.Dictionary.load(write(tmp_path, "d.npz", "dense", layer=1), model=hyb)
    for tc, what in ((sp, "tc-sparse trit k4 n12"), (de, "tc-dense n6")):
        with pytest.raises(A.Unsupported, match=f"ffn.1 is a {what}: attribution graphs trace TopK-MLP"):
            A.graph(hyb, IDS, {0: mlp, 1: tc})
        with pytest.raises(A.Unsupported):
            A.Attribution(A.linearize(hyb, IDS), {1: tc}, 3)
        g = A.graph(hyb, IDS, {0: mlp, 1: tc}, on_unsupported="error")
        assert len(g["notes"]) == 1 and "error nodes" in g["notes"][0]
        assert {n["layer"] for n in g["nodes"] if n["type"] == "feature"} <= {0}


# ------------------------------------------------------------------ the server

def get(base, path):
    return json.loads(urllib.request.urlopen(base + path).read())


def status(fn):
    with pytest.raises(urllib.error.HTTPError) as e:
        fn()
    return e.value.code, json.loads(e.value.read())


def test_endpoints(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    s = make_hybrid(tmp_path / "run", V=tok.vocab)
    dd = s / "dictionaries"
    write(dd, "l0-mlp.npz", "mlp", layer=0)
    write(dd, "l1-sparse.npz", "sparse", layer=1, code="trit", r=8)
    b = HybridRefBackend(s)
    windows = [[0] + tok.encode("the cat sat in the sun and"), [0] + tok.encode("a little cat liked to play")]
    for f in sorted(dd.glob("*.npz")):                        # dashboards, as `add` writes them
        d = Dm.Dictionary.load(f, model=b)
        Dm.dashboards(b, d, windows)
        d.save(f)
    chat = Chat(b, tok, name="hyb")
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        sites = {x["site"]: x for x in get(base, "/api/dicts")["sites"]}
        assert sites["ffn.1"]["arch"] == "tc-sparse trit k4 n12 r8" and sites["ffn.1"]["signed"]
        assert (sites["ffn.1"]["code"], sites["ffn.1"]["units"], sites["ffn.1"]["graphable"]) == ("tc-sparse", 12, False)
        assert (sites["ffn.0"]["code"], sites["ffn.0"]["F"], sites["ffn.0"]["graphable"]) == ("tc-mlp", 48, True)
        page = get(base, "/api/dict/features?site=ffn.1&limit=30")
        assert page["total"] == 24 and page["units"] == 12
        f = get(base, "/api/dict/feature?site=ffn.1&id=13")
        assert f["unit"] == "y1" and "x code" in f["features_note"]
        r = json.loads(post(base + "/api/inspect", {"text": "the cat sat in the sun"}))
        tid, T = r["trace"], len(r["tokens"])
        fa = get(base, f"/api/inspect/features?trace={tid}&site=ffn.1&pos=2&feature=13")
        assert fa["active"] == [8] * T and len(fa["features"]) == 8
        want = chat.dictionary("hyb", "ffn.1").encode(chat.traced(tid)["trace"].mid[1])
        assert np.allclose(fa["feature"]["acts"], want[:, 13], atol=1e-6)
        g = json.loads(post(base + "/api/graph", {"trace": tid, "pos": -1}))
        assert len(g["notes"]) == 1 and "ffn.1 is a tc-sparse" in g["notes"][0]
        # only untraceable transcoders: the graph answers 400 with the reason
        (dd / "l0-mlp.npz").unlink()
        write(dd, "l0-dense.npz", "dense", layer=0)
        chat.dicts.clear()
        assert get(base, "/api/dicts")["sites"][0]["features_note"].startswith("no features (dense transcoder)")
        r = json.loads(post(base + "/api/inspect", {"text": "the cat"}))
        assert get(base, f"/api/inspect/features?trace={r['trace']}&site=ffn.0&pos=1")["features"] == []
        code, e = status(lambda: post(base + "/api/graph", {"trace": r["trace"], "pos": -1}))
        assert code == 400 and "attribution graphs trace TopK-MLP transcoders only" in e["error"]
    finally:
        httpd.shutdown()
