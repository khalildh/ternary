"""Native-neuron attribution graphs (chat/neuron_graph.py, docs/attribution.md, Native-neuron graphs) on tiny random
models: every target's direct contributions sum to its value (exact), the nodes' activations are the trace's, the
linear replacement reproduces the trace (exactly with the quantization gaps, within them without), ablating the
top-influence neurons moves the logit as the graph predicts (correlation), pruning caps, JSON, the endpoint."""

import json

import numpy as np
import pytest
from test_attribution import IDS, hybrid, intmodel  # noqa: F401 (fixtures)
from test_chat import post
from test_int_forward import random_float_model

from lens import attribution as A
from lens import neuron_graph as NG
from chat.engine import RefBackend
from tern import intref as R


def backends(intmodel, hybrid):  # noqa: F811
    return [("int", RefBackend(intmodel)), ("hybrid", hybrid)]


def attribution(b, ids=IDS, **kw):
    lin, ffns = NG.frozen(b, ids)
    target = int(np.argmax(lin.trace.logits[-1]))
    return lin, ffns, NG.NeuronAttribution(lin, ffns, target, **kw)


def test_totals_are_exact(intmodel, hybrid):  # noqa: F811
    for name, b in backends(intmodel, hybrid):
        lin, _, at = attribution(b)
        assert len(at.feat_rows) == at.nF > 0, name
        w = lin.readout(at.target, at.pos)
        assert abs(at.rows[0].sum() - w @ lin.x[-1][at.pos]) < 1e-9
        # every neuron row sums to the neuron's activation (no constant: no bias, no transcoder)
        assert np.allclose(at.values[1:], at.f_act[at.feat_rows], rtol=0, atol=1e-9), name
        # both poles are nodes; the frozen gate times the linear pre-activation is the activation
        assert (at.f_act < 0).any() and (at.f_act > 0).any()
        assert np.allclose(at.f_gain * at.f_pre, at.f_act, rtol=1e-12, atol=0)
        # the error nodes hold the attention and FFN quantization gaps only (no reconstruction error): small
        for l in range(lin.n_layers):
            out = lin.x[l + 1] - lin.mid[l]
            assert np.linalg.norm(at.err_ffn[l]) < 0.03 * np.linalg.norm(out), name


def test_activations_are_the_trace(intmodel, hybrid):  # noqa: F811
    _, b = backends(intmodel, hybrid)[0]
    lin, ffns = NG.frozen(b, IDS)
    for l, f in enumerate(ffns):
        assert np.array_equal(f.h, lin.trace.ffn[l])                    # SiLU(gate) * up, Q16 -> real
        assert np.array_equal(f.node, f.h != 0)                           # every nonzero neuron is a node
    # the graph's neuron nodes carry the trace's values
    g = NG.graph_of(lin, ffns, node_threshold=1.0, edge_threshold=1.0, max_nodes=10_000)
    neurons = [n for n in g["nodes"] if n["type"] == "neuron"]
    assert neurons and all(n["activation"] == lin.trace.ffn[n["layer"]][n["pos"], n["unit"]] for n in neurons)
    assert all(n["pole"] == ("+" if n["activation"] > 0 else "-") for n in neurons)
    assert all(n["label"] == f"L{n['layer']}/n{n['unit']}" + ("+" if n["pole"] == "+" else "−") for n in neurons)
    assert {"gate", "up", "pre", "frozen_gate"} <= set(neurons[0])
    # the hybrid: a code unit's activation is its real code c8 ac / 2^32; the trace has c8 / CQ
    lin, ffns, _ = attribution(hybrid)
    for l, f in enumerate(ffns):
        F = f.F
        c8 = np.rint(lin.trace.ffn[l] * hybrid.cfg.CQ).astype(np.int64)
        assert np.array_equal(c8, f.c8)
        want = np.concatenate([c8[:, :F] * f.ac[:, :1], c8[:, F:] * f.ac[:, 1:]], 1) / 2.0 ** 32
        assert np.array_equal(f.h, want) and np.array_equal(f.node, want != 0)
        # the units' writes decompose the cube's output up to its final rounding (half a Q16 unit per element)
        out = lin.x[l + 1] - lin.mid[l]
        assert np.abs(out - f.out(f.h)).max() <= 2.0 ** -16


def test_linear_replacement_reproduces_the_trace(intmodel, hybrid):  # noqa: F811
    for name, b in backends(intmodel, hybrid):
        lin, ffns = NG.frozen(b, IDS)
        # all sources at their actual values (the gaps in the error nodes): the trace, exactly
        xs, mids = NG.replay(lin, ffns)
        assert all(np.allclose(a, c, rtol=0, atol=1e-9) for a, c in zip(xs + mids, lin.x + lin.mid)), name
        # without the gaps: the linearized model's own stream, off by the quantization gaps attribution.py reports
        xs, mids = NG.replay(lin, ffns, gaps=False)
        assert np.allclose(mids[0] - lin.mid[0], -lin.attn_res[0], rtol=0, atol=1e-9)
        gaps = NG.ffn_gaps(lin, ffns)
        assert np.allclose(xs[1] - lin.x[1], mids[0] - lin.mid[0] - gaps[0] +
                           ffns[0].out(ffns[0].sigma * ffns[0].pre_of(mids[0]) - ffns[0].h), rtol=0, atol=1e-9)
        g = NG.graph_of(lin, ffns)
        gap = max(g["stats"]["attn_gap"] + g["stats"]["ffn_gap"])
        assert 0 < gap < 0.03
        for l in range(1, lin.n_layers + 1):
            assert np.linalg.norm(xs[l] - lin.x[l]) < 3 * l * gap * np.linalg.norm(lin.x[l]), name
        # the rows' total effects are the linear replacement's (a removed node, recomputed through the stream)
        _, _, at = attribution(b)
        eff = at.total_effects()
        i = int(np.argmax(np.abs(eff[:at.nF])))
        l, t, u = int(at.f_layer[i]), int(at.f_pos[i]), int(at.f_feat[i])
        z = np.zeros(ffns[l].h.shape, bool)
        z[t, u] = True
        x0, _ = NG.replay(lin, ffns)
        x1, _ = NG.replay(lin, ffns, zero={l: z})
        r = lin.readout(at.target, at.pos)
        assert abs((r @ x0[-1][at.pos] - r @ x1[-1][at.pos]) - eff[i]) < 1e-9


def ablation_agreement(b, k=30):
    """(correlation of the true and the predicted logit change, true / predicted median ratio) over the k
    top-influence nodes, each zeroed alone: true = the integer model's (target logit - mean), predicted = the graph's
    total effect (direct and through the later neurons, frozen everything)."""
    lin, ffns, at = attribution(b)
    infl = at._influence(at.norm, at._target_nodes(), normalized=True)[:at.nF]
    eff = at.total_effects()
    base = NG.ablate(b, IDS, {})
    assert np.array_equal(base, lin.trace.logits)                      # no edit: the reference's logits
    v0 = base[-1, at.target] - base[-1].mean()
    true, pred = [], []
    for i in np.argsort(-infl, kind="stable")[:k]:
        l, t, u = int(at.f_layer[i]), int(at.f_pos[i]), int(at.f_feat[i])
        z = np.zeros(ffns[l].h.shape, bool)
        z[t, u] = True
        lg = NG.ablate(b, IDS, {l: z})[-1]
        true.append(lg[at.target] - lg.mean() - v0)
        pred.append(-eff[i])
    true, pred = np.array(true), np.array(pred)
    return float(np.corrcoef(true, pred)[0, 1]), float(np.median(true / np.where(pred != 0, pred, 1)))


def test_ablation_agrees(intmodel, hybrid):  # noqa: F811
    # measured: int 0.92 (ratio 0.81); hybrid kvq1 0.78 (1.18), kvq4 0.70 - 0.80
    c, ratio = ablation_agreement(RefBackend(intmodel))
    print(f"int: correlation {c:.3f}, true / predicted {ratio:.2f}")
    assert c > 0.8 and 0.5 < ratio < 1.5
    c, ratio = ablation_agreement(hybrid)
    print(f"hybrid: correlation {c:.3f}, true / predicted {ratio:.2f}")
    assert c > 0.5 and ratio > 0


def test_graph_json_pruning_and_groups(intmodel):  # noqa: F811
    b = RefBackend(intmodel)
    pieces = lambda ids: [f"<{i}>" for i in ids]
    g = NG.neuron_graph(b, IDS + [4, 4], pos=len(IDS) - 1, pieces=pieces, max_nodes=30)
    assert json.loads(json.dumps(g)) == g
    assert g["pos"] == len(IDS) - 1 and g["tokens"] == IDS + [4, 4] and g["source"] == "neurons"
    ids = [n["id"] for n in g["nodes"]]
    assert len(ids) == len(set(ids)) <= 30
    assert {n["type"] for n in g["nodes"]} <= {"embedding", "neuron", "error", "logit"}
    assert any(n["type"] == "neuron" for n in g["nodes"])
    assert 0 < g["replacement_score"] < 1 and 0 < g["completeness"] <= 1
    known = set(ids)
    assert g["edges"] and all(e["source"] in known and e["target"] in known for e in g["edges"])
    layer = {n["id"]: n["layer"] for n in g["nodes"]}
    assert all(layer[e["source"]] < layer[e["target"]] or e["target"].startswith("logit") for e in g["edges"])
    for key, u in g["units"].items():
        assert len(u["acts"]) == len(IDS) and len(u["promotes"]) == 5 and key == f"{u['layer']}.{u['unit']}"
    # thresholds: the full graph's edges into the logit sum to its linear value
    small = NG.neuron_graph(b, IDS, node_threshold=0.3, edge_threshold=0.5)
    big = NG.neuron_graph(b, IDS, node_threshold=1.0, edge_threshold=1.0, max_nodes=100_000)
    assert len(small["nodes"]) <= len(big["nodes"]) and len(small["edges"]) < len(big["edges"])
    into = sum(e["weight"] for e in big["edges"] if e["target"].startswith("logit"))
    assert abs(into - big["stats"]["linear_value"]) < 1e-9
    # the kept-column pruning is attribution.py's (every row computed)
    lin, ffns, at = attribution(b)
    keep, (kc, em) = at.prune(0.8, 0.98, 60)
    keep2, em2 = A.Attribution.prune(at, 0.8, 0.98, 60)
    assert np.array_equal(keep, keep2) and np.array_equal(em, em2[:, kc]) and not em2[:, np.setdiff1d(
        np.arange(at.n), kc)].any()
    # a row cap: the rest stay sources, the totals exact
    at = NG.NeuronAttribution(lin, ffns, at.target, max_rows=7)
    assert len(at.feat_rows) == 7
    assert np.allclose(at.values[1:], at.f_act[at.feat_rows], rtol=0, atol=1e-9)
    assert abs(at.rows[0].sum() - lin.readout(at.target, at.pos) @ lin.x[-1][at.pos]) < 1e-9
    at = NG.NeuronAttribution(lin, ffns, at.target, max_entries=at.n * 4)
    assert len(at.feat_rows) == 3
    # output-side only: no rows, every unit a source
    g0 = NG.neuron_graph(b, IDS, inputs=False)
    assert g0["stats"]["neuron_rows"] == 0 and all(not e["target"].startswith("n.") for e in g0["edges"])
    # supernodes: one node per (layer, unit), edges summed
    gu = NG.neuron_graph(b, IDS, node_threshold=1.0, edge_threshold=1.0, max_nodes=100_000, group="unit")
    sup = [n for n in gu["nodes"] if n["type"] == "neuron"]
    assert len({(n["layer"], n["unit"]) for n in sup}) == len(sup) and any(len(n["positions"]) > 1 for n in sup)
    into_u = sum(e["weight"] for e in gu["edges"] if e["target"].startswith("logit"))
    assert abs(into_u - into) < 1e-9
    acts = {(n["layer"], n["unit"]): 0.0 for n in sup}
    for n in big["nodes"]:
        if n["type"] == "neuron":
            acts[(n["layer"], n["unit"])] += n["activation"]
    assert all(abs(n["activation"] - acts[(n["layer"], n["unit"])]) < 1e-9 for n in sup)
    with pytest.raises(IndexError):
        NG.neuron_graph(b, IDS, pos=len(IDS))
    with pytest.raises(ValueError):
        NG.neuron_graph(b, IDS, group="layer")


def test_hybrid_graph(hybrid):  # noqa: F811
    g = json.loads(json.dumps(NG.neuron_graph(hybrid, IDS, node_threshold=1.0, edge_threshold=1.0, max_nodes=10_000)))
    assert g["unit_kind"] == "code" and any("straight-through" in n for n in g["notes"])
    codes = [n for n in g["nodes"] if n["type"] == "neuron"]
    assert codes and {n["half"] for n in codes} == {"x", "y"} and all(n["approx_inputs"] for n in codes)
    assert any(n["activation"] < 0 for n in codes) and any(n["activation"] > 0 for n in codes)
    assert all(bool(e.get("approx")) == e["target"].startswith("n.") for e in g["edges"])
    into = sum(e["weight"] for e in g["edges"] if e["target"].startswith("logit"))
    assert abs(into - g["stats"]["linear_value"]) < 1e-9


def test_endpoint_both_kinds(tmp_path):
    """POST /api/graph: kind neurons | features; the default is features with transcoders, else neurons."""
    from test_chat_features import feature_server, get, status
    _, _, httpd, base = feature_server(tmp_path, sites=("ffn.0", "ffn.1"), extra_models=[("bare", ())])
    try:
        tid = json.loads(post(base + "/api/inspect", {"text": "the cat sat on"}))["trace"]
        g = json.loads(post(base + "/api/graph", {"trace": tid, "pos": -1}))
        assert g.get("source") != "neurons" and any(n["type"] == "feature" for n in g["nodes"])
        g = json.loads(post(base + "/api/graph", {"trace": tid, "pos": -1, "kind": "neurons", "max_nodes": 40}))
        assert g["source"] == "neurons" and g["trace"] == tid and len(g["nodes"]) <= 40
        assert any(n["type"] == "neuron" for n in g["nodes"]) and str(g["target"]["id"]) in g["pieces"]
        assert all(str(t) in g["pieces"] for u in g["units"].values() for t, _ in u["promotes"])
        g = json.loads(post(base + "/api/graph", {"trace": tid, "pos": 1, "kind": "neurons", "group": "unit"}))
        assert g["group"] == "unit" and g["pos"] == 1
        assert status(lambda: post(base + "/api/graph", {"trace": tid, "pos": 1, "kind": "dense"}))[0] == 400
        assert status(lambda: post(base + "/api/graph", {"trace": tid, "pos": 1, "kind": "neurons",
                                                          "group": "x"}))[0] == 400
        t2 = json.loads(post(base + "/api/inspect", {"model": "bare", "text": "the cat"}))["trace"]
        g = json.loads(post(base + "/api/graph", {"trace": t2, "pos": 1}))
        assert g["source"] == "neurons" and g["kind"] == "int"
        assert status(lambda: post(base + "/api/graph", {"trace": t2, "pos": 1, "kind": "features"}))[0] == 404
        assert get(base, f"/api/inspect/pos?trace={tid}&pos=1")["pos"] == 1
    finally:
        httpd.shutdown()


def test_no_layers(tmp_path):
    p = tmp_path / "m0.npz"
    np.savez(p, **R.quantize_model(random_float_model(1, layers=0)))
    g = NG.neuron_graph(RefBackend(p), IDS, node_threshold=1.0, edge_threshold=1.0)
    assert {n["type"] for n in g["nodes"]} == {"embedding", "logit"} and g["replacement_score"] == 1.0

