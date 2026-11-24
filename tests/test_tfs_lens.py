"""tfs/lensbench.py (docs/tfs_lens.md): the planted filesystem as ground truth for lens/'s tools. On a tiny random
merged checkpoint (the toy tokenizer of tfs/toy.py): the probes' true sources hold the tokens they copy; the
ablation ground truth is per-row forwards; the hookable net run is the net's forward and its knockouts change what it
forces; the frozen linearization of the net sees a copy's source but not the lookup that routed it; the head survey
names the net's prev / latest-marker / lookup heads; the net-aware logit split adds up."""

import numpy as np
import pytest

from tfs import lensbench as LB
from tfs import net as N
from tfs import ref

SMALL = dict(D=32, NL=2, H=2, F=6, KVQ=4, B=2, T=160)


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    from tfs import toy as TY
    d = tmp_path_factory.mktemp("tfs_lens")
    (d / "run").mkdir()
    v0 = TY.toy_tokenizer(d / "run" / "tokenizer.json")
    s = SMALL
    c = IH.Cfg(v0, s["D"], s["NL"], s["H"], s["F"], s["KVQ"], s["B"], s["T"])
    rng = np.random.default_rng(0)
    D, F = s["D"], s["F"]
    parts = [rng.normal(0, 0.05, v0 * D)]
    for _ in range(s["NL"]):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=4, warmup=1)
    w = rng.integers(0, v0, (c.N + 1,))
    tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00001"
    G.save_trainer(tr, src)
    out = d / "fs" / "step_00001"
    M.merge(src, out, log=lambda s: None)
    return out


@pytest.fixture(scope="module")
def toy(step):
    return LB.Toy(step)


def session(toy, calls):
    """A transcript of calls [(kind, path words, text words)] with the net's responses forced (tfs/ref.py Spec)."""
    lay = toy.lay
    sp = ref.Spec(lay, {})
    ids = []

    def put(ts):
        for t in ts:
            ids.append(t)
            sp.feed(t)
            while sp.queue:
                q = sp.queue[0]
                ids.append(q)
                sp.feed(q)

    put([0])
    U, A, E = toy.tm["user"], toy.tm["assistant"], toy.tm["end"]
    for kind, path, text in calls:
        p = [toy.enc(" " + w)[0] for w in path]
        x = [toy.enc(" " + w)[0] for w in text]
        if kind == "write":
            put([U, *toy.enc(f" remember my {' '.join(path)} is {' '.join(text)} ."), E, A])
            put([lay.WRITE, *p, lay.TEXT, *x, lay.END, *toy.enc(" ok ."), E])
        else:                                       # a read: the net answers <|fs_data|> TEXT <|fs_done|>
            put([U, *toy.enc(f" what is my {' '.join(path)} ?"), E, A, lay.READ, *p, lay.END])
            d0 = len(ids) - 1 - ids[::-1].index(lay.DATA)
            put(toy.enc(f" your {' '.join(path)} is") + ids[d0 + 1:-1] + toy.enc(" .") + [E])
    return ids


def read_session(toy):
    """write pet = max, write color = red blue, then read color (file 1: a zeroed lookup reads file 0): the answer
    copies red blue from <|fs_data|>. -> (ids, the position of <|fs_data|>)."""
    ids = session(toy, [("write", ["pet"], ["max"]), ("write", ["color"], ["red", "blue"]), ("read", ["color"], [])])
    return ids, ids.index(toy.lay.DATA)


def test_probes_sources(toy):
    ids, d0 = read_session(toy)
    ps = LB.probes(toy, ids)
    kinds = [p["kind"] for p in ps]
    assert kinds.count("kind") == 3 and kinds.count("path_write") == 2 and kinds.count("path_read") == 1
    assert kinds.count("text_write") == 3 and kinds.count("answer") == 2, kinds
    for p in ps:
        assert p["pos"] + 1 < len(ids) and ids[p["pos"] + 1] == p["target"]
        if p["kind"] != "kind":
            assert [ids[s] for s in p["src"]] == [p["target"]], p      # the source holds the copied token
        assert all(s <= p["pos"] for s in p["src"])
    ans = [p for p in ps if p["kind"] == "answer"]
    assert [p["src"][0] for p in ans] == [d0 + 1, d0 + 2]               # the <|fs_data|> response, not the question
    kind = [p for p in ps if p["kind"] == "kind"]
    assert [toy.piece(ids[p["src"][0]]) for p in kind] == ["remember", "remember", "is"]


def test_ablation_effects_per_row(step, toy):
    hy = LB.Hybrid(step)
    ids, _ = read_session(toy)
    pos, target = 20, ids[21]
    repl = LB.replacements(toy, ids, np.random.default_rng(0))
    eff = LB.ablation_effects(hy.ref, ids, pos, target, repl, rows=7)
    lp0 = LB.logp(hy.ref.forward(np.asarray([ids[:pos + 1]]), want=[pos])[0][0, 0])[target]
    for j in (1, 9, pos):
        x = list(ids[:pos + 1])
        x[j] = int(repl[j])
        lp = LB.logp(hy.ref.forward(np.asarray([x]), want=[pos])[0][0, 0])[target]
        assert eff[j] == pytest.approx(lp0 - lp)
    assert eff[0] == 0
    s = LB.score_positions(np.clip(eff, 0, None), [5], eff)
    assert s["top_truth"] and s["rho"] == pytest.approx(1.0)


def test_net_run_knockouts_and_linearization(step, toy):
    """The net run is Net.forward; at the copied text, the frozen linearization finds the source token and the copy
    head, and misses what routed the read (the lookup by path: its query-key path has no gradient), which the
    knockouts find."""
    net = N.Net(step / "tfs")
    ids, d0 = read_session(toy)
    a, b = net.forward(ids), LB.net_run(net, ids)
    assert np.array_equal(a["vals"], b["vals"])
    for p in b["probs"].values():
        assert np.all(p.sum(1) >= (1 << 15) - p.shape[1]) and np.all(p.max(1) <= 1 << 15)
    f = LB.forced(net, b)
    t = d0 + 1                                     # forcing the first copied token (red), at the first data position
    assert f[t] == ids[t + 1] and LB.case_at(net, b["vals"], t) == "d_copy"
    pos, heads = LB.net_attribution(net, b, t, int(f[t]))
    ko_pos, ko_heads = LB.net_knockouts(net, ids, t, None, toy.words, np.random.default_rng(1))
    src = int(np.argmax(b["probs"]["copy"][t]))
    assert ids[src] == f[t] and ko_pos[src] and pos[src] > 0             # the copied token, found by both
    assert heads["copy"] > 0 and ko_heads["copy"]
    assert ko_heads["lookup_read"] and heads["lookup_read"] == 0        # the routing: knockouts only
    lin = pos[:t + 1] > 0
    assert not np.any(lin & ~ko_pos)                                   # no false positives here
    assert ko_pos.sum() > lin.sum()                                    # but the call's path is missed
    rd = len(ids) - 1 - ids[::-1].index(toy.lay.READ)
    assert ko_pos[rd + 1] and not lin[rd + 1]


def test_net_survey(step, toy):
    net = N.Net(step / "tfs")
    rep, n = LB.net_survey(net, toy, n_windows=12, T=48, ncal=4)
    h = {e["name"]: e for e in rep["heads"]}
    assert n == 12 and len(h) == 51                          # 19 heads + live0..live31 (delete)
    assert h["prev"]["label"] == "rule:prev" and h["last_end"]["label"] == "rule:set"
    assert h["lookup_read"]["label"] == "rule:sink"         # mostly the default (BOS), not "offset-47"
    assert all(e["sharp99"] > 0.9 for e in rep["heads"])     # every head reads one position


def test_decompose(step, toy):
    from tern import intref as R
    net = N.Net(step / "tfs")
    hy = LB.Hybrid(step)
    ids, d0 = read_session(toy)
    for t in (d0 - 1, d0 + 1, 3):
        d = LB.decompose(hy, net, ids, t)
        assert d["total"] == int(R.sat(np.int64(d["base"] + d["bump"]), 32))
        if d["fire"]:
            assert d["target"] == ids[t + 1] and d["lead_bump"] > 256 and "last_mark" in d["net_heads"]
        else:
            assert d["bump"] == 0 and d["net_heads"] == []
    assert LB.decompose(hy, net, ids, d0 - 1)["case"] == "r_data"


def test_hybrid_bench_runs(step):
    r = LB.hybrid_bench(step, 1, max_probes=3, patch_every=2, log=None)
    assert len(r["probes"]) == 3 and r["summary"]["all"]["n"] == 3
    for p in r["probes"]:
        for tool in ("attribution", "attn_sum", "attn_dla_head"):
            assert set(p[tool]) == {"top_src", "top_truth", "mass_src", "rho"}
    assert "patch_head" in r["probes"][0] or "patch_head" not in r["probes"][1]
