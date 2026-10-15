"""SAE interpretability tools (docs/sae_interp.md): the sign-coherence metric on planted bipolar latents, the
LLM-free monosemanticity proxies and sparse probing, the binary SAE, splitting latents with unrelated polarities,
antipodal pair initialization, and autointerp's prompts and scoring with a stand-in LLM."""

import json
import re

import numpy as np
import pytest

pytest.importorskip("mlx.core")


def test_coherence_separates_planted_bipolar_from_unrelated():
    """Latents whose two polarities fire in the same contexts are coherent bipolar, latents packing a + feature of
    one source and a - feature of another are unrelated; one-sided latents are counted apart; the null's false
    positive rate stays low and split halves of a unit are always related."""
    from sae import interp as IP
    from sae import synth
    es, codes, p, cfg, truth = synth.planted_polarity(seed=1)
    c = IP.coherence(es, codes, p, cfg, n_eval=100)
    s = c["summary"]
    lat = c["pairs"][:, 0] // 2
    assert set(lat) == set(range(len(truth)))                    # exactly the planted two-sided latents
    assert s["one_sided"] == cfg.m - len(truth)
    coh = dict(zip(lat, c["coherent"]))
    assert np.mean([coh[j] for j in range(len(truth)) if truth[j]]) >= 0.9
    assert np.mean([coh[j] for j in range(len(truth)) if not truth[j]]) <= 0.1
    assert s["null_coherent_frac"] < 0.15 and s["halves_coherent_frac"] >= 0.95
    # the label-free signals alone (the trainer's split uses them) separate them too
    c2 = IP.coherence(es, codes, p, cfg, n_eval=100, signals=("co", "res"))
    coh2 = dict(zip(c2["pairs"][:, 0] // 2, c2["coherent"]))
    assert np.mean([coh2[j] == truth[j] for j in range(len(truth))]) >= 0.9


def test_unit_stats_and_sparse_probing_on_planted_data():
    """Topic latents fire on one source each: a single pooled unit probes the source well above chance; unit
    statistics are in range."""
    from sae import interp as IP
    from sae import synth
    es, codes, p, cfg, _ = synth.planted_polarity(seed=2)
    st, per = IP.unit_stats(es, codes)
    assert 0 < st["units"] <= 2 * cfg.m and 0 < st["source_purity"] <= 1 and st["token_entropy"] > 0
    topic = 2 * (60 + np.arange(4))                              # the + units of source 0's topic latents ...
    assert (per["source_purity"][topic] > 0.99).all()            # ... fire on source 0 only
    pr = IP.probe_summary(IP.sparse_probing(es, codes, ks=(1, 5)))
    assert pr["source"]["1"] > 0.9, pr


def test_binary_sae_recovers_one_sided_atoms():
    """The binary kind (codes in {0, 1}, exactly k per row) finds every atom of non-negative synthetic data."""
    from sae import metrics as MT
    from sae import model as SM
    from sae import synth
    from sae import train as T
    rows, D = synth.sparse_data(20000, 32, 48, 3, signed=False, seed=0)
    ev, _ = synth.sparse_data(4000, 32, 48, 3, signed=False, seed=0)
    for kw in ({}, dict(pre_norm=True, gain=True, anneal=0.5)):
        p, cfg, _ = T.train(rows, 32, 64, 3, kind="binary", steps=1500, batch=256, lr=1e-3, quiet=True,
                            dead_tokens=20000, **kw)
        assert synth.recovered(D, np.array(p["W_dec"])) >= 0.95
        met = MT.evaluate(p, cfg, ev)
        assert met["fvu"] < 0.15 and met["l0"] == 3 and met["levels"] == {"1": 3 * len(ev)}, met
        idx, vals, _, s = SM.encode(p, cfg, ev.x[:100])
        assert set(np.unique(vals)) == {1.0} and (s >= 0).all() and not cfg.signed


def test_split_unrelated_and_pair_init():
    """Splitting marks latents one-sided (their codes are +1 only) and keeps recovering the atoms; pair_init starts
    the second half of the dictionary as the negation of the first; one_sided survives save / load."""
    import tempfile
    from sae import model as SM
    from sae import synth
    from sae import train as T
    rs, Ds = synth.sparse_data(20000, 32, 48, 3, signed=True, seed=0)
    p, cfg, h = T.train(rs, 32, 64, 3, kind="trit", steps=1200, batch=256, lr=1e-3, quiet=True, dead_tokens=20000,
                        split_at=(0.3,), split_r=0.35, log_every=400)
    os_ = np.array(p["one_sided"])
    assert h[-1]["splits"][0]["split"] == os_.sum() - h[-1]["splits"][0]["moved"] or os_.sum() > 0
    idx, vals, _, _ = SM.encode(p, cfg, rs.x[:2000])
    assert (vals[os_[idx] > 0] > 0).all()                         # one-sided latents fire + only
    assert synth.recovered(Ds, np.array(p["W_dec"])) >= 0.9
    with tempfile.TemporaryDirectory() as td:
        SM.save(f"{td}/s.npz", p, cfg)
        q, c2, _ = SM.load(f"{td}/s.npz")
    np.testing.assert_array_equal(np.array(q["one_sided"]), os_)
    p0, _, _ = T.train(rs, 32, 64, 3, kind="binary", steps=1, batch=256, lr=1e-9, quiet=True, pair_init=True)
    W = np.array(p0["W_dec"])
    np.testing.assert_allclose(W[32:], -W[:32], atol=1e-5)


def test_antipodal_pairs():
    import mlx.core as mx
    from sae import interp as IP
    rng = np.random.default_rng(0)
    W = rng.normal(size=(10, 16))
    W[7] = -W[2] + 0.01 * rng.normal(size=16)
    pr, best = IP.antipodal_pairs({"W_dec": mx.array(W.astype(np.float32))})
    assert pr.tolist() == [[2, 7]] and (best < -0.8).sum() == 2


def test_autointerp_with_a_stand_in_llm():
    """Explain-then-detect with a fake LLM that 'understands' the feature: it answers 1 for windows containing the
    feature's token; detection is then perfect, and the prompts mark active tokens << >> only when explaining."""
    from sae import autointerp as AI
    from sae import interp as IP
    from sae import synth
    es, codes, p, cfg, _ = synth.planted_polarity(seed=3)
    vocab = type("V", (), {})()
    vocab.text = [f" w{i}" for i in range(int(es.tok.max()) + 1)]
    W = AI.Windows(es, codes, vocab)
    u = 2 * 60                                                    # source 0's first topic latent, + side
    seen = []

    def llm(system, prompt, max_tokens=400):
        seen.append((system, prompt))
        if system == AI.EXPLAIN_SYS:
            return "Explanation: text of source 0"
        items = re.findall(r"^\d+\. (.*)$", prompt, re.M)
        src0 = {f" w{t}" for t in range(100)}                     # source 0's tokens
        return json.dumps([int(any(w in src0 for w in re.findall(r" w\d+", it))) for it in items])

    r = AI.score_unit(llm, W, u, True, 10, 10, 0)
    assert r["explanation"] == "text of source 0" and r["hit"] == 1.0 and r["false_alarm"] < 0.5
    assert "<<" in seen[0][1] and "<<" not in seen[1][1]
    s = AI.summarize(dict(units={"0": r}, pairs={}))
    assert s["units"] == 1 and s["detection_mean"] == r["detection"]
