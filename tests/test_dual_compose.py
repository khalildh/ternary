"""Compositional generalization with two memories (triadic/dual_compose.py, README section 62)."""

import numpy as np

from triadic import dual_compose as D


def test_split_holds_out_whole_combinations():
    t = D.Task(0.25, 0)
    combo = t.country * D.NK + t.climate
    assert len(t.novel) == 50 and len(t.held) == 30 and len(t.stored) == 120
    assert not set(combo[t.novel]) & set(combo[t.stored])            # novel combinations never stored
    assert set(combo[t.held]) <= set(combo[t.stored])                # held-out cities: seen combinations
    assert set(t.country[t.stored]) == set(range(D.NC)) and set(t.climate[t.stored]) == set(range(D.NK))


def test_factored_frame_answers_unseen_combinations():
    """On combinations never stored, the factored frame with explaining away answers both attributes' facts; copying
    the nearest city or classifying into seen combinations gets one of them wrong, and own facts stay exact."""
    rows, _ = D.run((0.35, 0))
    r = {x["system"]: x for x in rows}
    fx = r["factored frame, explain away"]
    assert fx["novel -> country"] > 0.9 and fx["novel -> climate"] > 0.9 and fx["stored -> own"] == 1.0
    for other in ("nearest city", "flat frame (centroid)"):
        assert min(r[other]["novel -> country"], r[other]["novel -> climate"]) < 0.75
    assert np.isclose(r["E alone"]["stored -> own"], 1.0)
