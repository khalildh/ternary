"""edit/toy_storage.py (docs/research_q4_fact_editing_v3.md): the toy's qualitative findings on one seed."""

import numpy as np

from edit import toy_storage as TS


def test_toy_storage_patterns():
    t = TS.Toy(0, n=64, f=24)
    for st, wr in [("cube", "trained"), ("cube", "inserted"), ("upstream", "trained")]:
        full = t.build(st, wr, np.arange(t.n))
        base = t.build(st, wr, t.retain)
        loc = "C"
        z = t.attacks(t.remove(full, "to-zero", loc), loc)
        p = t.attacks(t.remove(full, "to-pad", loc), loc)
        b = t.attacks(base, loc)
        assert t.recall(full, np.arange(t.n)) == 1.0
        assert z["weak"] >= 0.9 and b["weak"] <= 0.1          # zeroed addresses are quiet: a weak rewrite decodes
        assert p["forget"] == 0.0 and p["weak"] == 0.0         # a retargeted address holds the filler
        assert z["relearn"] == 0.0 and z["relearn_A"] == 1.0   # transfer is blind to it (no shared structure)
    full = t.build("cube", "inserted", np.arange(t.n))
    e = t.remove(full, "erase", "C")
    assert np.allclose(e["C"], t.build("cube", "inserted", t.retain)["C"])   # plain writes erase exactly
