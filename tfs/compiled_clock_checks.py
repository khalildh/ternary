"""Exact architectural parity checks for the bounded clock experiment."""
import numpy as np


def compare(a,b):
    assert a.tokens==b.tokens and a.state==b.state
    assert a.owners==b.owners and a.positions==b.positions
    assert a.skill_calls==b.skill_calls
    assert a.records==b.records
    assert a.events==b.events and a.registry_events==b.registry_events
    assert a.registry_tokens==b.registry_tokens
    assert np.array_equal(a.logits,b.logits)
    assert a.base.pos==b.base.pos
    assert a.forbidden_nonzero==b.forbidden_nonzero==0
    assert a.layer_checks==b.layer_checks
    for key in ('KT','KS','VT','VS','xlast','tlast'):
        assert np.array_equal(getattr(a.base,key),getattr(b.base,key)),key
    expected=np.bincount(a.owners,minlength=b.nets.capacity)
    assert np.array_equal(b.memory['c'],expected)
    assert b.pending[0]==int(a.pending is not None)
    if a.pending is not None:assert b.pending[1]==a.pending
