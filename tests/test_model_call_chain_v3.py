"""A correct last reply cannot conceal a missing, reordered or late earlier call."""
import numpy as np
from scripts.model_call_chain_v3 import ordered_before_end,call_spans


def test_all_three_protected_boundaries_are_required():
    steps=[dict(reply_start=20,reply_end=27),dict(reply_start=45,reply_end=50),dict(reply_start=70,reply_end=75)]
    spans=[(10,20),(30,45),(55,70)]
    assert ordered_before_end(steps,spans,80)
    assert not ordered_before_end(steps[1:],spans[1:],80)
    assert not ordered_before_end(steps,[(10,20),(26,45),(55,70)],80)
    assert not ordered_before_end(steps,[(10,21),(30,45),(55,70)],80)
    assert not ordered_before_end(steps,spans,75)
    assert not ordered_before_end(steps,spans,60)


def trace(token,position,role=0):
    t=np.zeros(16,np.int64);t[[1,2,6,13]]=[token,role,position,1];return t


def test_only_committed_policy_call_spans_count():
    t=np.stack([trace(100,11),trace(101,20),trace(101,27,4),trace(100,31),trace(101,45)])
    assert call_spans(t,100,101)==[(10,20),(30,45)]
    assert call_spans(np.stack([trace(100,11),trace(100,12),trace(101,20)]),100,101) is None
    assert call_spans(np.stack([trace(100,11)]),100,101) is None
