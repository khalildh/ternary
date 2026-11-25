import numpy as np
from scripts.model_call_first_turn import first_turn


def trace(token,actor=0,role=0,committed=1,denied=0):
    t=np.zeros(16,dtype=np.int64);t[[0,1,2,6,13,14]]=[actor,token,role,100+token,committed,denied]
    return t


def test_post_turn_call_and_answer_are_excluded():
    t=np.stack([trace(32),trace(4),trace(178362),trace(42)])
    kept,position,index=first_turn(t,[0,1,2,3,4])
    assert kept[:,1].tolist()==[32] and position==104 and index==1


def test_other_actor_forced_denied_and_uncommitted_tokens_do_not_end_turn():
    t=np.stack([trace(4,actor=1),trace(4,role=1),trace(4,denied=1),trace(4,committed=0),trace(32)])
    kept,position,index=first_turn(t,[0,1,2,3,4])
    assert len(kept)==5 and position is None and index is None
