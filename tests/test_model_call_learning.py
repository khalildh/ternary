import numpy as np
import pytest
from scripts.model_call_learning import exclusions,origin_targets,PLAN

def test_frozen_workload_pairs_exclude_reversed_and_cross_operation_reuse():
    plan,pairs,demos=exclusions()
    assert plan['plan_id']==PLAN and len(pairs)==15
    assert pairs=={(0,0),(0,4),(1,1),(1,2),(1,3),(2,5),(2,7),(3,6),(0,2),(2,6),(3,9),(4,4),(4,8),(5,9),(7,7)}
    assert demos=={(12,31),(1,9)}
    excluded=pairs|demos
    for a,b in excluded:
        assert tuple(sorted((b,a))) in excluded

def test_policy_origin_masks_shift_targets_without_learning_prompt_or_reply():
    tokens=[0,100,101,178357,50,178365,178366,55,178365,200,201]
    origins,mask,targets=origin_targets(tokens,3,6,9)
    assert origins.tolist()==[0,0,0,1,1,1,2,2,2,3,3]
    assert mask.tolist()==[0,0,0,1,1,1,0,0,0,1,1]
    assert targets.tolist()==[-1,-1,178357,50,178365,-1,-1,-1,200,201]
    assert targets[2]==tokens[3] # CALL opener is a loss-bearing next-token target.
    assert np.all(targets[5:8]==-1) # Both reply framing tokens and body are opaque.

@pytest.mark.parametrize('bounds',[(0,2,3),(2,2,3),(1,3,3),(1,2,4)])
def test_mask_rejects_empty_or_overlapping_spans(bounds):
    with pytest.raises(ValueError):origin_targets([0,1,2,3],*bounds)

def test_captured_call_json_is_excluded_from_post_reply_answer():
    import json
    from pathlib import Path
    from scripts.model_call_learning import answer_policy_ids
    data=json.loads((Path(__file__).parent/'fixtures/model_call_answer_trace.json').read_text())
    all_ordinary=answer_policy_ids(data['traces'])
    assert len(all_ordinary)>len(data['expected_answer_ids'])
    assert answer_policy_ids(data['traces'],data['reply_end'])==data['expected_answer_ids']==[33,33]
    # A different actor, forced result, or denied proposal cannot become the answer.
    traces=np.asarray(data['traces']).copy()
    for field,value in ((0,1),(2,1),(13,0),(14,1)):
        bad=traces.copy();bad[-2:,field]=value
        assert answer_policy_ids(bad,data['reply_end'])==[]

def test_request_gate_binds_operation_both_operands_nonce_and_ticket():
    from scripts.model_call_learning import request_matches
    row=dict(a=5,b=6,op='add');nonce=[1,2,3,4];lo=100
    words=[7,*nonce,1,5,lo,lo+11,lo+1,lo+12,lo+5]
    assert request_matches(words,row,lo,nonce,7)
    swapped=words.copy();swapped[8],swapped[10]=swapped[10],swapped[8]
    assert request_matches(swapped,row,lo,nonce,7)
    for field,value in ((0,8),(1,99),(5,5),(8,lo+10),(9,lo+3),(10,lo+13)):
        bad=words.copy();bad[field]=value
        assert not request_matches(bad,row,lo,nonce,7)
