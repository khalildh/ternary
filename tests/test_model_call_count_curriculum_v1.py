import numpy as np
import pytest
from scripts import model_call_count_data_v1 as D
from scripts import model_call_schema_metrics_v1 as S


def test_masks_protect_all_replies_and_supervise_chat_end():
    tokens=np.array([0,10,11,12,13,14,15,16,17,4],np.int64)
    origin,mask,y=D.targets(tokens,2,[(2,4),(6,7)],[(4,6),(7,8)],(8,10))
    assert mask.tolist()==[0,0,1,1,0,0,1,0,1,1]
    assert y.tolist()==[-1,11,12,-1,-1,15,-1,17,4]
    assert np.all(mask[origin==2]==0)


def test_zero_call_mask_and_complete_copy():
    tokens=np.array([0,99,3,7,8,9,4],np.int64)
    _,mask,y=D.targets(tokens,3,[],[],(3,7))
    assert mask.tolist()==[0,0,0,1,1,1,1] and y[-1]==4
    row=dict(values=[8,2,8,3,1],factor=9,answer=27,call_count=0)
    assert D.answer(row)=='8,2,8,3,1' and D.expected(row)==[]
    row['call_count']=1
    assert D.answer(row)=='1,2,3,8,8' and D.expected(row)[0]['arguments']==dict(a=8,b=2,c=8,d=3,e=1)
    assert S.valid_schema({k:D.expected(row)[0][k] for k in ('tool','arguments')})


@pytest.mark.skipif(not (D.DIAGNOSTIC/'plan.json').exists(), reason='local sealed Stage 1 artifacts required')
def test_actual_exclusions_and_repeated_values():
    excluded,lists=D.Q.exclusions(lambda p:None)
    for row in D.D.read(D.DIAGNOSTIC/'plan.json')['cases']:
        excluded|=D.D.pairs(row);lists.add(tuple(sorted(row['values'])))
    rows=D.fresh_cases(excluded,lists)
    assert len(rows)==24
    seen_pairs=set();seen_lists=set()
    for row in rows:
        p=D.D.pairs(row);key=tuple(sorted(row['values']))
        assert not p & (excluded|seen_pairs) and key not in lists|seen_lists
        seen_pairs|=p;seen_lists.add(key)
        if row['length']>3:assert sum(sorted(row['values'][:3])[:2])*row['factor']!=row['answer']
        for count in (1,3):
            for call in D.expected(dict(row,call_count=count)):
                assert S.valid_schema({k:call[k] for k in ('tool','arguments')})
    assert len(seen_pairs)==48 and len(seen_lists)==24
    assert any(len(set(r['values']))<r['length'] for r in rows)
    for n in range(2,6):
        assert sum(r['split']=='train' and r['length']==n for r in rows)==4
        assert sum(r['split']=='heldout' and r['length']==n for r in rows)==2
