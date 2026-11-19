from types import SimpleNamespace
import numpy as np
import pytest
from tfs.native_agent_confirmation import header_query,D


def test_header_query_excludes_prompt_raw_and_forced_copies():
    def row(at,token,request=0,owner=0,forced=False):
        return dict(at=at,token=token,state={'request':request},owner=owner,forced=forced)
    rows=[row(2,D.BOOK_A),row(11,D.BOOK_RAW,1),row(18,D.BOOK_A,1,1,True),
          row(24,D.BOS,1),row(25,D.BOOK_A,1),row(44,D.BOS,1),row(45,D.BOOK_A,1)]
    trace=SimpleNamespace(result={'records':rows},contexts=np.array([[0,24,0,24],[1,24,0,24]]))
    assert header_query(trace)==dict(at=25,tick=2,book=D.BOOK_A,book_slot=2,query_slot=24,query_token=D.BOS)
    trace.contexts=np.array([[1,24,1,24]])
    with pytest.raises(ValueError,match='context'):header_query(trace)
    assert header_query(SimpleNamespace(result={'records':rows[:3]})) is None


def test_margin_comparison_rejects_forced_decisions_and_tracks_question_arguments():
    from tfs.native_agent_discovery_report import book_margin,question_numbers,prefix
    logits=[0]*85;logits[D.BOOK_A]=10;logits[D.BOOK_B]=25
    result=dict(decision_logits=[dict(at=3,forced=False,logits=logits)],records=[
        dict(at=0,owner=0,token=D.NUM+2,state={'request':0}),
        dict(at=1,owner=0,token=D.NUM+3,state={'request':1}),
        dict(at=2,owner=1,token=D.NUM+3,state={'request':1}),
        dict(at=3,owner=0,token=D.LABEL+3,state={'request':1})])
    assert book_margin(result,3)==15
    result['decision_logits'][0]['forced']=True
    assert book_margin(result,3) is None
    assert book_margin(result,4) is None
    assert question_numbers(result)==[(1,0,D.NUM+3)]
    assert len(prefix(result,2))==2
