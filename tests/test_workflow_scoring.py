import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ternary.paths import ROOT
from tfs.calc import Layout

spec=importlib.util.spec_from_file_location('workflow_score',ROOT/'scripts/stage1_score_workflows.py')
score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)


def test_structured_comparison_does_not_accept_right_result_with_wrong_arguments_or_order():
    expected=[dict(capability='calc',operation='add',arguments={'a':28,'b':17},results=[45],binding=['U0','U1']),
              dict(capability='calc',operation='mul',arguments={'a':45,'b':6},results=[270],binding=['R0','U2'])]
    actual=[dict(x,status=2,terminal_observed=True,binding=True) for x in expected]
    assert score.compare(expected,actual)['workflow']
    actual[0]={**actual[0],'arguments':{'a':27,'b':18}}
    result=score.compare(expected,actual)
    assert result['results'] and not result['arguments'] and not result['workflow']
    actual=[dict(x,status=2,terminal_observed=True,binding=True) for x in reversed(expected)]
    result=score.compare(expected,actual)
    assert result['operation_multiset'] and not result['operation_order']


def test_bound_expansion_scored_instead_of_skeleton_reference_ids():
    c=Layout(100);b=SimpleNamespace(GO=200)
    lite=SimpleNamespace(get=lambda kind:SimpleNamespace(lay=c if kind=='calc' else b))
    seq=[(c.CALC,0),(201,0),(c.ADD,0),(202,0),(c.EQ,0),(b.GO,1),
         (c.CALC,1),(c.own[2],1),(c.own[8],1),(c.ADD,1),(c.own[1],1),(c.own[7],1),(c.EQ,1),
         (c.own[4],1),(c.own[5],1),(c.DONE,1)]
    trace=np.full((len(seq),24),-1,np.int64)
    for i,(token,role) in enumerate(seq):trace[i,0:2]=token,role;trace[i,16]=1;trace[i,18]=1 if i<13 else 0
    trace[-1,7:9]=1,1
    ledger=np.array([1,1,2,1,0,1,1,0,2])
    actual=score.extract_actions(trace,ledger,lite,lambda _:b'')
    assert actual[0]['arguments']=={'a':28,'b':17}
    assert actual[0]['results']==[c.own[4],c.own[5],c.DONE] and actual[0]['binding']


def test_filesystem_argument_equivalence_compares_utf8_bytes_not_token_segmentation():
    f=SimpleNamespace(WRITE=50,READ=51,LIST=52,DELETE=53,TEXT=54,END=55)
    lite=SimpleNamespace(get=lambda _:SimpleNamespace(lay=f))
    pieces={1:b'key',2:b'k',3:b'ey',4:'é'.encode(),5:b'\xc3',6:b'\xa9'}
    first=score.arguments('fs',[50,1,54,4,55],lite,pieces.__getitem__)
    second=score.arguments('fs',[50,2,3,54,5,6,55],lite,pieces.__getitem__)
    assert first==second=={'path':'key','text':'é'}


def copy_companion(**changes):
    return dict(dict(capability='echo',operation='copy_latest',status=2,arguments={},
                     results=[55,900],binding=False,terminal_observed=True),**changes)


def requested_bound_chain():
    return [dict(capability='calc',operation='add',arguments={'a':36,'b':19},results=[55],binding=['U0','U1']),
            dict(capability='calc',operation='mul',arguments={'a':55,'b':4},results=[220],binding=['R0','U2'])]


def test_optional_successful_copy_preserves_raw_actions_and_bound_semantics():
    expected=requested_bound_chain()
    actual=[dict(x,status=2,terminal_observed=True,binding=True) for x in expected]+[copy_companion()]
    assert score.compare(expected,actual)['workflow']
    assert len(actual)==3 and actual[-1]['operation']=='copy_latest'
    actual[1]={**actual[1],'arguments':{'a':54,'b':4}}
    comparison=score.compare(expected,actual)
    assert comparison['results'] and not comparison['arguments'] and not comparison['workflow']
    actual[1]={**actual[1],'arguments':{'a':55,'b':4},'binding':False}
    assert not score.compare(expected,actual)['binding_requirements']


def test_extra_wrong_failed_or_unobserved_calls_are_not_ignored():
    expected=requested_bound_chain()
    requested=[dict(x,status=2,terminal_observed=True,binding=True) for x in expected]
    for extra in [requested[0],copy_companion(operation='other'),copy_companion(capability='msg'),
                  copy_companion(status=3),copy_companion(status=1),
                  copy_companion(terminal_observed=False),copy_companion(arguments=None)]:
        comparison=score.compare(expected,requested+[extra])
        assert not comparison['call_count'] and not comparison['workflow']
        if extra['status']!=2:assert not comparison['successful_tickets']
    wrong=[{**requested[0],'operation':'sub'},requested[1],copy_companion()]
    assert not score.compare(expected,wrong)['operation_order']
    assert not score.compare(expected,list(reversed(requested))+[copy_companion()])['operation_order']
    assert not score.compare(expected,requested[:1]+[copy_companion()])['workflow']


def test_explicitly_requested_echo_is_not_removed():
    expected=[copy_companion()]
    assert score.compare(expected,[copy_companion()])['workflow']
    assert not score.compare(expected,[])['workflow']


def test_copy_extraction_requires_forced_consumed_success_terminal():
    e=SimpleNamespace(RES=800,END=900,NONE=901)
    lite=SimpleNamespace(get=lambda _:SimpleNamespace(lay=e))
    trace=np.full((5,24),-1,np.int64)
    trace[:,0]=[800,55,900,7,4];trace[:,1]=[0,1,1,0,0];trace[:,16]=1;trace[:,18]=0
    trace[2,7:9]=11,1
    ledger=np.array([1,1,2,1,0,1,11,0,2])
    actual=score.extract_actions(trace,ledger,lite,lambda _:b'')
    assert score.successful_copy_companion(actual[0])
    assert actual[0]['results']==[55,900]
    for column,value in [(0,901),(1,0),(8,2)]:
        bad=trace.copy();bad[2,column]=value
        actual=score.extract_actions(bad,ledger,lite,lambda _:b'')
        assert not score.successful_copy_companion(actual[0])


def test_score_writer_preserves_v1_once_and_refuses_conflicting_backup(tmp_path):
    import json
    import pytest
    old=b'{"version": 1, "cases": 4}\n'
    target=tmp_path/'structured_scores.json';backup=tmp_path/'structured_scores.v1.json'
    target.write_bytes(old)
    score.write_scores(tmp_path,dict(version=2,cases=4))
    assert backup.read_bytes()==old and json.loads(target.read_text())['version']==2
    score.write_scores(tmp_path,dict(version=2,cases=3))
    assert backup.read_bytes()==old
    target.write_text('{"version": 1, "cases": 2}')
    with pytest.raises(ValueError,match='backup differs'):score.write_scores(tmp_path,dict(version=2))
    assert backup.read_bytes()==old and json.loads(target.read_text())['version']==1
