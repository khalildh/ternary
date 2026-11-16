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
