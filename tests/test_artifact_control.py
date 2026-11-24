import hashlib

import numpy as np
import pytest

from tfs.artifact_control import guard_artifact
from tfs.native import export_net
from test_skill_feature_control import fixture,values


def test_bounded_rewrite_matches_direct_feature_control_export(tmp_path):
    net=fixture()
    old=tmp_path/'old.npy';direct=tmp_path/'direct.npy';rewritten=tmp_path/'new.npy'
    source=export_net(net,old,device_token=True)
    export_net(net,direct,device_token=True,control_features=['MARK','END'],extra_outputs=['payload'])
    meta=guard_artifact(old,rewritten,net.fnames,expected_sha256=source['sha256'],code_bits=2,extra_outputs={'payload':0})
    assert meta['interface']['core_outputs']==3 and meta['interface']['extra_outputs']=={'payload':3}
    assert hashlib.sha256(old.read_bytes()).hexdigest()==source['sha256']
    for token in range(4):
        for permission in (0,1):
            np.testing.assert_array_equal(values(rewritten,token,permission),values(direct,token,permission))
    source_array=np.load(old);new_array=np.load(rewritten)
    assert new_array[20]==source_array[20]
    assert new_array[24]==1 and new_array[17]==2


def test_source_hash_and_existing_control_layout_are_not_silently_overridden(tmp_path):
    net=fixture();old=tmp_path/'old.npy';new=tmp_path/'new.npy'
    export_net(net,old,device_token=True)
    with pytest.raises(ValueError,match='hash differs'):
        guard_artifact(old,new,net.fnames,expected_sha256='f'*64,code_bits=2)
    controlled=export_net(net,old,device_token=True,control_features=['MARK'])
    with pytest.raises(ValueError,match='single device-token input'):
        guard_artifact(old,new,net.fnames,expected_sha256=controlled['sha256'],code_bits=2)


def graph_outputs(path,inputs):
    a=np.load(path);x=np.zeros(a[1],np.int64)
    for wire,value in a[a[12]:a[12]+2*a[13]].reshape(-1,2):x[wire]=value
    x[a[a[16]:a[16]+a[17]]]=inputs
    for depth in range(1,a[2]+1):
        for d,wire,lp,nl,gp,ng in a[a[10]:a[10]+6*a[4]].reshape(-1,6):
            if d!=depth:continue
            left=sum(int(x[w])*int(c) for w,c in a[lp:lp+2*nl].reshape(-1,2))
            gate=sum(int(x[w])*int(c) for w,c in a[gp:gp+2*ng].reshape(-1,2))
            x[wire]=left*max(gate,0)
    return x[a[a[18]:a[18]+a[19]]]


def test_composition_keeps_prefix_and_selects_exact_priority_owner(tmp_path):
    from types import SimpleNamespace
    from tfs import tools as T
    from tfs.native import export_composition
    from tfs.artifact_control import composition_owner
    ts=T.Toolset.plan(70,['fs','calc'])
    for tool in ts.tools:tool.net=SimpleNamespace()
    old=tmp_path/'old.npy';new=tmp_path/'new.npy'
    original=export_composition(ts,old,4)
    widths=[ts.nb+2]*2
    meta=composition_owner(old,new,widths,vocabulary=ts.V,code_bits=ts.nb,expected_sha256=original['sha256'],
                           unavailable_ranges=[(70,72)])
    assert meta['winner_component_output']==ts.V+2+len(widths)
    for fires in ((0,0),(0,1),(1,0),(1,1)):
        fields=[]
        for index,fire in enumerate(fires):
            fields.extend([*[(2*((index+3)>>bit&1)-1)*fire for bit in range(ts.nb)],fire,ts.nb*(1-fire)])
        before=graph_outputs(old,fields);after=graph_outputs(new,fields)
        expected=before.copy();expected[72:74]=1
        np.testing.assert_array_equal(after[:-1],expected)
        assert after[-1]==next((i for i,fire in enumerate(fires) if fire),-1)
    from tfs.artifact_control import deny_namespaces
    restricted=tmp_path/'restricted.npy'
    deny_namespaces(new,restricted,vocabulary=ts.V,expected_sha256=meta['sha256'],ranges=[(80,90)])
    previous=graph_outputs(new,fields);after=graph_outputs(restricted,fields)
    previous[82:92]=1
    np.testing.assert_array_equal(previous,after)
