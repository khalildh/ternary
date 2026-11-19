"""Compiled binding admission/ownership; no fixture claims real FS/model accuracy."""
import numpy as np
from tfs.skill_bind_adapter import compile_control
from tfs.native_verify import Circuit
from tfs.artifact_control import guard_artifact
from tfs.native import export_net
from test_skill_feature_control import fixture


def controller(tmp_path):
    # token0=BOS,1=BIND,2=calc opener,3=reference,4=GO,5=ERR,6=opaque/invalid
    features=np.zeros((8,8),np.int64);features[:,0]=-1;features[0,5]=1
    features[1,1:3]=1;features[2,0]=1;features[2:6,1]=1;features[4,3]=1;features[5,4]=1;features[3,6]=1;features[7,1]=1;features[7,7]=1
    meta=compile_control(tmp_path,features)
    return Circuit(tmp_path/'adapter.npy',expected_sha256=meta['sha256'])


def inputs(token=1,phase=0,cap=-1,ticket=-1,role=0,outer=1,native_owner=-1,native_force=0,
           forced=0,forced_token=4,admitted=0,admitted_ticket=-1,after=0,actor=0,epoch=1,state_actor=0,state_epoch=1,latest_valid=1,calls_valid=1):
    return [phase,cap,ticket,token,role,outer,native_owner,native_force,forced,forced_token,
            admitted,admitted_ticket,after,actor,epoch,state_actor,state_epoch,latest_valid,calls_valid]


def test_only_model_intent_gets_destination_admission_and_exact_same_owner_replays(tmp_path):
    graph=controller(tmp_path)
    run=lambda **kw:graph.evaluate([inputs(**kw)])[0]
    start=run()
    assert start[:3].tolist()==[1,-1,-1] and start[6]==start[8]==0 and start[9]==1
    admitted=run(token=2,phase=1,admitted=1,admitted_ticket=41)
    assert admitted[:3].tolist()==[1,1,41] and admitted[6]==1 and admitted[8]==0
    denied=run(token=2,phase=1)
    assert denied[:3].tolist()==[0,-1,-1] and denied[9]==0
    replay=run(token=2,phase=2,cap=1,ticket=41,role=1,forced=1,forced_token=2,after=1)
    assert replay[7:12].tolist()==[5,1,1,1,41]
    for changes in [dict(token=3),dict(role=0),dict(role=3),dict(outer=0),dict(actor=1),dict(epoch=2)]:
        kwargs=dict(token=2,phase=2,cap=1,ticket=41,role=1,forced=1,forced_token=2,after=1)
        kwargs.update(changes)
        out=run(**kwargs)
        assert out[8]==out[9]==0 and out[:3].tolist()==[2,1,41]
    done=run(token=2,phase=2,cap=1,ticket=41,role=1,forced=1,forced_token=2,after=0)
    assert done[:3].tolist()==[0,-1,-1]


def test_opaque_starts_and_failed_skeletons_do_not_reach_destination(tmp_path):
    graph=controller(tmp_path)
    run=lambda **kw:graph.evaluate([inputs(**kw)])[0]
    for changes in [dict(role=3),dict(role=1),dict(outer=0),dict(native_owner=0),dict(native_force=1)]:
        out=run(**changes)
        assert out[0]==0 and out[9]==0
    invalid=run(token=6,phase=1,cap=1,ticket=41)
    assert invalid[:3].tolist()==[0,-1,-1] and invalid[12:15].tolist()==[1,41,107]
    opaque=run(token=1,phase=1,cap=1,ticket=41,role=3,outer=0)
    assert opaque[:3].tolist()==[1,1,41] and opaque[9]==0 and opaque[12]==-1
    error=run(token=5,phase=2,cap=1,ticket=41,role=1,forced=1,forced_token=5)
    assert error[8]==0 and error[12:15].tolist()==[1,41,107]


def test_independent_observation_permission_cannot_enable_other_features(tmp_path):
    net=fixture();old=tmp_path/'old.npy';new=tmp_path/'new.npy'
    meta=export_net(net,old,device_token=True)
    controlled=guard_artifact(old,new,net.fnames,expected_sha256=meta['sha256'],code_bits=2,
        observation_features=['MARK'],feature_permissions={'END':2},extra_outputs={'mark':2,'end':3})
    graph=Circuit(new,expected_sha256=controlled['sha256'])
    for full in (0,1):
        out=graph.evaluate([[2,full,0],[2,full,1]])
        np.testing.assert_array_equal(out[:,-2:],[[1,0],[1,1]])


def test_feature_permission_map_rejects_raw_codes_and_ignored_overlaps(tmp_path):
    import pytest
    net=fixture();old=tmp_path/'old.npy'
    meta=export_net(net,old,device_token=True)
    for options in [dict(feature_permissions={'code0':2}),dict(observation_features=['code0']),
                    dict(observation_features=['MARK'],feature_permissions={'MARK':2}),
                    dict(feature_permissions={'END':65})]:
        with pytest.raises(ValueError):
            guard_artifact(old,tmp_path/'bad.npy',net.fnames,expected_sha256=meta['sha256'],code_bits=2,**options)


def test_unsupported_result_invalidates_latest_and_call_indexes_without_stale_success(tmp_path):
    graph=controller(tmp_path)
    run=lambda **kw:graph.evaluate([inputs(**kw)])[0]
    unsupported=run(token=6,role=1,native_owner=0,native_force=1)
    assert unsupported[19:21].tolist()==[0,0]
    for token in (3,7):
        rejected=run(token=token,phase=1,cap=1,ticket=41,latest_valid=0,calls_valid=0)
        assert rejected[:3].tolist()==[0,-1,-1]
        assert rejected[9]==0 and rejected[12:15].tolist()==[1,41,107]
    supported=run(token=6,role=1,native_owner=1,native_force=1,latest_valid=0,calls_valid=0)
    assert supported[19:21].tolist()==[1,0]
    # Later supported results restore latest refs, but cannot reconstruct the
    # ordinal positions of unsupported intervening calls. Never alias ARG_C.
    valid=run(token=3,phase=1,cap=1,ticket=41,latest_valid=1,calls_valid=0)
    assert valid[9]==1 and valid[12]==-1
    rejected=run(token=7,phase=1,cap=1,ticket=41,latest_valid=1,calls_valid=0)
    assert rejected[9]==0 and rejected[12]==1
