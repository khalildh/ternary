"""Local native starts/scopes in serialized weights, independent of tool math."""
import numpy as np
import pytest

from tfs.actor_artifact import WireGraph
from tfs import tools as TL
from tfs.skill_control import CAPABILITY,local_config,compile_local
from tfs.skill_manifest import DECLARATIONS
from tfs.skill_abi import validate_event


@pytest.fixture(scope='module')
def frontends(tmp_path_factory):
    ts = TL.Toolset.plan(70,['fs','calc','json','spell','big','sort','vm','sha','dictionary','echo'],configs={'dictionary':{'entries':[([1],[2,3])]}})
    result = {}
    for capid,kind in enumerate(CAPABILITY):
        tool = ts.get(kind)
        if tool is None:  # find requires a separately prepared compact-page layout
            continue
        cfg = local_config(tool,capid,DECLARATIONS[CAPABILITY[kind]]['operations'])
        path = tmp_path_factory.mktemp('control-'+kind)
        compile_local(cfg,path)
        result[kind] = (tool,cfg,WireGraph(path/'wire'))
    return result


def run(graph,cfg,state,token,*,role=0,grant=1,ticket=41,force=0,copied=0,abort=0):
    row = graph.step([*state,token,role,grant,ticket,force,0,copied,abort])
    grants,tickets = [0]*16,[-1]*16
    grants[cfg['capability_id']],tickets[cfg['capability_id']] = grant,ticket
    validate_event(row[8:20],16,23,role=role,grant=grants,tickets=tickets)
    return row


def test_every_declared_op_starts_once_before_result(frontends):
    for kind,(tool,cfg,net) in frontends.items():
        for token,op in cfg['opens']:
            row = run(net,cfg,[-1,0,-1],token,force=int(cfg['mode']==3))
            assert row[0:2].tolist() == [1,op],kind
            assert row[8:11].tolist() == [cfg['capability_id'],op,41]
            assert row[20] == cfg['capability_id']
            state = row[5:8]
            for _,operator in cfg['operators']:
                assert operator in range(len(cfg['operations']))
            for optoken,operator in cfg['operators']:
                changed = run(net,cfg,state,optoken)
                assert changed[5] == operator
                assert changed[8] == -1  # resolving an operation does not charge again
            if cfg['mode']==3:
                final=run(net,cfg,state,cfg['close'],role=1)
                assert final[11:14].tolist()==[cfg['capability_id'],1,0]
                continue
            final = run(net,cfg,state,cfg['close'],force=int(cfg['mode'] != 4))
            if cfg['mode'] == 4:
                assert final[11:14].tolist() == [cfg['capability_id'],1,0]
                assert final[5:8].tolist() == [-1,0,-1]
            else:
                assert final[5:8].tolist() == [op,3,41]
                # Trace/round/digit tokens never create another accepted start.
                middle = run(net,cfg,final[5:8],token,role=1,force=1)
                assert middle[0] == 0 and middle[8] == -1
                assert middle[20] == cfg['capability_id']
                terminal = run(net,cfg,middle[5:8],tool.lo+tool.S-1,role=1)
                assert terminal[11] == cfg['capability_id']
                assert terminal[5:8].tolist() == [-1,0,-1]


def test_denied_openers_opaque_replay_and_nested_calls(frontends):
    for kind,(tool,cfg,net) in frontends.items():
        token = cfg['opens'][0][0]
        for role in range(8):
            row = run(net,cfg,[-1,0,-1],token,role=role,grant=0)
            assert row[2] == 0 and row[8] == -1,kind
        state = [0,cfg['mode'],41]
        row = run(net,cfg,state,token)
        assert row[0] == 0 and row[8] == -1
        assert row[4] == 0  # no actor/THINK interception inside native fields
        for role in (2,3,4,6,7):
            opaque = run(net,cfg,state,tool.lo+2,role=role)
            assert opaque[2:5].tolist() == [0,0,0]
            np.testing.assert_array_equal(opaque[5:8],state)


def test_missing_result_and_actual_error_are_explicit(frontends):
    for kind,(tool,cfg,net) in frontends.items():
        if cfg['mode'] == 4:
            continue
        missing = run(net,cfg,[0,1,41],cfg['close'])
        assert missing[11:14].tolist() == [cfg['capability_id'],2,2]
        for error in cfg['errors']:
            row = run(net,cfg,[0,3,41],error,role=1)
            assert row[11:14].tolist() == [cfg['capability_id'],2,1]
            copied = run(net,cfg,[0,3,41],error,role=1,copied=1)
            assert copied[12] == 1  # literal payload marker is not an error


def test_registry_operation_order_and_provider_boundary_guard(frontends):
    tool,cfg,_ = frontends['calc']
    with pytest.raises(ValueError,match='operation order'):
        local_config(tool,1,['div','mul','sub','add'])
    from types import SimpleNamespace
    with pytest.raises(ValueError,match='no verified local'):
        local_config(SimpleNamespace(kind='fetch3',lay=None),7,['fetch','follow'])


def test_common_adapter_reuses_and_revalidates_existing_ticket(frontends):
    for kind,(tool,cfg,net) in frontends.items():
        opener=cfg['opens'][0][0]
        row=run(net,cfg,[-1,0,-1],opener,role=5,ticket=52,force=int(cfg['mode']==3))
        assert row[0:2].tolist()==[0,-1]
        assert row[8:11].tolist()==[-1,-1,-1]
        assert row[7]==52
        state=row[5:8]
        if cfg['mode']!=3:
            valid=run(net,cfg,state,1,role=5,ticket=52)
            assert valid[2]==1
        for grant,ticket in ((0,52),(1,53),(1,-1)):
            stale=run(net,cfg,state,1,role=5,grant=grant,ticket=ticket)
            assert stale[2]==0
            np.testing.assert_array_equal(stale[5:8],state)


def test_nested_own_opener_cannot_restart_a_second_call_and_budget_aborts(frontends):
    for kind,(tool,cfg,net) in frontends.items():
        opener=cfg['opens'][0][0]
        if cfg['mode']!=3:
            row=run(net,cfg,[0,cfg['mode'],41],opener)
            assert row[0]==0 and row[8]==-1 and row[2:4].tolist()==[1,0]
        row=run(net,cfg,[0,cfg['mode'],41],1,abort=106)
        assert row[2:4].tolist()==[0,0]
        assert row[5:8].tolist()==[-1,0,-1]
        assert row[11:14].tolist()==[cfg['capability_id'],2,106]
