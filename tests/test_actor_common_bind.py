"""Command wiring is compiled; these are CPU boundary checks, not a GPU claim."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph


@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    p=tmp_path_factory.mktemp('common_bind')
    names=['ingress','preview','admission','scope','adapter','accepted','result_open','after_dispatch','finish_ticket','retirement','acknowledgement','publication']
    source=p/'export.tern';lines=['import actor_common_bind as B','let a=args()']
    for name in names:
        (p/name).mkdir()
        param='2' if name=='ingress' else '2,2,4,128,256' if name=='publication' else '18' if name in ('admission','retirement','acknowledgement') else ''
        lines.append(f'B.export(B.{name}({param}),a[0]+"/{name}")')
    source.write_text('\n'.join(lines)+'\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(p)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_NO_GPU':'1'},
                        capture_output=True,text=True,timeout=20)
    assert proc.returncode==0,proc.stdout+proc.stderr
    return {name:WireGraph(p/name) for name in names}


def metadata():
    out=np.zeros(56,np.int64);out[:5]=[1,1,0,0,3]
    out[53:]=[3,2,1]
    return out


def test_ingress_uses_captured_original_subject_and_never_reinterprets_body_markers(graphs):
    x=np.zeros(23,np.int64);x[[0,9,20]]=1;x[1]=x[4]=x[8]=x[18]=x[21]=1;x[19]=178357;x[22]=-1
    for flag,kind in [(11,1),(12,2),(13,3)]:
        x[11:14]=0;x[flag]=1
        assert graphs['ingress'].step(x).tolist()==[kind,1,1,178357,1,0]
    x[22]=0
    assert graphs['ingress'].step(x)[0]==0
    x[7]=1
    assert graphs['ingress'].step(x)[0]==3
    x[11]=1
    assert graphs['ingress'].step(x)[0]==0
    x[11]=0;x[9]=0
    assert graphs['ingress'].step(x)[0]==0
    x[9]=1;x[20]=0
    assert graphs['ingress'].step(x)[0]==0


def test_typed_operation_precedes_one_admission_and_private_retirement_gate(graphs):
    meta=metadata();plan=np.array([0,0,0,0,0,1,3,0,3,2,0,0],np.int64)
    preview=graphs['preview'].step(meta)
    assert preview[:9].tolist()==[4,1,1,0,3,2,0,-1,3]
    normal=graphs['admission'].step(np.r_[meta,plan,np.zeros(18,np.int64)])
    assert normal.tolist()==[2,3,2,1,3,0,1,1,-1,0,0,1]
    retired=np.zeros(18,np.int64);retired[1]=1
    denied=graphs['admission'].step(np.r_[meta,plan,retired])
    assert denied[7]==0 and denied[10:12].tolist()==[122,0]
    other=np.zeros(18,np.int64);other[0]=1
    np.testing.assert_array_equal(graphs['admission'].step(np.r_[meta,plan,other]),normal)


def test_full_object_framing_error_survives_unknown_tool_denial_but_not_budget(graphs):
    meta=metadata();meta[1]=-1;meta[55]=2
    plan=np.array([5,0,0,0,0,-1,-1,0,3,2,120,0],np.int64)
    admission=graphs['admission'].step(np.r_[meta,plan,np.zeros(18,np.int64)])
    assert admission[7]==0 and admission[10:12].tolist()==[132,0]
    denied=graphs['scope'].step(np.r_[admission,[0,1,1,3],2])
    assert denied[:6].tolist()==[3,2,-1,-1,1,0] and denied[11]==132
    assert graphs['scope'].step(np.r_[admission,[0,-1,0,2],2])[11]==3


@pytest.mark.parametrize('parser_error,error',[(1,121),(5,121),(6,120),(7,121)])
def test_invalid_parser_capability_sentinel_does_not_erase_error_class(graphs,parser_error,error):
    meta=metadata();meta[0]=0;meta[1:4]=[-1,-1,parser_error]
    plan=np.array([5,0,0,0,0,-1,-1,0,3,2,120,0],np.int64)
    admission=graphs['admission'].step(np.r_[meta,plan,np.zeros(18,np.int64)])
    assert admission[7]==0 and admission[10]==error
    scope=graphs['scope'].step(np.r_[admission,[0,1,1,3],1])
    assert scope[5]==0 and scope[11]==error


def test_adapter_replay_uses_original_scope_and_actual_permission(graphs):
    meta=metadata();scope=[3,2,1,3,7];permission=[1,7,1,3,3,2]
    command=graphs['adapter'].step(np.r_[meta,scope,permission,[0,0]])
    assert command[:9].tolist()==[0,1,1,3,3,2,1,7,3]
    np.testing.assert_array_equal(command[9:57],meta[5:53])
    for index in range(1,6):
        wrong=permission.copy();wrong[index]+=1
        assert graphs['adapter'].step(np.r_[meta,scope,wrong,[0,0]])[6:8].tolist()==[0,-1]


def test_opening_requires_the_actual_ticket_begin_and_private_owner(graphs):
    scope=[3,2,1,3,7];permission=[1,7,1,3,3,2];ticket=[7,0,1,3,2,0,0,0,0]
    assert graphs['accepted'].step(np.r_[scope,permission,ticket]).tolist()==permission
    for index in (0,3,4):
        wrong=ticket.copy();wrong[index]+=1
        assert graphs['accepted'].step(np.r_[scope,permission,wrong])[0]==0
    assert graphs['result_open'].step(np.r_[scope,permission]).tolist()==[0,5,3,2,7,0,-1,0,0,1,3,0,1]


@pytest.mark.parametrize('kind,role,adapter_event,collector_event',[(1,5,1,1),(1,1,5,1),(2,5,1,4),(4,5,2,2),(5,5,3,3),(0,5,5,4)])
def test_dispatch_roles_and_consumed_terminal_select_commands_in_weights(graphs,kind,role,adapter_event,collector_event):
    scope=[3,2,0,1,7]
    dispatch=[kind,20007,role,1,4,0,3,adapter_event,2 if kind==4 else 0,0,0,7]
    terminal=[-1,-1,-1,0,2,106,-1,0,-1,-1,-1,1,7]
    current=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
    out=graphs['after_dispatch'].step(np.r_[scope,dispatch,[1,7,0,1,3,2],terminal,current,[0,0]])
    assert out[:2].tolist()==[adapter_event,dispatch[8]]
    assert out[2]==collector_event and out[4:8].tolist()==[3,2,7,20007]
    assert out[11:13].tolist()==[1,1]  # work grant and immutable operation
    if kind==4:assert out[3]==1 and out[8:11].tolist()==[0,2,0] and out[13:15].tolist()==[106,0]
    else:assert out[3]==role


def test_finish_does_not_spend_an_extra_microstep_or_accept_missing_producer(graphs):
    result=np.zeros(70,np.int64);result[54]=1;result[56]=0;result[59]=128;result[65:70]=[3,2,7,0,1]
    quiet=np.zeros(12,np.int64);quiet[0]=1
    assert graphs['finish_ticket'].step(np.r_[quiet,result])[:3].tolist()==[6,0,0]
    quiet[0]=4
    assert graphs['finish_ticket'].step(np.r_[quiet,result]).tolist()==[2,128,1,0,3,2,7,0,1]
    result[54]=0
    assert graphs['finish_ticket'].step(np.r_[quiet,result])[:3].tolist()==[4,129,0]
    quiet[0]=5;quiet[9]=3
    assert graphs['finish_ticket'].step(np.r_[quiet,result])[:3].tolist()==[4,129,0]
    quiet[9]=124
    assert graphs['finish_ticket'].step(np.r_[quiet,result])[:3].tolist()==[4,124,0]


def test_retirement_request_and_acknowledgement_use_same_private_scope(graphs):
    state=[7,1,0,3,2,1,4,0,0];scope=[3,2,0,1,7]
    assert graphs['retirement'].step(np.r_[state,scope]).tolist()==[1]+[0]*17
    safe=np.zeros(18,np.int64);safe[1]=1
    assert graphs['acknowledgement'].step(np.r_[scope,safe])[0]==0
    safe[0]=1
    assert graphs['acknowledgement'].step(np.r_[scope,safe])[0]==1
    scope[1]=3
    assert not np.any(graphs['retirement'].step(np.r_[state,scope]))


def publication_row():
    core=np.zeros(64,np.int64);core[0]=2;core[1]=1;core[8]=6;core[29]=1
    ticket=[2,1,0,0,1,0,4,0,0]
    scope=[0,1,0,1,2]
    pending=[1,8,0,256,0,0,*scope]
    ledger=np.zeros(27,np.int64);ledger[:3]=[1,2,3];ledger[3:9]=[1,0,1,0,0,2];ledger[9:15]=[2,0,1,0,1,2]
    return np.r_[core,ticket,scope,pending,ledger]


def test_publication_uses_original_toolwait_actor_and_allows_empty_result(graphs):
    row=publication_row()
    assert graphs['publication'].step(row).tolist()==[1,8,0,256,0,0]
    row[1]=0
    assert graphs['publication'].step(row)[0]==1
    row[64+5]=1
    assert graphs['publication'].step(row)[0]==0  # wait for actual retirement acknowledgement


@pytest.mark.parametrize('index,value',[(8,5),(5,1),(73+1,2),(78+6+4,1),(78+3,257),(78+4,257),(89+14,4)])
def test_canceled_terminal_foreign_or_unbounded_publication_is_discarded(graphs,index,value):
    row=publication_row();row[index]=value
    assert graphs['publication'].step(row)[0]==2


def test_error_publication_requires_closed_error_record_and_application_code(graphs):
    row=publication_row();row[89+14]=3
    assert graphs['publication'].step(row)[0]==2
    row[78+5]=128
    assert graphs['publication'].step(row).tolist()==[1,8,0,256,0,128]
