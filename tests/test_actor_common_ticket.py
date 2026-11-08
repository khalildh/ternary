"""Admission and one-shot publication replay the real compiled global ledger."""
import os
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    p=tmp_path_factory.mktemp('common_ticket')
    names=('attempt','attempt_checked','scope','plan','ticket','calls')
    for name in names:(p/name).mkdir()
    source=p/'export.tern'
    source.write_text('import actor_common_admit as A\nimport actor_common_ticket as T\nimport actor_calls as C\nlet a=args()\n'+
        'A.export(A.attempt(),a[0]+"/attempt")\nA.export(A.scope(),a[0]+"/scope")\nA.export(A.plan(),a[0]+"/plan")\n'+
        'A.export(A.attempt_checked(18),a[0]+"/attempt_checked")\n'+
        'T.export(T.build(8,18,4,2,128,256),a[0]+"/ticket")\n'+
        'C.export(C.build(8,18,4,[1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]),a[0]+"/calls")\n')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(p)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_NO_GPU':'1'},
        capture_output=True,text=True,timeout=30)
    assert proc.returncode==0,proc.stdout+proc.stderr
    return {name:WireGraph(p/name) for name in names}

class Calls:
    def __init__(self,graph):
        self.graph,self.state=graph,np.zeros(27,np.int64)
        self.apply([0,3,2,0,0,4,1,1,-1,0])
    def apply(self,command):
        out=self.graph.step(np.r_[self.state,command]);self.state=out[:27]
        return out[27:]
    def attempt(self,cap=1,op=0,schema=1,actor=3):
        return self.apply([2,actor,2,cap,op,0,1,schema,-1,0])

class Ticket:
    def __init__(self,graphs,calls,scope=None):
        self.graph,self.calls=graphs['ticket'],calls
        self.state=np.zeros(9,np.int64)
        self.scope=np.array([3,2,1,0,1] if scope is None else scope,np.int64)
    def step(self,mode,error=0,ready=0,length=0,witness=None,applied=0):
        actor,epoch,cap,op,ticket=self.scope
        witness=[actor,epoch,ticket,cap,op] if witness is None else witness
        out=self.graph.step(np.r_[self.state,self.calls.state,self.scope,mode,error,ready,length,witness,applied])
        self.state=out[:9];self.flags=self.calls.apply(out[9:19])
        return out

def test_resolved_attempt_charges_once_and_adapter_binding_never_recharges(graphs):
    calls=Calls(graphs['calls'])
    admission=graphs['attempt'].step([1,1,2,0,0,3,2,0])
    assert admission[:10].tolist()==[2,3,2,1,2,0,1,1,-1,0]
    flags=calls.apply(admission[:10]);scope=graphs['scope'].step(np.r_[admission,flags[:4]])
    assert scope.tolist()==[3,2,1,2,1,1,1,1,2,3,2,0]
    ticket=Ticket(graphs,calls,scope[:5]);ticket.step(0)
    for steps in (1,2):
        out=ticket.step(1)
        assert out[19:25].tolist()==[1,1,1,2,3,2] and ticket.flags[:3].tolist()==[1,1,0]
        assert ticket.state[6]==steps and calls.state[1]==1
    out=ticket.step(2,ready=1,length=2)
    assert out[25]==1 and out[26:31].tolist()==[8,3,1024+3*256,2,0]
    assert calls.state[1]==1 and calls.state[8]==2
    assert ticket.step(2,ready=1,length=2)[25]==0

def test_retired_common_call_is_one_closed_denial_without_backend_permission(graphs):
    calls=Calls(graphs['calls'])
    availability=[0,1]+[0]*16
    admission=graphs['attempt_checked'].step([1,0,1,0,0,3,2,0,*availability])
    flags=calls.apply(admission[:10]);scope=graphs['scope'].step(np.r_[admission,flags[:4]])
    assert calls.state[1]==1 and calls.state[8]==3 and scope[5]==0 and scope[11]==122
    ticket=Ticket(graphs,calls,scope[:5]);ticket.step(0,error=122)
    out=ticket.step(1,error=122)
    assert out[19]==0 and out[25]==1 and out[30]==122 and calls.state[1]==1
    assert ticket.step(1,error=122)[25]==0
    # Different cap and another private actor still admit through the same ledger.
    calc=graphs['attempt_checked'].step([1,1,0,0,0,3,2,0,*availability])
    assert calls.apply(calc[:10])[:3].tolist()==[1,2,1]
    other=graphs['attempt_checked'].step([1,0,1,0,0,4,2,0,*([1,1]+[0]*16)])
    assert calls.apply(other[:10])[:3].tolist()==[1,3,1]
    assert calls.state[14]==calls.state[20]==1 and calls.state[8]==3

def test_checked_admission_with_all_eligible_preserves_legacy_outputs(graphs):
    for row in ([1,0,1,0,0,3,2,0],[1,1,2,0,0,3,2,0],[0,0,0,5,121,3,2,7],
                [0,-1,-1,5,120,3,2,6],[1,1,0,5,124,3,2,0]):
        np.testing.assert_array_equal(graphs['attempt_checked'].step([*row,*([1]*18)]),graphs['attempt'].step(row))

@pytest.mark.parametrize('proposal,error',[
    ([0,-1,-1,5,120,3,2,6],120),([1,1,0,5,124,3,2,0],124),([0,0,1,5,121,3,2,7],121)])
def test_rejected_attempt_closes_at_birth_and_publishes_once(graphs,proposal,error):
    calls=Calls(graphs['calls']);admission=graphs['attempt'].step(proposal)
    flags=calls.apply(admission[:10]);scope=graphs['scope'].step(np.r_[admission,flags[:4]])
    assert scope[5]==0 and scope[11]==error and calls.state[1]==1
    ticket=Ticket(graphs,calls,scope[:5]);ticket.step(0,error=error);out=ticket.step(1,error=error)
    assert out[25]==1 and out[9]==7 and out[30]==error and out[19]==0
    assert calls.state[8]==3 and calls.state[1]==1 and ticket.step(1,error=error)[25]==0

def test_budget_denial_allocates_no_ticket_or_backend_permission(graphs):
    calls=Calls(graphs['calls'])
    for _ in range(4):calls.attempt(schema=0)
    admission=graphs['attempt'].step([1,1,0,0,0,3,2,0]);flags=calls.apply(admission[:10])
    scope=graphs['scope'].step(np.r_[admission,flags[:4]])
    assert scope[4]==-1 and scope[5]==0 and scope[11]==3 and calls.state[1]==4

def test_microstep_deadline_closes_once_without_native_success(graphs):
    calls=Calls(graphs['calls']);calls.attempt();ticket=Ticket(graphs,calls)
    ticket.step(0);ticket.step(1);ticket.step(1);out=ticket.step(1)
    assert out[25]==1 and out[19]==0 and out[26:31].tolist()==[8,3,1024+3*256,0,131]
    assert calls.state[8]==3 and calls.state[1]==1 and out[32]==1
    assert ticket.step(2,ready=1,length=1)[25]==0

@pytest.mark.parametrize('witness',[[4,2,1,1,0],[3,3,1,1,0],[3,2,2,1,0],[3,2,1,0,0]])
def test_foreign_producer_cannot_publish_into_original_actor(graphs,witness):
    calls=Calls(graphs['calls']);calls.attempt();ticket=Ticket(graphs,calls);ticket.step(0)
    out=ticket.step(2,ready=1,length=2,witness=witness)
    assert out[25]==0 and out[32]==1 and out[9]==4 and calls.state[8]==4

@pytest.mark.parametrize('status',[2,3,4])
def test_completed_or_cancelled_record_cannot_be_republished(graphs,status):
    calls=Calls(graphs['calls']);calls.attempt();ticket=Ticket(graphs,calls);ticket.step(0)
    calls.state[8]=status
    out=ticket.step(2,ready=1,error=123 if status==3 else 0,length=2)
    assert out[25]==0 and out[32]==1 and calls.state[8]==status

def test_cancellation_preserves_another_actors_live_ticket(graphs):
    calls=Calls(graphs['calls']);calls.attempt();calls.attempt(cap=0,actor=4)
    ticket=Ticket(graphs,calls);ticket.step(0);out=ticket.step(3)
    assert out[25]==0 and out[9]==4 and out[32]==1
    assert calls.state[8]==4 and calls.state[14]==1

def test_private_context_cannot_be_rebound_to_another_actor(graphs):
    calls=Calls(graphs['calls']);calls.attempt();ticket=Ticket(graphs,calls)
    ticket.step(0);ticket.step(2,ready=1,length=0);calls.attempt(actor=4)
    ticket.scope=np.array([4,2,1,0,2],np.int64);before=ticket.state.copy();ticket.step(0)
    np.testing.assert_array_equal(ticket.state,before)
    assert ticket.step(2,ready=1,length=1)[25]==0

def test_history_exhaustion_reports_error_then_retires_context(graphs):
    calls=Calls(graphs['calls']);calls.attempt(cap=0);ticket=Ticket(graphs,calls,[3,2,0,0,1]);ticket.step(0)
    out=ticket.step(2,error=130,ready=1,length=19)
    assert out[25]==1 and out[30]==130 and out[32]==1 and calls.state[8]==3
    assert ticket.step(5,applied=0)[32]==1
    assert ticket.step(5,applied=1)[32]==0
    assert ticket.state[1]==1 and ticket.state[2]==0

@pytest.mark.parametrize('scope',[[3,2,1,0,1],[3,2,0,1,1]])
def test_ack_cannot_substitute_another_retired_capability_or_operation(graphs,scope):
    calls=Calls(graphs['calls']);calls.attempt(cap=0)
    ticket=Ticket(graphs,calls,[3,2,0,0,1]);ticket.step(0)
    ticket.step(2,error=130,ready=1,length=19)
    original=ticket.scope.copy();ticket.scope=np.array(scope,np.int64)
    before=ticket.state.copy()
    assert ticket.step(5,applied=1)[32]==1
    np.testing.assert_array_equal(ticket.state,before)
    ticket.scope=original
    assert ticket.step(5,applied=1)[32]==0
