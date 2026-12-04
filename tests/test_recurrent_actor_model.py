import numpy as np
import pytest
from triadic.step_loops import integer_matmuls,state_hash
from triadic.sparse_integer import sparse_integer_matmuls
from tfs import joint_actor_block as J,recurrent_actor_model as M,recurrent_actor_data as A


def base():return J.Joint(0,batch=2,normalize=True).params()
def case():return dict(length=2,start=2,book=0,steps=[dict(token=15,right=1,value=3),dict(token=15,right=1,value=4)])
def sample(references=1):return A.batch(np.random.default_rng(19),[case()],2,references)


def test_initial_one_pass_preserves_base_prediction():
    p=base();old=J.Joint(0,batch=2,normalize=True,params=p)
    new=M.RecurrentActor(p,batch=2,steps=10)
    memory,state,values,books,modes,targets=sample()
    with integer_matmuls():
        a=old.forward_call(memory,state,values[0],books,modes)
        b=new.forward_call(memory,state,values[0],books,modes,1)
    # Task memory is intentionally held fixed; compare the original predictions.
    np.testing.assert_array_equal(a['logits'].reshape(2,J.T,J.V)[:,J.NAMES:],
                                  b['logits'].reshape(2,M.T,J.V)[:,J.NAMES:J.T])
    assert new.cfg.NL==3 and new.active_depth is None


@pytest.mark.parametrize('depth',[1,2,4])
def test_shared_history_integer_update_parity(depth):
    p=base();a=M.RecurrentActor(p,batch=2,steps=10);b=M.RecurrentActor(p,batch=2,steps=10)
    data=sample(2)
    with integer_matmuls():a.train_batch(data,depth)
    with sparse_integer_matmuls():b.train_batch(data,depth)
    assert state_hash(a)==state_hash(b)
    for name in a.last['grads']:np.testing.assert_array_equal(a.last['grads'][name],b.last['grads'][name])
    assert {n.split('.')[0] for n in a.st if '.' in n}=={'0','1','2'}
    assert np.count_nonzero(a.last['grads']['0.o']) and np.count_nonzero(a.last['grads']['2.o'])
    assert not a.st['E'].P[J.EMPTY].any()
    for call in a.last['tape']:
        assert len(call['layers'])==depth+2
        for i,layer in enumerate(call['layers']):
            assert ('dsrc' in layer)==(1<i<=depth)
            if 1<i<=depth:assert len(layer['dsrc'])==i-1
        anchor=call['layers'][1]['x'].reshape(2,M.T,J.DIM)[:,:J.NAMES]
        for layer in call['layers'][2:]:
            np.testing.assert_array_equal(layer['x'].reshape(2,M.T,J.DIM)[:,:J.NAMES],anchor)


def test_reference_encoding_and_gold_values_are_not_inputs():
    c=case();memory,starts,paths=A.encode(c,9,4)
    assert starts.tolist()==[paths[0][0],paths[1][0],starts[-1]]
    for step,path in zip(c['steps'],paths):
        for u,v in zip(path,path[1:]):
            assert memory[u,:J.NAMES].argmax()==v
            assert memory[u,J.OP:J.ARG].argmax()==J.D.UNKNOWN
        assert memory[path[-1],J.OP:J.ARG].argmax()==step['token']
    bad={**c,'steps':[{**s,'value':30} for s in c['steps']]}
    np.testing.assert_array_equal(memory,A.encode(bad,9,4)[0])


@pytest.mark.parametrize('commit_at',[2,None])
def test_predictor_emits_only_after_learned_commit(commit_at):
    from tfs.recurrent_transition_eval import Predictor
    class FakeModel:
        def __init__(self):self.calls=[]
        def forward_call(self,*args,depth):
            self.calls.append(depth)
            logits=np.zeros((M.T,J.V),np.int64)
            logits[M.GATE,M.READY if depth==commit_at else M.THINK]=100
            logits[J.NAMES,J.NODE+3]=100
            return dict(logits=logits,x=np.full((M.T,J.DIM),depth,np.int64))
    model=FakeModel();predictor=Predictor(4,True)
    args=(model,np.zeros((J.NAMES,J.DIM),np.int64),J.node_state([0]),0,0,0)
    if commit_at is None:
        with pytest.raises(ValueError,match='did not commit'):predictor(*args)
        assert model.calls==[1,2,3,4]
        assert not predictor.trace[-1]['committed']
    else:
        pc,frame,state=predictor(*args)
        assert pc==3 and model.calls==[1,2]
        assert np.all(state==2) and predictor.trace[-1]['committed']


def test_teacher_retention_integer_parity():
    p=base();a=M.RecurrentActor(p,batch=2,steps=10);b=M.RecurrentActor(p,batch=2,steps=10)
    ta=J.Joint(0,batch=2,normalize=True,params=p)
    tb=J.Joint(0,batch=2,normalize=True,params=p)
    with integer_matmuls():a.train_batch(sample(),2,teacher=ta)
    with sparse_integer_matmuls():b.train_batch(sample(),2,teacher=tb)
    assert state_hash(a)==state_hash(b)
