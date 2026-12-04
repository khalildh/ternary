import numpy as np
import pytest
from triadic.step_loops import integer_matmuls,state_hash
from triadic.sparse_integer import sparse_integer_matmuls
from tfs import joint_actor_block as J
from tfs.thinking_actor import Thinking


def sample():
    # Valid synthetic supplied program; numerical targets are test data only.
    case=dict(length=2,start=2,book=0,steps=[dict(token=15,right=1,value=3),dict(token=15,right=1,value=4)])
    return J.batch(np.random.default_rng(19),[case],2)


def test_one_iteration_exactly_matches_previous_joint_training():
    a=J.Joint(0,batch=2,steps=10,normalize=True)
    b=Thinking(0,batch=2,steps=10,normalize=True,iterations=1)
    with integer_matmuls():a.train_joint(sample());b.train_joint(sample())
    assert state_hash(a)==state_hash(b)
    for k in a.last['grads']:np.testing.assert_array_equal(a.last['grads'][k],b.last['grads'][k])


@pytest.mark.parametrize('iterations',[2,4])
def test_refinement_dense_sparse_full_update_parity(iterations):
    a=Thinking(0,batch=2,steps=10,normalize=True,iterations=iterations)
    b=Thinking(0,batch=2,steps=10,normalize=True,iterations=iterations)
    with integer_matmuls():a.train_joint(sample())
    with sparse_integer_matmuls():b.train_joint(sample())
    assert state_hash(a)==state_hash(b)
    for k in a.last['grads']:np.testing.assert_array_equal(a.last['grads'][k],b.last['grads'][k])
    assert set(a.st)==set(J.Joint(0,batch=2).st)
    for call in a.last['tape']:
        assert len(call['inner_tape'])==iterations
        assert all(not step['dlogits'].any() for step in call['inner_tape'][:-1])
        assert np.count_nonzero(call['inner_tape'][0]['dxin'])>0


def test_refinement_preserves_external_inputs_and_rereads_stable_memory():
    tr=Thinking(0,batch=2,steps=10,normalize=True,iterations=4)
    memory,state,values,books,modes,targets=sample()
    original=tr.forward;seen=[]
    def tracked(*args,**kwargs):
        seen.append(kwargs['x_in'].copy().reshape(2,J.T,J.DIM))
        return original(*args,**kwargs)
    tr.forward=tracked
    with integer_matmuls():tr.forward_call(memory,state,values[0],books,modes,targets[0])
    assert len(seen)==4
    for x in seen:
        np.testing.assert_array_equal(x[:,:J.NAMES],memory)
        np.testing.assert_array_equal(x[:,J.NAMES:,J.CARRY==0],seen[0][:,J.NAMES:,J.CARRY==0])
    assert not np.array_equal(seen[0][:,J.NAMES:],seen[1][:,J.NAMES:])
