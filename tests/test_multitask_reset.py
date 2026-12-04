import numpy as np
import pytest
from triadic import multitask_reset as M
from triadic.step_loops import integer_matmuls


def test_split_and_differing_information_requirements():
    rows,obs,target,heldout=M.dataset()
    assert heldout.sum()==80 and (~heldout).sum()==240
    assert not set(map(tuple,rows[heldout])) & set(map(tuple,rows[~heldout]))
    # Joint task needs four futures; each other task needs two.
    for t,k in enumerate((2,2,2,4)):
        ix=(rows[:,0]==0)&(rows[:,1]==t)
        assert len(np.unique(target[-1,ix]))==k
    # Distractor never changes a correct trajectory.
    np.testing.assert_array_equal(target[:,::2],target[:,1::2])


def test_integer_multiclass_fit_and_reset_has_no_future_oracle(monkeypatch):
    x=np.array([[127,0,127],[0,127,127],[-127,0,127],[0,-127,127]],np.int64)
    y=np.arange(4)
    w,info=M.fit(x,y,4,0)
    assert info['wrong']==0 and w.dtype==np.int64
    tr=M.Trainer(0,batch=2); tr.st['0.C'].P[:]=0
    tr.prototypes=np.zeros((10,4,24),np.int64)
    tr.prototypes[:,:,0]=65536
    tr.counts=np.full(10,4,np.int64)
    tr.encoder=np.zeros((25,4),np.int64); tr.quadratic=False
    tr.interval=2
    monkeypatch.setattr(M,'forward',lambda *a: (_ for _ in ()).throw(AssertionError('lookahead')))
    with integer_matmuls():
        tr.forward_trace(np.array([0,1]),np.zeros((8,2),np.int64))
        with pytest.raises(ValueError): tr.train_trace(None,None)
