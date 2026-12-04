import itertools
import numpy as np
from triadic import tiny_signal_reset as T
from triadic.step_loops import integer_matmuls


def data(parity):
    bits=np.array(list(itertools.product(range(2),repeat=3)),np.int64)
    noise=np.array([n for n in itertools.product(range(2),repeat=4) if sum(n)%2==parity],np.int64)
    bits=np.repeat(bits,8,axis=0);noise=np.tile(noise,(8,1))
    x=np.zeros((64,24),np.int64);x[:,8:11]=(2*bits-1)*256
    return x,noise,bits


def test_rotation_is_exact_and_behavior_cancels_balanced_distractors():
    x,n,bits=data(0);xt,nt,bt=data(1)
    with integer_matmuls():
        for amplitude in (0,256,16384):
            view=T.View(0,amplitude)
            np.testing.assert_array_equal(view.rotation@view.rotation.T,np.eye(32,dtype=np.int64)*32)
            y=view.encode(x,n);codec=T.Behavior(view,x,y,bits)
            code=codec.choose(view.encode(xt,nt))
            np.testing.assert_array_equal(code,bt@np.array([4,2,1],np.int64))
            assert codec.info['fit_errors']==0


def test_whitening_uses_only_integer_arrays_and_retains_signal():
    x,n,bits=data(0)
    with integer_matmuls():
        y=T.View(0,16384).encode(x,n)
        pre=T.Preprocess(y,'whiten');w=pre.apply(y)
        assert w.dtype==np.int64 and pre.lower.dtype==np.int64
        assert np.all(pre.lower.diagonal()>0)
        # Different relevant inputs with the same nuisance remain distinguishable.
        assert len(np.unique(w[::8],axis=0))==8
        assert np.max(np.abs(w))<4096


def test_stress_validation_and_test_nuisance_splits_are_disjoint():
    _,a,qa,_=T.cases(True);_,b,qb,_=T.cases(False)
    assert (a.sum(-1)%2==0).all() and (b.sum(-1)%2==1).all()
    assert len(a)==192 and len(b)==384
    assert (qa[[2,5,8]]<3).all() and (qb[[3,7,11]]<3).all()


def test_integer_whitening_covariance_on_ill_conditioned_full_rank_data():
    h=np.ones((1,1),np.int64)
    for _ in range(6):h=np.block([[h,h],[h,-h]])
    scales=np.array([1]*8+[2]*8+[256]*8+[16384]*8,np.int64)
    with integer_matmuls():
        y=(h[:,1:33]*scales)@T.View(0,1).rotation
        w=T.Preprocess(y,'whiten').apply(y);cov=(w.T@w)//len(w)
        assert cov.diagonal().min()>63000 and cov.diagonal().max()<66000
        assert np.abs(cov-np.diag(cov.diagonal())).max()<1000
