import numpy as np
from triadic import delayed_query_reset as D
from triadic import state_regularized_query as S
from triadic.step_loops import integer_matmuls


def test_queries_arrive_later_and_require_all_bits():
    rows,x,q,t=D.evalset()
    assert len(rows)==768 and (q[:3]==3).all()
    assert set(q[[3,7,11]].ravel())=={0,1,2}
    for b in range(8):
        m=rows[:,0]==b
        for j in range(3):
            assert (t[(q==j)&m[None,:]]==((b>>j)&1)).all()
    # Current instruction has no side channel to future instructions.
    assert (x[:,3:7]==0).all()


def test_integer_centroids_and_reconstruction_codec():
    x=np.zeros((32,24),np.int64);x[:,8]=np.tile([-8192,8192],16)
    with integer_matmuls():
        c=D.Centroids(x,2,0)
        np.testing.assert_array_equal(c.apply(x),x)
        q=D.QBI(x,0,bits=1,steps=500)
        assert q.apply(x).dtype==np.int64
        assert q.info['history'][-1]['sse']<q.info['history'][0]['sse']


def test_sr_integer_projection_zero_gradient_and_normalization():
    rng=np.random.default_rng(0)
    x=rng.integers(-8192,8193,(3,24),dtype=np.int64)
    s=rng.integers(-8192,8193,(8,24),dtype=np.int64);s[:,:7]=0
    with integer_matmuls():
        out,tape=S.project(x,s)
        assert out.dtype==np.int64
        assert np.abs(tape[1].sum(-1)-(1<<24)).max()<=4
        dx,gs=S.project_backward(np.zeros_like(x),s,tape)
        assert not dx.any() and not gs.any()
        dx,gs=S.project_backward(np.full_like(x,1<<20),s,tape)
        assert not dx[:,:7].any() and not gs[:,:7].any() and gs[:,7:].any()


def test_future_queries_cannot_change_prefix():
    tr=D.Trainer(0,batch=2);tr.trace=False
    x=D.observations(np.array([[0,1,0],[1,0,1]]),np.zeros((2,4),np.int64))
    q=np.full((12,2),3,np.int64);other=q.copy();other[4:]=0
    with integer_matmuls():
        _,a=D.execute(tr,x,q);_,b=D.execute(tr,x,other)
        for i in range(4):np.testing.assert_array_equal(a['heads'][i]['x'],b['heads'][i]['x'])


def test_sr_centroid_gradient_matches_integer_finite_difference():
    rng=np.random.default_rng(1)
    x=rng.integers(-8192,8192,(2,24),dtype=np.int64)
    s=rng.integers(-8192,8192,(8,24),dtype=np.int64);s[:,:7]=0
    with integer_matmuls():
        out,tape=S.project(x,s)
        _,gs=S.project_backward(np.full_like(out,1<<24),s,tape)
        for i,j in [(0,8),(2,12),(7,20)]:
            plus=s.copy();minus=s.copy();plus[i,j]+=1024;minus[i,j]-=1024
            actual=int((S.project(x,plus)[0]-S.project(x,minus)[0]).sum())
            expected=int((gs[i,j]*2048)//(1<<24))
            assert abs(actual-expected)<=4


def test_multilayer_qbi_learns_a_binary_memory_control():
    from triadic.query_qbi_mlp import MLP
    x=np.zeros((64,24),np.int64);x[:,8]=np.tile([-8192,8192],32)
    with integer_matmuls():
        codec=MLP(x,0,steps=3000)
        assert codec.info['occupied']>=2
        assert codec.info['history'][-1]['sse']*100<codec.info['history'][0]['sse']
        np.testing.assert_array_equal(codec.apply(x)[:,8]>0,x[:,8]>0)
