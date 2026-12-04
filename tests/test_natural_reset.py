import numpy as np
import pytest
from triadic import natural_reset as N
from triadic.step_loops import integer_matmuls


def test_stream_history_splits_and_memory_targets():
    data=[N.episodes(0,s) for s in ('fit','validation','test')]
    sets=[set(map(tuple,d[-1].T)) for d in data]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    x,q,s,t,_=data[-1]
    assert len(x)==384 and (q[[3,7,11]]<3).all()
    np.testing.assert_array_equal(t[q==3],s[q==3])
    bits=(x[:,16:19]>0).astype(np.int64)
    for query in range(3):
        np.testing.assert_array_equal(t[q==query],np.broadcast_to(bits[:,query],t.shape)[q==query])


def test_future_commands_and_stream_do_not_change_prefix():
    tr=N.Trainer(0,batch=2);tr.trace=False
    x=N.initial(np.array([[0,1,0],[1,0,1]],np.int64))
    q=np.full((12,2),3,np.int64);s=np.zeros_like(q)
    q2=q.copy();s2=s.copy();q2[4:]=0;s2[4:]=7
    with integer_matmuls():
        _,a=N.execute(tr,x,q,s);_,b=N.execute(tr,x,q2,s2)
        for i in range(4):np.testing.assert_array_equal(a['heads'][i]['x'],b['heads'][i]['x'])


@pytest.mark.parametrize('mode',['raw','standard','whiten'])
def test_integer_emeans_preserves_eight_distinct_states(mode):
    bits=np.repeat((np.arange(8)[:,None]>>np.arange(3))&1,8,axis=0)
    x=N.initial(bits)
    with integer_matmuls():
        c=N.EMeans(x,8,mode,0)
        np.testing.assert_array_equal(c.apply(x),x)
        assert c.info['occupied']==8 and c.centers.dtype==np.int64
