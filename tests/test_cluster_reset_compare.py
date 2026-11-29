import numpy as np
import pytest
from triadic import cluster_reset_compare as C
from triadic.step_loops import integer_matmuls


@pytest.mark.parametrize('algorithm',['lloyd','emeans'])
@pytest.mark.parametrize('scaled',[False,True])
def test_eight_distinct_memories_and_fast_distance_parity(algorithm,scaled):
    bits=(np.arange(8)[:,None]>>np.arange(3))&1
    x=C.observations(np.repeat(bits,8,axis=0),np.zeros((64,4),np.int64))
    with integer_matmuls():
        codec=C.fit(x,algorithm,scaled,0)
        np.testing.assert_array_equal(codec.apply(x),x)
        np.testing.assert_array_equal(codec.choose(x),C.distances(codec.transform(x),codec.centers).argmin(-1))
        assert codec.info['occupied']==8
        assert all(v.dtype.kind in 'iu' for v in vars(codec).values() if isinstance(v,np.ndarray))
        assert C.array_bytes(codec)==(17+17+8*17+8+8*24)*8


def test_validation_uses_even_nuisance_and_distinct_read_schedule():
    x,q,t=C.validation()
    noise=(x[:,11:15]>0).sum(-1)
    assert (noise%2==0).all() and len(x)==192
    assert (q[[2,5,8]]<3).all() and (q[[3,7,11]]==3).all()
    assert t.shape==(12,192)


def test_linearized_centroid_exact_including_ties():
    rng=np.random.default_rng(4)
    x=rng.integers(-8192,8193,(64,24),dtype=np.int64)
    with integer_matmuls():
        codec=C.fit(x,'lloyd',False,0);linear=C.LinearCentroid(codec)
        np.testing.assert_array_equal(codec.apply(x),linear.apply(x))
        assert C.array_bytes(linear)==2688
        codec.centers[:]=codec.centers[0];codec.norms[:]=codec.norms[0]
        linear=C.LinearCentroid(codec)
        np.testing.assert_array_equal(codec.apply(x),linear.apply(x))
