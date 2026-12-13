import numpy as np
import pytest
from experiments.ikey_sdr.fit_emeans import assign_centroids
from experiments.ikey_sdr.emeans_codec import compress_emeans,decode_emeans
from experiments.ikey_sdr.trits import TritEncoder


def test_centroid_assignment_is_full_space_nearest_neighbor():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(9,17)).astype(np.float32);centers=rng.normal(size=(5,17)).astype(np.float32)
    ids,d=assign_centroids(x,centers)
    squared=np.sum((x[:,None]-centers[None])**2,axis=2)
    np.testing.assert_array_equal(ids,squared.argmin(1))
    np.testing.assert_allclose(d,squared.min(1),rtol=1e-6)


def test_prototype_residual_codec_has_no_clean_activation_dependency():
    rng=np.random.default_rng(43)
    centers=rng.normal(size=(7,19)).astype(np.float32)
    x=centers[[1,4,6]]+rng.normal(size=(3,19)).astype(np.float32)*.1
    encoder=TritEncoder(width=19,bits=128,k=16);mean=np.zeros(19,np.float32)
    ids,payload,norms,decoded,metrics=compress_emeans(x,centers,encoder,mean)
    np.testing.assert_array_equal(ids,[1,4,6])
    np.testing.assert_array_equal(decode_emeans(ids,payload,norms,centers,encoder),decoded)
    assert metrics['total_bytes_per_vector']==22 and metrics['shared_codebook_bytes']==centers.nbytes
    # A zero residual must recover its prototype exactly, without a per-record float vector.
    ids,payload,norms,decoded,_=compress_emeans(centers,centers,encoder,mean)
    np.testing.assert_array_equal(decoded,centers)
    with pytest.raises(ValueError):decode_emeans(ids.astype(np.int32),payload,norms,centers,encoder)
