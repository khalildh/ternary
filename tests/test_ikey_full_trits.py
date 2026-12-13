import numpy as np
from experiments.ikey_sdr.full_trit_codec import compress_full,decode_full
from experiments.ikey_sdr.trits import TritEncoder,pack_trits


def test_full_state_codec_decodes_only_packed_data_and_norms():
    rng=np.random.default_rng(4);values=rng.normal(size=(9,17)).astype(np.float32)
    mean=rng.normal(size=17).astype(np.float32);enc=TritEncoder(width=17,bits=64,k=12)
    payload,norms,decoded,meta=compress_full(values,mean,enc)
    expected=mean+enc.backproject(enc.encode(values-mean))*np.linalg.norm(values-mean,axis=1,keepdims=True)
    np.testing.assert_allclose(decoded,expected,atol=1e-6)
    np.testing.assert_allclose(decode_full(payload.copy(),norms.copy(),mean,enc),decoded,atol=0)
    assert meta['input_dimensions']==17 and meta['index_sign_bytes_per_vector']==11
    assert meta['total_bytes_per_vector']==15
    np.testing.assert_allclose(np.linalg.norm(decoded-mean,axis=1),norms,rtol=2e-7)


def test_full_state_mean_and_sign_controls():
    rng=np.random.default_rng(5);mean=rng.normal(size=19).astype(np.float32)
    x=rng.normal(size=(4,19)).astype(np.float32);enc=TritEncoder(width=19,bits=128,k=16)
    p,n,decoded,_=compress_full(mean+x,mean,enc)
    reversed_payload,_,_=pack_trits(-enc.encode(x))
    np.testing.assert_allclose(decode_full(reversed_payload,n,mean,enc),2*mean-decoded,atol=1e-6)
    _,_,zero,_=compress_full(np.tile(mean,(4,1)),mean,enc)
    np.testing.assert_array_equal(zero,np.tile(mean,(4,1)))
