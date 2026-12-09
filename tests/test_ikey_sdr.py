import numpy as np
import pytest
from experiments.ikey_sdr.sdr import Encoder,topk,overlap,ranking,TriadicMemory,permuted_and


def test_exact_packed_overlap_and_nonbyte_width():
    rng=np.random.default_rng(7)
    a=rng.random((9,17))<.3; b=rng.random((11,17))<.3
    np.testing.assert_array_equal(overlap(a,b,batch=2),a.astype(int)@b.astype(int).T)


def test_topk_ties_and_sparsity():
    bits=topk(np.zeros((3,128)),8)
    assert np.all(bits.sum(1)==8)
    assert np.all(bits[:,:8]) and not bits[:,8:].any()
    with pytest.raises(ValueError): topk(np.array([[np.nan]]),1)
    with pytest.raises(ValueError): topk(np.ones((2,3)),4)


def test_no_first_index_advantage():
    score=np.zeros((7,7))
    assert ranking(score)['top1']==pytest.approx(1/7)
    assert ranking(score)['strict_top1']==0
    assert ranking(np.eye(7))['top1']==1


def test_shared_projection_and_information_loss():
    a=Encoder(bits=2048,k=40); b=Encoder(bits=2048,k=40)
    x=np.random.default_rng(9).normal(size=(4,128))
    np.testing.assert_array_equal(a.encode(x),b.encode(x))
    # Every positive scalar multiple has the same bits: magnitude is unrecoverable.
    np.testing.assert_array_equal(a.encode(x),a.encode(3*x))
    assert np.all(a.encode(x).sum(1)==40)
    assert np.isfinite(a.backproject(a.encode(x))).all()


def test_triadic_recall_any_two_and_and_collision():
    codes=np.eye(12,dtype=bool).reshape(3,4,12)
    mem=TriadicMemory(12)
    for triple in zip(*codes): mem.write(*triple)
    for missing in range(3):
        known=[j for j in range(3) if j!=missing]
        for i in range(4):
            recovered=topk(mem.read(codes[known[0],i],codes[known[1],i],missing)[None,:],1)[0]
            np.testing.assert_array_equal(recovered,codes[missing,i])
    # Different third vectors can produce exactly the same AND (including zero).
    a=np.array([[1,0,0,0]],bool); b=np.array([[0,1,0,0]],bool)
    assert np.array_equal(a&b&np.array([[0,0,1,0]],bool),a&b&np.array([[0,0,0,1]],bool))


def test_chunked_whitening_matches_full_covariance():
    pytest.importorskip('torch')
    from experiments.ikey_sdr.bounded import fit_whitener
    x=np.random.default_rng(12).normal(size=(81,9)).astype(np.float32)
    a=fit_whitener(x,5,chunk=7); b=fit_whitener(x,5,chunk=81)
    np.testing.assert_allclose(a.mean,b.mean,atol=1e-7)
    # Eigenvector signs are arbitrary; compare the induced metric.
    np.testing.assert_allclose(a.weights@a.weights.T,b.weights@b.weights.T,atol=1e-6)
    z=(x-a.mean)@a.weights
    np.testing.assert_allclose(z.T@z/(len(x)-1),np.eye(5),atol=1e-6)


def test_fact_tokenizer_wrapper_and_fast_tokenizer():
    from experiments.ikey_sdr.facts import encode_facts
    class Fast:
        eos_token_id=9
        _tokenizer=object()  # A fast HF tokenizer also has a low-level backend.
        def __call__(self,text,**kw):
            return dict(input_ids=[1,2,3],offset_mapping=[(0,3),(4,9),(10,12)])
        def encode(self,text,**kw): return [1,2,3,4]
    class Wrapper:
        def __init__(self,tok): self._tokenizer=tok
    rows=[dict(prompt='Ada lives in',end=3,answer='London')]
    expected=encode_facts(Fast(),rows)
    assert expected==encode_facts(Wrapper(Fast()),rows)
    assert expected[0]['pos']==1 and expected[0]['ids']==[9,1,2,3]


def test_tiled_mutual_neighbours_match_exhaustive_with_ties():
    torch=pytest.importorskip('torch')
    from experiments.ikey_sdr.bounded import mutual_pairs
    gen=torch.Generator().manual_seed(9)
    a=torch.randn(17,5,generator=gen);b=torch.randn(23,5,generator=gen)
    a[1]=a[0];b[3]=b[2]
    distance=(b*b).sum(1)[None]-2*a@b.T+(a*a).sum(1)[:,None]
    nearest=distance.argmin(1);reverse=distance.argmin(0)
    ids=torch.arange(len(a));keep=reverse[nearest]==ids
    for tile in (1,3,8,100):
        i,j=mutual_pairs(a,b,step=tile)
        assert torch.equal(i,ids[keep]) and torch.equal(j,nearest[keep])


def test_active_index_storage_is_lossless_and_260_bytes():
    from experiments.ikey_sdr.sdr import pack_active_indices,unpack_active_indices,packed_index_overlap
    rng=np.random.default_rng(15)
    codes=topk(rng.normal(size=(13,8192)),160)
    payload,width,k=pack_active_indices(codes)
    assert payload.shape==(13,260)
    indices=unpack_active_indices(payload,width,k)
    expected=np.nonzero(codes)[1].reshape(13,160)
    np.testing.assert_array_equal(indices,expected)
    np.testing.assert_array_equal(packed_index_overlap(payload[:5],payload,width,k,batch=3),overlap(codes[:5],codes))


def test_active_indices_boundaries_and_malformed_payloads():
    from experiments.ikey_sdr.sdr import pack_active_indices,unpack_active_indices
    for width,k in ((17,3),(128,8),(2048,40),(65536,2)):
        codes=np.zeros((1,width),bool);codes[0,np.linspace(0,width-1,k,dtype=int)]=True
        packed,w,got=pack_active_indices(codes)
        np.testing.assert_array_equal(unpack_active_indices(packed,w,got)[0],np.flatnonzero(codes[0]))
    with pytest.raises(ValueError):unpack_active_indices(np.zeros((1,260),np.uint8),8192,160)
    codes=np.zeros((1,17),bool);codes[0,[0,16]]=True
    packed,w,k=pack_active_indices(codes);packed[0,-1]|=128
    with pytest.raises(ValueError):unpack_active_indices(packed,w,k)


def test_sparse_trits_preserve_sign_and_exact_budget():
    from experiments.ikey_sdr.trits import TritEncoder,pack_trits,unpack_trits,trit_overlap
    rng=np.random.default_rng(19);x=rng.normal(size=(7,128))
    enc=TritEncoder(bits=8192,k=160);codes=enc.encode(x)
    assert set(np.unique(codes))=={-1,0,1}
    assert np.all(np.count_nonzero(codes,axis=1)==160)
    np.testing.assert_array_equal(enc.encode(-x),-codes)
    payload,width,k=pack_trits(codes);assert payload.shape==(7,280)
    pos,sg=unpack_trits(payload,width,k)
    restored=np.zeros_like(codes);np.put_along_axis(restored,pos,sg,axis=1)
    np.testing.assert_array_equal(restored,codes)
    exact=codes.astype(np.int32)@codes.astype(np.int32).T
    np.testing.assert_array_equal(trit_overlap(payload,payload,width,k,batch=2),exact)
    flipped,_,_=pack_trits(-codes)
    np.testing.assert_array_equal(trit_overlap(payload,flipped,width,k),-exact)
    matched=TritEncoder(bits=8192,k=148).encode(x)
    assert pack_trits(matched)[0].shape==(7,259)


def test_signed_triadic_memory_recovers_values_and_signs():
    from experiments.ikey_sdr.trits import SignedTriadicMemory,signed_topk
    codes=np.eye(12,dtype=np.int8).reshape(3,4,12)
    codes[0,::2]*=-1;codes[1,1::2]*=-1;codes[2]*=-1
    mem=SignedTriadicMemory(12)
    for triple in zip(*codes):mem.write(*triple)
    for missing in range(3):
        known=[i for i in range(3) if i!=missing]
        for j in range(4):
            score=mem.read(codes[known[0],j],codes[known[1],j],missing)
            np.testing.assert_array_equal(signed_topk(score[None],1)[0],codes[missing,j])


def test_invalid_trit_payload_is_rejected():
    from experiments.ikey_sdr.trits import pack_trits,unpack_trits
    with pytest.raises(ValueError):pack_trits(np.array([[0,2,-1]]))
    # Words 0 and 1 encode both signs of position zero, which is invalid.
    payload=np.packbits(np.array([[0,0,0,1,0,0]],np.uint8),axis=1,bitorder='little')
    with pytest.raises(ValueError):unpack_trits(payload,4,2)
