"""Held-out cross-model retrieval, lossy decoding, and associative-memory tests."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .sdr import Encoder,unit,overlap,ranking,permuted_and,TriadicMemory,topk


def load_spaces(out):
    m=np.load(out/'alignment.npz'); ax=np.load(out/'axes.npz')
    def mapped(x): return m['muB']+float(m['s'])*(x-m['muA'])@m['R'].T
    def concept(x): return (x-ax['mean'])@ax['W']
    return m,ax,mapped,concept


def evaluate(out):
    m,ax,mapped,concept=load_spaces(out)
    a=np.load(out/'a_test.npy').astype(np.float32); b=np.load(out/'b_test.npy').astype(np.float32)
    x,y=concept(mapped(a)),concept(b)
    ca=np.load(out/'a_cal.npy').astype(np.float32); cb=concept(np.load(out/'b_cal.npy').astype(np.float32))
    # Separate paired linear alignment reference. It is explicitly supervised;
    # it is not the unpaired iKey algorithm or LLM weight training.
    fit=np.linalg.lstsq(np.c_[ca,np.ones(len(ca))],cb,rcond=1e-4)[0].astype(np.float32)
    paired=np.c_[a,np.ones(len(a))]@fit
    rng=np.random.default_rng(901)
    perm=rng.permutation(len(a))
    result=dict(n=len(x),upstream_score=float(m['score']),
                baselines=dict(full_aligned=ranking(unit(mapped(a)-m['muB'])@unit(b-m['muB']).T),
                               paired_linear_128=ranking(unit(paired)@unit(y).T)),retrieval=[],reconstruction=[],memory={})
    data=json.loads((out/'data.json').read_text())['groups']['test']
    tokens=np.array([r['ids'][p] for r,positions in zip(data['rows'],data['positions']) for p in positions])
    same_token=tokens[:,None]==tokens[None,:]
    eligible=(same_token.sum(1)>=2)
    def record(scores,kind,noise,reference_credit=None):
        row=dict(kind=kind,noise=noise,**ranking(scores))
        # Repeated-token candidates prevent lexical identity alone from winning.
        hard=np.where(same_token,scores,-np.inf)
        rr=np.flatnonzero(eligible)
        row['same_token_top1']=ranking(hard[rr],truth=rr)['top1']
        row['same_token_queries']=len(rr)
        ties=(scores==scores.max(1,keepdims=True)).sum(1)
        credit=(scores[np.arange(len(scores)),np.arange(len(scores))]==scores.max(1))/ties
        if reference_credit is not None:
            # Resample whole 48-token passages, not correlated token positions.
            blocks=(credit-reference_credit).reshape(-1,8).mean(1)
            boot=np.random.default_rng(902).integers(0,len(blocks),(2000,len(blocks)))
            ci=np.quantile(blocks[boot].mean(1),[.025,.975])
            row['difference_from_continuous']=float(blocks.mean())
            row['paired_passage_bootstrap_95ci']=ci.tolist()
        result['retrieval'].append(row)
        return credit
    for noise in (0.,0.1,0.25,0.5,1.):
        eps=rng.standard_normal(x.shape).astype(np.float32)*noise
        baseline_credit=record(unit(x+eps)@unit(y).T,'continuous_128',noise)
        for bits,k in ((128,8),(2048,40),(8192,160)):
            enc=Encoder(bits=bits,k=k)
            sx,sy=enc.encode(x+eps),enc.encode(y)
            scores=overlap(sx,sy)
            record(scores,f'sdr_{bits}_{k}',noise,baseline_credit)
            if noise==0:
                result['baselines'][f'permuted_{bits}']=ranking(scores[:,perm])
                if bits!=128:
                    result['baselines'][f'independent_projection_{bits}']=ranking(overlap(sx,Encoder(bits=bits,k=k,seed=42).encode(y)))
                same=overlap(sy,sy)
                result['baselines'][f'same_model_{bits}']=ranking(same)
                decoded=enc.backproject(sy)
                result['reconstruction'].append(dict(bits=bits,k=k,
                    mean_direction_cosine=float(np.mean((decoded*unit(y)).sum(1))),
                    packed_bytes_per_code=(bits+7)//8,
                    unique_gallery_codes=int(len(np.unique(np.packbits(sy,axis=1),axis=0))),
                    original_float32_bytes_per_vector=128*4,
                    projection_bytes=enc.projection.nbytes,
                    clean_vector_memory_required_for_exact_retrieval=True))
        # Encoding controls separate lossy coding from a possibly weak unpaired map.
        for label,control in (('paired',paired),('same_model',y)):
            cc=record(unit(control+eps)@unit(y).T,f'{label}_continuous_128',noise)
            for bits,k in ((128,8),(2048,40),(8192,160)):
                enc=Encoder(bits=bits,k=k)
                record(overlap(enc.encode(control+eps),enc.encode(y)),f'{label}_sdr_{bits}_{k}',noise,cc)
        print(f'Retrieval noise={noise} complete',flush=True)
    # Token-position traces on held-out text. Similarity is descriptive, not proof of a circuit.
    enc=Encoder(bits=2048,k=40)
    sx,sy=enc.encode(x),enc.encode(y)
    trace=[]; off=0
    for row,pos in zip(data['rows'],data['positions']):
        for j,p in enumerate(pos):
            trace.append(dict(article=row['title'],text_sha256=row['sha256'],position=p,token=row['ids'][p],
                              cosine=float(unit(x[off+j:off+j+1])[0]@unit(y[off+j:off+j+1])[0]),
                              overlap=int(np.logical_and(sx[off+j],sy[off+j]).sum())))
        off+=len(pos)
    (out/'token_trace.json').write_text(json.dumps(trace,indent=2)+'\n')
    # 128 stored triples made from real activation codes; associations are synthetic.
    n=128
    codes=Encoder(bits=2048,k=8).encode(y[:3*n]).reshape(3,n,2048)
    and_results=[]
    for width,k in ((128,8),(2048,40),(8192,160)):
        triples=Encoder(bits=width,k=k).encode(y[:3*n]).reshape(3,n,width)
        bound=permuted_and(*triples)
        and_results.append(dict(triples=n,bits=width,k=k,active_bits_mean=float(bound.sum(1).mean()),
                                empty_fraction=float(np.mean(bound.sum(1)==0)),invertible=False,
                                independent_uniform_expected_active=k**3/width**2))
    result['memory']['permuted_and']=and_results
    cube=TriadicMemory(2048)
    for triple in zip(*codes): cube.write(*triple)
    recalls={}
    for missing in range(3):
        known=[j for j in range(3) if j!=missing]
        recovered=np.stack([cube.read(codes[known[0],i],codes[known[1],i],missing) for i in range(n)])
        # Reconstruct first, then cleanup against stored candidate codes.
        output=topk(recovered,8)
        recalls[str(missing)]=dict(exact_code=float(np.mean(np.all(output==codes[missing],axis=1))),
                                 cleanup=ranking(overlap(output,codes[missing])))
    result['memory']['explicit_tensor']=dict(triples=n,k=8,bits=2048,recall=recalls,
        indexed_counters=sum(sum(len(v) for v in t.values()) for t in cube.tables),learned_associations=True)
    noisy_recall=[]
    for dropout in (.25,.5):
        for missing in range(3):
            known=[j for j in range(3) if j!=missing]
            left=codes[known[0]] & (rng.random(codes[known[0]].shape)>=dropout)
            right=codes[known[1]] & (rng.random(codes[known[1]].shape)>=dropout)
            recovered=np.stack([cube.read(left[i],right[i],missing) for i in range(n)])
            output=topk(recovered,8)
            valid=recovered.max(1)>0
            noisy_recall.append(dict(missing_role=missing,dropout=dropout,zero_evidence=float(np.mean(~valid)),
                exact_code=float(np.mean(valid & np.all(output==codes[missing],axis=1))),
                cleanup=ranking(overlap(output,codes[missing]))))
    result['memory']['explicit_tensor']['noisy_queries']=noisy_recall
    # Circular convolution preserves a real-valued bound vector, not a sparse binary code.
    # Centre and normalize codes to remove their DC offset; correlation is approximate.
    vectors=unit(codes.astype(np.float32)-8/2048)
    freq=np.fft.rfft(vectors,axis=-1)
    conv=np.fft.irfft(freq.prod(axis=0),n=2048,axis=-1)
    hr={};shared={}
    bundle=conv.sum(0)
    for missing in range(3):
        known=[j for j in range(3) if j!=missing]
        recovered=np.fft.irfft(np.fft.rfft(conv,axis=-1)*freq[known[0]].conj()*freq[known[1]].conj(),n=2048,axis=-1)
        hr[str(missing)]=ranking(unit(recovered)@vectors[missing].T)
        recovered_shared=np.fft.irfft(np.fft.rfft(bundle)[None]*freq[known[0]].conj()*freq[known[1]].conj(),n=2048,axis=-1)
        shared[str(missing)]=ranking(unit(recovered_shared)@vectors[missing].T)
    result['memory']['circular_convolution']=dict(triples=n,given_correct_record_cleanup=hr,shared_superposition_cleanup=shared,bound_dtype='float64',separate_records_bytes=conv.nbytes,shared_bundle_bytes=bundle.nbytes,
                                                 cleanup_dictionary_required=True)
    (out/'retrieval.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True)
    evaluate(p.parse_args().out)
