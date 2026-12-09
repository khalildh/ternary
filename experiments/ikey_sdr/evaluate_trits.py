"""Matched real-activation comparison of binary and signed sparse codes."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .evaluate import load_spaces
from .sdr import Encoder,unit,ranking,pack_active_indices,packed_index_overlap,TriadicMemory,topk
from .trits import TritEncoder,pack_trits,trit_overlap,SignedTriadicMemory,signed_topk


def credit(scores):
    maximum=scores.max(1)
    return (scores[np.arange(len(scores)),np.arange(len(scores))]==maximum)/(scores==maximum[:,None]).sum(1)


def difference(a,b):
    blocks=(a-b).reshape(-1,8).mean(1)
    ids=np.random.default_rng(902).integers(0,len(blocks),(2000,len(blocks)))
    return dict(mean=float(blocks.mean()),passage_bootstrap_95ci=np.quantile(blocks[ids].mean(1),[.025,.975]).tolist())


def memory(y):
    """Matched support-dropout counts, using a separate seed from retrieval."""
    result=[];n=128;width=2048;k=8
    for signed in (False,True):
        codes=(TritEncoder if signed else Encoder)(bits=width,k=k).encode(y[:3*n]).reshape(3,n,width)
        cube=(SignedTriadicMemory if signed else TriadicMemory)(width)
        for triple in zip(*codes):cube.write(*triple)
        rng=np.random.default_rng(1901)
        for dropout in (0.,.25,.5):
            for missing in range(3):
                known=[j for j in range(3) if j!=missing]
                inputs=[]
                for role in known:
                    v=codes[role].copy()
                    # Same number and ordinal active positions removed in both encodings.
                    for row in v:
                        active=np.flatnonzero(row)
                        row[active[rng.random(k)<dropout]]=0
                    inputs.append(v)
                recovered=np.stack([cube.read(inputs[0][i],inputs[1][i],missing) for i in range(n)])
                output=(signed_topk if signed else topk)(recovered,k)
                valid=np.any(recovered!=0,axis=1)
                scores=output.astype(np.float32)@codes[missing].astype(np.float32).T
                result.append(dict(signed=signed,width=width,k=k,triples=n,missing_role=missing,dropout=dropout,
                    zero_evidence=float(np.mean(~valid)),exact_code=float(np.mean(valid & np.all(output==codes[missing],axis=1))),
                    cleanup=ranking(scores),indexed_counters=sum(sum(len(v) for v in t.values()) for t in cube.tables)))
    return result


def run(out):
    _,_,mapped,concept=load_spaces(out)
    x=concept(mapped(np.load(out/'a_test.npy').astype(np.float32)))
    y=concept(np.load(out/'b_test.npy').astype(np.float32))
    data=json.loads((out/'data.json').read_text())['groups']['test']
    tokens=np.array([r['ids'][p] for r,positions in zip(data['rows'],data['positions']) for p in positions])
    same=tokens[:,None]==tokens[None,:];eligible=np.flatnonzero(same.sum(1)>=2)
    rng=np.random.default_rng(901);perm=rng.permutation(len(x))
    result=dict(n=len(x),score='signed dot product (same-sign matches minus opposite-sign matches)',
        projection_seed=41,noise_seed=901,noise_matches_binary_experiment=True,retrieval=[],controls={},storage=[])
    configs=[(False,128,8),(True,128,8),(False,2048,40),(True,2048,40),
             (False,8192,160),(True,8192,160),(True,8192,148)]
    cached={}
    for signed,width,k in configs:
        enc=(TritEncoder if signed else Encoder)(bits=width,k=k)
        codes=enc.encode(y);packed,_,_=(pack_trits if signed else pack_active_indices)(codes)
        cached[signed,width,k]=enc,codes,packed
        result['storage'].append(dict(signed=signed,width=width,k=k,bytes_per_code=packed.shape[1],
            projection_bytes=enc.projection.nbytes,mean_direction_cosine=float(np.mean(np.sum(enc.backproject(codes)*unit(y),axis=1)))))
    for noise in (0.,.1,.25,.5,1.):
        eps=rng.standard_normal(x.shape).astype(np.float32)*noise
        continuous=unit(x+eps)@unit(y).T;reference=credit(continuous)
        result['retrieval'].append(dict(kind='continuous_128',noise=noise,**ranking(continuous),
            same_token_top1=ranking(np.where(same,continuous,-np.inf)[eligible],truth=eligible)['top1']))
        binary={}
        for signed,width,k in configs:
            enc,codes,packed=cached[signed,width,k]
            q=enc.encode(x+eps);qp,_,_=(pack_trits if signed else pack_active_indices)(q)
            start=time.perf_counter()
            scores=(trit_overlap if signed else packed_index_overlap)(qp,packed,width,k)
            elapsed=time.perf_counter()-start
            c=credit(scores)
            row=dict(kind=('trits' if signed else 'bits')+f'_{width}_{k}',noise=noise,**ranking(scores),
                same_token_top1=ranking(np.where(same,scores,-np.inf)[eligible],truth=eligible)['top1'],
                difference_from_continuous=difference(c,reference),packed_search_seconds=elapsed)
            if signed:row['difference_from_binary']=difference(c,binary[width])
            else:binary[width]=c
            result['retrieval'].append(row)
            if noise==0:
                # Float32 sums of <=160 signed unit values are exact. Avoid int8 overflow.
                dense=q.astype(np.float32)@codes.astype(np.float32).T
                np.testing.assert_array_equal(scores,dense)
                result['controls'][row['kind']]=dict(all_packed_scores_exact=True,score_entries=scores.size,
                    wrong_labels=ranking(scores[:,perm]),
                    same_model=ranking(codes.astype(np.float32)@codes.astype(np.float32).T))
                if signed:
                    result['controls'][row['kind']]['all_signs_flipped']=ranking(-scores)
                    if width!=128:
                        independent=TritEncoder(bits=width,k=k,seed=42).encode(y)
                        result['controls'][row['kind']]['independent_projection']=ranking(q.astype(np.float32)@independent.astype(np.float32).T)
            print(row['kind'],noise,row['top1'],flush=True)
        (out/'trit_retrieval_partial.json').write_text(json.dumps(result,indent=2)+'\n')
    result['memory']=memory(y)
    (out/'trit_retrieval.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
