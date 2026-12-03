"""Eight-state integer clustering search, validation selection and CPU profiling."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import time
import tracemalloc
import numpy as np
from htm.core import rshr
from triadic.delayed_query_reset import Trainer,Behavioral,Centroids,observations,execute,evalset,targets,feats
from triadic.step_loops import H,integer_matmuls,state_hash


class Cluster:
    def transform(self,x):return H.B.rdivs((feats(x)-self.mean)*256,self.scale)
    def choose(self,x):
        f=self.transform(x)
        # The row norm is common to every candidate: exact squared-distance argmin.
        return (2*(f@self.centers.T)-self.norms).argmax(-1)
    def apply(self,x):return self.prototypes[self.choose(x)]


class LinearCentroid:
    """Exact raw-space nearest-centroid classifier, with no distance tensor."""
    def __init__(self,codec):
        assert not codec.info['standardize']
        self.weights=np.concatenate([2*codec.centers.T,-codec.norms[None,:]],axis=0)
        self.prototypes=codec.prototypes.copy()
    def apply(self,x):
        return self.prototypes[(feats(x)@self.weights[:-1]+self.weights[-1]).argmax(-1)]


def distances(f,c):return ((f[:,None,:]-c[None,:,:])**2).sum(-1)


def initialize(f,rng):
    centers=[f[int(rng.integers(len(f)))].copy()]
    for _ in range(7):
        d=distances(f,np.stack(centers)).min(-1);total=int(d.sum())
        index=int(np.searchsorted(np.cumsum(d),rng.integers(total),side='right')) if total else int(rng.integers(len(f)))
        centers.append(f[index].copy())
    return np.stack(centers)


def fit(x,algorithm,standardize,seed):
    codec=Cluster();f=feats(x)
    codec.mean=H.B.rdivs(f.sum(0),len(f)) if standardize else np.zeros(f.shape[1],np.int64)
    codec.scale=np.array([max(1,math.isqrt(int(v))) for v in ((f-codec.mean)**2).sum(0)//len(f)],np.int64) if standardize else np.full(f.shape[1],256,np.int64)
    f=codec.transform(x);rng=np.random.default_rng(seed);c=initialize(f,rng)
    if algorithm=='lloyd':
        for iteration in range(100):
            d=distances(f,c);y=d.argmin(-1)
            new=np.stack([H.B.rdivs(f[y==j].sum(0),int((y==j).sum())) if (y==j).any() else f[d.min(-1).argmax()] for j in range(8)])
            if np.array_equal(new,c):break
            c=new
    elif algorithm=='emeans':
        # Repo htm/core.py sum/count EMA, adapted from binary overlap to signed L2.
        # Fixed B=32, alpha=1/4, Q20 counts; no floating scaling-law setup.
        one=1<<20;count=np.full(8,4*one,np.int64);s=c*count[:,None]
        for iteration in range(24):
            for batch in np.array_split(rng.permutation(len(f)),len(f)//32):
                y=distances(f[batch],c).argmin(-1)
                n=np.bincount(y,minlength=8).astype(np.int64);sums=np.zeros_like(s)
                np.add.at(sums,y,f[batch])
                s=s-rshr(s,2)+rshr(sums*one,2)
                count=count-rshr(count,2)+rshr(n*one,2)
                c=H.B.rdivs(s,np.maximum(count[:,None],1))
    else:raise ValueError(algorithm)
    d=distances(f,c);y=d.argmin(-1)
    codec.centers=c;codec.norms=(c*c).sum(-1)
    codec.prototypes=np.stack([H.B.rdivs(x[y==j].sum(0),int((y==j).sum())) if (y==j).any() else x[d[:,j].argmin()] for j in range(8)])
    codec.info=dict(algorithm=algorithm,standardize=standardize,seed=seed,iterations=iteration+1,sse=int(d[np.arange(len(f)),y].sum()),occupied=len(np.unique(y)))
    return codec


def load(seed,path):
    tr=Trainer(seed)
    with np.load(path) as d:
        for n,st in tr.st.items():
            st.P[:]=d[n].reshape(st.P.shape)
            if n+'.e' in d:st.e[:]=d[n+'.e']
    tr.trace=False
    return tr


def fitting_states(tr):
    bits=np.array(list(itertools.product(range(2),repeat=3)),np.int64)
    noise=np.array([n for n in itertools.product(range(2),repeat=4) if sum(n)%2==0],np.int64)
    x=observations(np.repeat(bits,8,axis=0),np.tile(noise,(8,1)))
    _,f=execute(tr,x,np.full((12,len(x)),3,np.int64))
    return np.concatenate([h['x'] for h in f['heads'][:8]])


def validation():
    rows,x,_,_=evalset();noise=(rows[:,1,None]>>np.arange(4))&1
    mask=(noise.sum(-1)%2==0)&(rows[:,2]%2==0)
    rows,x=rows[mask],x[mask];bits=(rows[:,0,None]>>np.arange(3))&1
    q=np.full((12,len(rows)),3,np.int64)
    q[[2,5,8]]=np.array(list(itertools.permutations(range(3))))[rows[:,2]].T
    return x,q,targets(bits,q)


def score(tr,codec,x,q,target,interval):
    tr.codec=codec;tr.interval=interval;pred,_=execute(tr,x,q)
    return dict(complete=int((pred==target).all(0).sum()),examples=len(x),outputs_correct=int((pred==target).sum()),outputs=target.size)


def array_bytes(codec):
    return sum(v.nbytes for v in vars(codec).values() if isinstance(v,np.ndarray))


def benchmark(tr,codecs,x,q,seed):
    rng=np.random.default_rng(seed);result={name:dict(array_bytes=array_bytes(c),codec_ns={},peak_traced_bytes={},forward_ns=[]) for name,c in codecs.items()}
    for batch in (1,64,384):
        samples=x[:batch]
        for c in codecs.values():
            for _ in range(10):c.apply(samples)
        for name,c in codecs.items():
            tracemalloc.start();tracemalloc.reset_peak();out=c.apply(samples)
            result[name]['peak_traced_bytes'][str(batch)]=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            result[name]['codec_ns'][str(batch)]=[]
        for _ in range(11):
            for name in rng.permutation(list(codecs)):
                start=time.perf_counter_ns()
                for repeat in range(100):codecs[name].apply(samples)
                result[name]['codec_ns'][str(batch)].append((time.perf_counter_ns()-start)//100)
    for _ in range(7):
        for name in rng.permutation(list(codecs)):
            tr.codec=codecs[name];tr.interval=2
            start=time.perf_counter_ns();execute(tr,x,q)
            result[name]['forward_ns'].append(time.perf_counter_ns()-start)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=load(a.seed,a.checkpoint);before=state_hash(tr);trials=[];selected={};timings={}
    with integer_matmuls():
        states=fitting_states(tr);vx,vq,vt=validation()
        start=time.perf_counter_ns();ours=Behavioral(tr,states,a.seed);timings['behavior_fit_ns']=time.perf_counter_ns()-start
        for algorithm in ('lloyd','emeans'):
            for standardize in (False,True):
                candidates=[];start=time.perf_counter_ns()
                for restart in range(16):
                    c=fit(states,algorithm,standardize,23000+a.seed*100+restart)
                    v=score(tr,c,vx,vq,vt,2);row=dict(**c.info,validation=v)
                    trials.append(row);candidates.append((c,row))
                family=f'{algorithm}_{"scaled" if standardize else "raw"}'
                timings[family+'_search_ns']=time.perf_counter_ns()-start
                # Keep the purely unsupervised choice separate from task-validation tuning.
                selected[family+'_sse']=min(candidates,key=lambda z:z[1]['sse'])[0]
                selected[family+'_validation']=min(candidates,key=lambda z:(-z[1]['validation']['complete'],z[1]['sse']))[0]
        # No held-out evaluation took place before the choices above.
        rows,x,q,t=evalset();m=(((rows[:,1,None]>>np.arange(4))&1).sum(-1)%2==1)
        x,q,t=x[m],q[:,m],t[:,m]
        codecs={'behavior':ours,'original_centroids8':Centroids(states,8,a.seed),**selected}
        codecs.update({n+'_linear':LinearCentroid(selected[n]) for n in ('lloyd_raw_sse','emeans_raw_sse')})
        results={n:{str(i):score(tr,c,x,q,t,i) for i in (1,2,4)} for n,c in codecs.items()}
        # Benchmark winners chosen by validation, plus unsupervised winners and references.
        for n in ('lloyd_raw_sse','emeans_raw_sse'):
            np.testing.assert_array_equal(codecs[n].apply(states),codecs[n+'_linear'].apply(states))
            assert results[n]==results[n+'_linear']
        bench=benchmark(tr,codecs,x,q,a.seed)
        assert state_hash(tr)==before
        # Exact optimized distance identity, including deterministic tie handling.
        for c in selected.values():
            np.testing.assert_array_equal(c.choose(states),distances(c.transform(states),c.centers).argmin(-1))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    record=dict(seed=a.seed,results=results,trials=trials,selected={n:c.info for n,c in selected.items()},benchmark=bench,timings=timings,arithmetic='integer CPU',machine=platform.machine(),
        sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['triadic/cluster_reset_compare.py','triadic/delayed_query_reset.py','htm/core.py']},checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        protocol='16 kmeans++ restarts per family; raw or integer coordinate standardization; Lloyd or repo-derived sum/count EMA; SSE and validation choices separately frozen before odd-parity evaluation; validation even-parity, alternate read timing and 3 orders')
    a.out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({n:{i:r['complete'] for i,r in v.items()} for n,v in results.items()}),flush=True)

if __name__=='__main__':main()
