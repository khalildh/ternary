"""Fit upstream Faiss e-means on native and optional mapped fitting states."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import time
import numpy as np


def assign_centroids(values,centroids):
    # Loading Faiss and the installed PyTorch together crashed on this Mac.
    # Keep Faiss in the separate fitting process below.
    x=np.ascontiguousarray(values,dtype=np.float32)
    c=np.ascontiguousarray(centroids,dtype=np.float32)
    ids=np.empty(len(x),np.int64);distances=np.empty(len(x),np.float32)
    cn=np.sum(c*c,axis=1)
    for start in range(0,len(x),256):
        v=x[start:start+256]
        scores=cn[None]-2*(v@c.T)
        chosen=scores.argmin(1)
        ids[start:start+len(v)]=chosen
        distances[start:start+len(v)]=np.sum((v-c[chosen])**2,axis=1)
    return ids,distances


def fit(out,joint=False):
    import faiss
    from faiss.contrib.e_means import NumpyEmeans,base
    faiss.omp_set_num_threads(4)
    if faiss.__version__!='1.16.0':raise RuntimeError('Use the pinned faiss-cpu 1.16.0 release')
    stem='emeans_joint' if joint else 'emeans'
    b=np.load(out/'b_b.npy',mmap_mode='r')[:100000]
    if joint:
        # Materialize only the final combined matrix, with bounded map scratch.
        x=np.empty((200000,b.shape[1]),np.float32);x[:100000]=b
        a=np.load(out/'a_a.npy',mmap_mode='r')[:100000]
        m=np.load(out/'alignment.npz');R=m['R'];ma=m['muA'];mb=m['muB'];scale=float(m['s'])
        for start in range(0,100000,2048):
            end=min(start+2048,100000)
            x[100000+start:100000+end]=mb+scale*(a[start:end].astype(np.float32)-ma)@R.T
        del a,m,R,ma,mb
    else:x=b.astype(np.float32)
    del b
    print('FIT INPUT',dict(rows=len(x),dimensions=x.shape[1],joint=joint,bytes=x.nbytes),flush=True)
    trainer=NumpyEmeans(x.shape[1],1024,nepochs=3,seed=41,verbose=True,capture_assignments=False)
    start=time.perf_counter();centroids,_=trainer.train(x)
    seconds=time.perf_counter()-start
    np.save(out/f'{stem}_centroids.npy',centroids)
    means=x.mean(0,dtype=np.float64).astype(np.float32)
    validation={}
    for name,values in [('fit_sample',x[::50]),('heldout',np.load(out/'b_test.npy').astype(np.float32))]:
        index=faiss.IndexFlatL2(centroids.shape[1]);index.add(centroids)
        distances,ids=index.search(np.ascontiguousarray(values),1);distances=distances[:,0];ids=ids[:,0]
        validation[name]=dict(rows=len(values),mean_squared_distance=float(distances.mean()),
            mean_baseline_squared_distance=float(np.sum((values-means)**2,axis=1).mean()),used_centroids=int(len(np.unique(ids))))
    files={}
    for obj in (NumpyEmeans,base):
        path=Path(inspect.getfile(obj));files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(algorithm='unmodified faiss.contrib.e_means.NumpyEmeans',faiss_version=faiss.__version__,
        release_commit='6ccfd5f9be2283ebc037564bb45c6ba63b71e96a',source_sha256=files,
        fit_file='b_b.npy + mapped(a_a.npy)' if joint else 'b_b.npy',fit_rows=[0,100000],
        training_rows=len(x),native_rows=100000,mapped_source_rows=100000 if joint else 0,dimensions=x.shape[1],centroids=1024,epochs=3,seed=41,
        fact_states_used_for_fitting=False,backend='Faiss CPU FP32',threads=4,seconds=seconds,
        recipe=trainer.recipe,splits=trainer.n_splits,validation=validation,codebook_bytes=centroids.nbytes,
        centroid_file_sha256=hashlib.sha256((out/f'{stem}_centroids.npy').read_bytes()).hexdigest())
    (out/f'{stem}_fit.json').write_text(json.dumps(result,indent=2,default=lambda v:v.item() if hasattr(v,'item') else v.tolist())+'\n')
    print('FIT COMPLETE',result,flush=True)


def validate_assignment(out,joint=False):
    """Run separately from model code; compare actual Faiss and NumPy labels."""
    import faiss
    from .evaluate import load_spaces
    faiss.omp_set_num_threads(4)
    stem='emeans_joint' if joint else 'emeans'
    c=np.load(out/f'{stem}_centroids.npy');index=faiss.IndexFlatL2(c.shape[1]);index.add(c)
    _,_,mapped,_=load_spaces(out);report={}
    cases=[('heldout',np.load(out/'b_test.npy').astype(np.float32)),
           ('native_facts',np.load(out/'b_facts.npy').astype(np.float32)),
           ('mapped_facts',mapped(np.load(out/'a_facts.npy').astype(np.float32)))]
    for name,x in cases:
        d,ids=index.search(np.ascontiguousarray(x),1);got,dist=assign_centroids(x,c)
        assert np.array_equal(got,ids[:,0]),name
        report[name]=dict(n=len(x),indices_exact=True,max_distance_difference=float(np.max(np.abs(dist-d[:,0]))))
    (out/f'{stem}_assignment_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--validate-assignment',action='store_true')
    p.add_argument('--joint',action='store_true')
    args=p.parse_args()
    (validate_assignment if args.validate_assignment else fit)(args.out,args.joint)
