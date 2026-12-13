"""Use the public iKey implementation, pinned by the run manifest."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--stage',choices=['align','axes'],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.upstream))
    if a.stage=='align':
        for which in ('a','b'):
            if not (a.out/f'{which}_extraction_validation.json').exists():
                subprocess.run([sys.executable,'-u','-m','experiments.ikey_sdr.validate','--out',str(a.out),'--model',which],check=True)
    if a.stage=='align' and not (a.out/'a_pytorch_comparison.json').exists():
        subprocess.run([sys.executable,'-u','-m','experiments.ikey_sdr.validate_torch','--out',str(a.out),'--upstream',str(a.upstream)],check=True)
    import torch
    torch.set_num_threads(6)
    import identifiable_key.axes as axes
    from .bounded import fit_whitener as bounded_whitener
    axes.fit_whitener=bounded_whitener
    from identifiable_key import refine as rf
    # Inputs are saved as float16 already. Storage remains lossless relative to
    # those arrays; upstream chunks convert to float32 before arithmetic.
    rf.STORE=torch.float16
    rf.CHUNK=4096
    from .bounded import mutual_pairs
    rf._mutual_pairs=mutual_pairs
    original_find_axes=axes.find_axes
    def logged_axes(x,w,seed):
        print(f'ICA start: shape={x.shape}, seed={seed}',flush=True)
        result=original_find_axes(x,w,seed)
        print(f'ICA complete: seed={seed}',flush=True)
        return result
    axes.find_axes=logged_axes
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.4)
    start=time.time()
    if a.stage=='align':
        from identifiable_key import align
        result=align(a.out/'a_a.npy',a.out/'b_b.npy',n_fit=100000,seeds=(20,))
        # Preserve float32: upstream save() quantizes R to float16.
        np.savez(a.out/'alignment.npz',R=result.R,muA=result.centre_a,muB=result.centre_b,s=result.scale,score=result.score)
        info=dict(score=result.score,trusted=result.trusted,**result.info)
    else:
        from identifiable_key.axes import fit_whitener,find_axes
        x=np.load(a.out/'b_b.npy',mmap_mode='r')[:100000].astype(np.float32)
        print('Fitting 128-dimensional whitener',flush=True)
        w=fit_whitener(x,128)
        print('Fitting iKey ICA directions',flush=True)
        ax=find_axes(x,w,20)
        W=w.weights@ax.rotation.T
        np.savez(a.out/'axes.npz',mean=w.mean,W=W,inverse=np.linalg.pinv(W),rotation=ax.rotation,whitener=w.weights)
        info=dict(seed=20,n_fit=len(x),dimensions=128)
    info.update(ica_seeds=[20],covariance='chunked float64, same formula',cloud_storage='float16 (same as source arrays)',comparison_tile=512,state_chunk=4096,seconds=time.time()-start,upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.upstream,text=True).strip())
    (a.out/f'{a.stage}_manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)

if __name__=='__main__': main()
