"""Adapted from iKey (Yujia Zheng, MIT; see IKEY_LICENSE.txt).

Memory-bounded equivalent of iKey's float64 covariance/whitener.

The formula, eigenvectors, precision and ICA implementation are unchanged.
Only the covariance reduction is chunked to avoid two full n-by-d float64 copies.
"""
import numpy as np


def fit_whitener(x,k,chunk=2048):
    import torch
    from types import SimpleNamespace
    n,d=x.shape
    print(f'Whitening {n} x {d}, chunk={chunk}',flush=True)
    mean=torch.zeros(d,dtype=torch.float64)
    for c in range(0,n,chunk): mean+=torch.as_tensor(np.asarray(x[c:c+chunk]),dtype=torch.float64).sum(0)
    mean/=n
    cov=torch.zeros((d,d),dtype=torch.float64)
    for c in range(0,n,chunk):
        y=torch.as_tensor(np.asarray(x[c:c+chunk]),dtype=torch.float64)-mean
        cov.addmm_(y.T,y)
    lam,v=torch.linalg.eigh(cov/(n-1))
    lam,v=lam.flip(0).clamp_min(1e-12)[:k],v.flip(1)[:,:k]
    return SimpleNamespace(mean=mean.numpy().astype(np.float32),weights=(v/lam.sqrt()).numpy().astype(np.float32))


def mutual_pairs(za,zb,step=512):
    """Same exhaustive squared-distance argmins as iKey; smaller GPU tiles."""
    import torch
    sq=(zb*zb).sum(1)
    nearest=torch.empty(len(za),dtype=torch.long,device=za.device)
    col_v=torch.full((len(zb),),float('inf'),device=za.device)
    col_i=torch.zeros(len(zb),dtype=torch.long,device=za.device)
    for c in range(0,len(za),step):
        dist=sq[None]-2*za[c:c+step]@zb.T+(za[c:c+step]**2).sum(1)[:,None]
        nearest[c:c+step]=dist.argmin(1)
        v,i=dist.min(0);up=v<col_v
        col_v[up],col_i[up]=v[up],i[up]+c
    i=torch.arange(len(za),device=za.device)
    keep=col_i[nearest]==i
    return i[keep],nearest[keep]
