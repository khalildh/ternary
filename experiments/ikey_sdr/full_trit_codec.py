"""Full residual-state sparse trits, with a stored norm and fixed shared mean."""
import numpy as np
from .sdr import unit
from .trits import pack_trits,unpack_trits


def compress_full(values,mean,encoder):
    """Encode every residual coordinate; return decoded values from packed data.

    The decoder sees only index/sign payloads, one float32 norm per row, and
    the shared mean/projection. No original activation dictionary is consulted.
    """
    values=np.asarray(values,dtype=np.float32)
    mean=np.asarray(mean,dtype=np.float32)
    centered=values-mean
    norms=np.linalg.norm(centered,axis=1).astype(np.float32)
    codes=encoder.encode(centered)
    payload,width,k=pack_trits(codes)
    decoded=decode_full(payload,norms,mean,encoder)
    metrics=dict(width=width,active=k,input_dimensions=values.shape[1],
        index_sign_bytes_per_vector=payload.shape[1],norm_bytes_per_vector=4,
        total_bytes_per_vector=payload.shape[1]+4,shared_mean_bytes=mean.nbytes,
        shared_projection_bytes=encoder.projection.nbytes,
        mean_centered_direction_cosine=float(np.mean(np.sum(unit(decoded-mean)*unit(centered),axis=1))),
        relative_l2=float(np.linalg.norm(decoded-values)/np.maximum(np.linalg.norm(values),1e-12)))
    return payload,norms,decoded,metrics


def decode_full(payload,norms,mean,encoder):
    indices,signs=unpack_trits(payload,encoder.bits,encoder.k)
    # Sum only active signed columns; avoid a dense code or original states.
    directions=np.empty((len(payload),encoder.width),np.float32)
    for i in range(len(payload)):
        directions[i]=encoder.projection[:,indices[i]]@signs[i].astype(np.float32)
    return np.asarray(mean,dtype=np.float32)+unit(directions)*np.asarray(norms,dtype=np.float32)[:,None]
