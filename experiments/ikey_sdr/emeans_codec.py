"""Learned e-means prototype plus packed sparse-trit residual coding."""
import numpy as np
from .fit_emeans import assign_centroids
from .full_trit_codec import compress_full,decode_full
from .sdr import unit


def decode_emeans(indices,payload,norms,centroids,encoder):
    indices=np.asarray(indices)
    if indices.shape!=(len(payload),) or indices.dtype!=np.uint16 or np.any(indices>=len(centroids)):
        raise ValueError('one valid uint16 prototype index per code required')
    residual=decode_full(payload,norms,np.zeros(encoder.width,np.float32),encoder)
    return centroids[indices]+residual


def compress_emeans(values,centroids,encoder,reference_mean):
    if not 1<=len(centroids)<=65536:raise ValueError('codebook must fit uint16 indices')
    ids,_=assign_centroids(values,centroids);ids=ids.astype(np.uint16)
    residual=np.asarray(values,dtype=np.float32)-centroids[ids]
    payload,norms,decoded_residual,metrics=compress_full(residual,np.zeros(encoder.width,np.float32),encoder)
    decoded=centroids[ids]+decoded_residual
    metrics['residual_direction_cosine']=metrics.pop('mean_centered_direction_cosine')
    metrics.update(mean_centered_direction_cosine=float(np.mean(np.sum(unit(decoded-reference_mean)*unit(values-reference_mean),axis=1))),
        relative_l2=float(np.linalg.norm(decoded-values)/np.maximum(np.linalg.norm(values),1e-12)),
        shared_mean_bytes=0,shared_codebook_bytes=centroids.nbytes,centroid_index_bytes_per_vector=2,
        total_bytes_per_vector=metrics['total_bytes_per_vector']+2,used_centroids=int(len(np.unique(ids))))
    return ids,payload,norms,decoded,metrics
