"""Check the strong SDR's sparse byte count and lossless packed-index matching."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .evaluate import load_spaces
from .sdr import Encoder,pack_active_indices,packed_index_overlap,overlap,ranking,unit
from .prepare import write_json


def run(out):
    _,_,mapped,concept=load_spaces(out)
    x=concept(mapped(np.load(out/'a_test.npy').astype(np.float32)))
    y=concept(np.load(out/'b_test.npy').astype(np.float32))
    enc=Encoder(bits=8192,k=160)
    a,b=enc.encode(x),enc.encode(y)
    start=time.perf_counter();pa,width,k=pack_active_indices(a);pb,_,_=pack_active_indices(b)
    packing=time.perf_counter()-start
    pb.tofile(out/'sdr8192_gallery.indices')
    write_json(out/'sdr8192_gallery.meta.json',dict(width=width,k=k,rows=len(pb),index_bits=13,bitorder='little',bytes_per_row=pb.shape[1]))
    reloaded=np.fromfile(out/'sdr8192_gallery.indices',dtype=np.uint8).reshape(pb.shape)
    assert np.array_equal(reloaded,pb)
    start=time.perf_counter();reference=overlap(a,b);bitset_seconds=time.perf_counter()-start
    start=time.perf_counter();sparse=packed_index_overlap(pa,reloaded,width,k);index_seconds=time.perf_counter()-start
    assert np.array_equal(reference,sparse),'packed storage changed overlap counts'
    f16=ranking(unit(x.astype(np.float16).astype(np.float32))@unit(y.astype(np.float16).astype(np.float32)).T)
    report=dict(bits=width,active=k,index_bits=13,index_payload_bytes_per_code=pb.shape[1],uint16_indices_bytes_per_code=2*k,
        dense_bitset_bytes_per_code=width//8,continuous_float32_bytes_per_code=128*4,continuous_float16_bytes_per_code=128*2,
        payload_fraction_of_float32=pb.shape[1]/512,serialized_gallery_bytes=(out/'sdr8192_gallery.indices').stat().st_size,
        shared_metadata_bytes=(out/'sdr8192_gallery.meta.json').stat().st_size,rows=len(pb),
        projection_dtype=str(enc.projection.dtype),projection_working_bytes=enc.projection.nbytes,
        overlap_counts_exact=True,comparisons=int(sparse.size),retrieval=ranking(sparse),float16_continuous_retrieval=f16,
        timing=dict(packing_both_tables_seconds=packing,dense_overlap_seconds=bitset_seconds,packed_index_overlap_seconds=index_seconds,
                    note='one CPU run, NumPy reference implementations; includes score matrices, not an optimized serving benchmark'))
    write_json(out/'storage.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
