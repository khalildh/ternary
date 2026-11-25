"""CPU-only benchmark of real frozen component artifacts; not policy evidence."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tfs import calc
from tfs.native import file_sha256
from tfs.native_verify import Circuit,sparse
from tfs.session2 import layouts,verify_bundle
from stage1_fs_conformance import Reference


class Filesystem(Reference):
    def __init__(self,profile):
        super().__init__(profile);self.inputs=[];self.outputs=[]

    def physical(self,token):
        super().physical(token)
        permission=int(self.lay.is_special(token))
        self.inputs.append([token,permission]);self.outputs.append(self.next)


def check_component(bundle,name,rows,expected,out):
    metadata=json.loads((bundle/'manifest.json').read_text())
    names=metadata['components'];files=(bundle/'component_files.txt').read_text().split()
    relative=files[names.index(name)];path=bundle/relative
    started=time.monotonic()
    net=Circuit(path,expected_sha256=metadata['artifacts'][relative],code_bits=metadata['code_bits'],max_work_bytes=400*1024**2)
    loaded=time.monotonic();rows=np.array(rows,np.int64)
    fields=net.evaluate(rows,output_indices=range(net.nb+2))
    computed=time.monotonic()
    want=np.array([-1 if token is None else token for token in expected],np.int64)
    fire=fields[:,net.nb];nf=fields[:,net.nb+1];code=fields[:,:net.nb]
    np.testing.assert_array_equal(fire,(want>=0).astype(np.int64))
    np.testing.assert_array_equal(nf,net.nb*(1-fire))
    assert np.all(code[fire==0]==0) and np.all(np.abs(code[fire==1])==1)
    decoded=(code>0)@(1<<np.arange(net.nb))
    np.testing.assert_array_equal(decoded[fire==1],want[fire==1])
    np.save(out/(name+'.inputs.npy'),rows);np.save(out/(name+'.expected.npy'),want)
    np.save(out/(name+'.fields.npy'),fields)
    result=dict(component=name,positions=len(rows),core_fields_checked=len(rows)*(net.nb+2),
                input_sha256=file_sha256(out/(name+'.inputs.npy')),expected_sha256=file_sha256(out/(name+'.expected.npy')),
                fields_sha256=file_sha256(out/(name+'.fields.npy')),artifact_sha256=metadata['artifacts'][relative],
                load_seconds=loaded-started,compute_seconds=computed-loaded,seconds=time.monotonic()-started,
                positions_per_compute_second=len(rows)/max(computed-loaded,1e-9),raw_code_fire_silence_exact=True,
                private_extra_outputs_checked=False)
    del net,fields;gc.collect()
    return result


def benchmark(step,bundle,identity,reference,out):
    step,bundle,reference,out=map(Path,(step,bundle,reference,out))
    verify_bundle(bundle,identity)
    out.mkdir(parents=True,exist_ok=False)
    tools=layouts(json.loads((step/'tools.json').read_text()))
    fs=Filesystem(bundle/'canonical_fs');csp=calc.Spec(tools.get('calc').lay)
    calc_rows=[];calc_next=[]
    fs.feed(0);calc_rows.append([0,1]);calc_next.append(csp.feed(0))
    # This is an already independently specified conformance tape, not model
    # output used to invent its own expected histories. The benchmark certifies
    # component math on these histories, not fresh global routing/control replay.
    known=np.load(reference/'expected.npy')
    for row in known[1:]:
        token,role,outer=map(int,row[:3]);owner=int(row[18])
        if owner==0:
            ticket=int(row[8]) if row[6]==0 else fs.ticket
            fs.feed(token,role if outer else 3,ticket)
        elif owner==1 and outer:
            calc_rows.append([token,1]);calc_next.append(csp.feed(token))
    probes=[('calc',calc_rows,calc_next),('fs',fs.inputs,fs.outputs)]
    sha=tools.get('sha');sp=sha.spec();sha_rows=[];sha_next=[]
    for token in [0,*sha.lay.call(b'abc')]:
        sha_rows.append([token,1]);sha_next.append(sp.feed(token))
    while sha_next[-1] is not None:
        if len(sha_rows)>=1024:raise ValueError('SHA probe exceeds pinned private history')
        token=sha_next[-1];sha_rows.append([token,1]);sha_next.append(sp.feed(token))
    tokens=[row[0] for row in sha_rows];at=tokens.index(sha.lay.ANS)
    digest=bytes(sha.lay.byte(token) for token in tokens[at+1:at+33])
    assert digest==hashlib.sha256(b'abc').digest()
    probes.append(('sha',sha_rows,sha_next))
    result=dict(status='incomplete',backend='offline exact normalized int64 artifact reference',
                optional_sparse_acceleration=sparse is not None,model_present=False,gpu_executed=False,
                bundle_manifest_sha256=identity,
                scope='individual compiled component math on independently specified histories; no new composite/source-routing or policy claim',
                probes=[])
    for name,rows,expected in probes:
        item=check_component(bundle,name,rows,expected,out);result['probes'].append(item)
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(item),flush=True)
    result['status']='passed';(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('step','bundle','identity','reference','out'):parser.add_argument(name)
    a=parser.parse_args();benchmark(a.step,a.bundle,a.identity,a.reference,a.out)


if __name__=='__main__':main()
