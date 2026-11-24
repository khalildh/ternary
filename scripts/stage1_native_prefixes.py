"""Process glue and independent byte checks for ALL native heldout prefixes."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from tern.compiler import build
from ternary.paths import ROOT
from tfs.native import file_sha256


def export(corpus,identity,out,*,gold_reference=None):
    corpus,out=map(Path,(corpus,out))
    if file_sha256(corpus/'manifest.json')!=identity or (corpus/'SEALED.sha256').read_text().strip()!=identity:
        raise ValueError('heldout corpus seal differs')
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    stage=corpus/'verified_records';source=ROOT/'examples/export_native_task_prefixes.tern'
    binary=out/'export_native_task_prefixes';build(source.read_text(),binary,source)
    process=subprocess.run([str(binary),str(stage),str(out),file_sha256(stage/'inventory.tsv')],
                           capture_output=True,text=True,timeout=20,
                           env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'})
    (out/'export.log').write_text(process.stdout+process.stderr)
    if process.returncode:raise RuntimeError(process.stdout+process.stderr)
    index=np.load(stage/'index.npy',mmap_mode='r')
    rows=[line.split('\t') for line in (corpus/'native_documents.tsv').read_text().splitlines()]
    starts={};offsets={0:0,1:0,2:0}
    for i,row in enumerate(rows):
        split=int(row[1]);starts[i]=offsets[split];offsets[split]+=int(row[2])
    checked={}
    for split,name in ((1,'valid'),(2,'test')):
        prefixes=np.load(out/(name+'.prefixes.npy'),mmap_mode='r')
        lengths=np.load(out/(name+'.lengths.npy'));record_indices=np.load(out/(name+'.record_indices.npy'))
        expected=np.flatnonzero(index[:,0]==split)
        np.testing.assert_array_equal(record_indices,expected)
        ids=np.memmap(corpus/(name+'.bin'),dtype='<u4',mode='r')
        for r,i in enumerate(record_indices):
            n=int(index[i,2])+4;start=starts[int(i)]
            if lengths[r]!=n:raise ValueError('native heldout prefix length differs')
            np.testing.assert_array_equal(prefixes[r,:n],ids[start:start+n])
            if np.any(prefixes[r,n:]):raise ValueError('nonzero prefix padding')
        checked[name]=dict(records=len(lengths),maximum_prefix=int(lengths.max()),
                           record_ids=[rows[int(i)][0] for i in record_indices])
    files={p.name:file_sha256(p) for p in sorted(out.iterdir())}
    result=dict(version=1,kind='all-native-heldout-prefixes',corpus_manifest_sha256=identity,
                source_sha256=file_sha256(source),native_binary_sha256=file_sha256(binary),files=files,splits=checked,
                selection='every VALID/TEST record in original native corpus order; no model-based selection',
                model_present=False,gpu_executed=False)
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    if gold_reference is not None:
        gold_reference=Path(gold_reference)
        gold={row['document_id']:row for row in map(json.loads,gold_reference.open())}
        hashes={}
        for name in ('valid','test'):
            rows=[gold[doc] for doc in checked[name]['record_ids']]
            if len(rows)!=checked[name]['records'] or any(row['split']!=name for row in rows):
                raise ValueError('reference metadata differs from all native prefix identities')
            target=out/(name+'.gold.json');target.write_text(json.dumps(rows,indent=2)+'\n')
            hashes[target.name]=file_sha256(target)
        (out/'gold_manifest.json').write_text(json.dumps(dict(corpus_manifest_sha256=identity,
            prefix_manifest_sha256=file_sha256(out/'manifest.json'),all_heldout_records_sha256=file_sha256(gold_reference),
            selection='all VALID/TEST exactly native prefix record-ID order; no model-based subset',files=hashes),indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','identity','out'):p.add_argument(name)
    p.add_argument('--gold-reference')
    a=p.parse_args();export(a.corpus,a.identity,a.out,gold_reference=a.gold_reference)
