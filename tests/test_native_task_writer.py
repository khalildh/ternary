"""Tiny native assembly/mask/split fixtures; not model or artifact evidence."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT


def stage_fixture(tmp_path,*,bad_target=False,overlap=False):
    stage=tmp_path/'stage';stage.mkdir()
    doc=[0,2,50,51,4,3,600,88,70,4]
    canon=doc[1:]+[0]
    identity=hashlib.sha256(np.asarray(canon,dtype='<u4').tobytes()).hexdigest()
    body=[[600,0,1,0 if bad_target else 1],[88,1,1,0],[70,0,1,1],[4,0,1,1]]
    arrays={'config':[1,179334,2,3,4,178363],'index':[[0,0,2,0,4]],'questions':[50,51],
            'body':body,'phrases':[[650]],'lengths':[1]}
    lines=[identity+'\t'+'a'*64+'\t'+'b'*64+'\t'+'c'*64+'\t-\targument\t-']
    if overlap:
        doc2=[0,2,52,53,4,3,600,88,70,4]
        hash2=hashlib.sha256(np.asarray(doc2[1:]+[0],dtype='<u4').tobytes()).hexdigest()
        arrays['questions']+=[52,53];arrays['index'].append([1,2,2,4,4]);arrays['body']+=body
        lines.append(hash2+'\t'+'a'*64+'\t'+'d'*64+'\t'+'c'*64+'\t-\targument\t-')
    for name,value in arrays.items():np.save(stage/(name+'.npy'),np.array(value,np.int64))
    (stage/'plan.json').write_text(json.dumps(dict(unit_fixture=True)))
    (stage/'lineage.tsv').write_text('\n'.join(lines)+'\n')
    for name in ('excluded.txt','dags.tsv','bodies.tsv','legacy_families.txt','legacy_leaves.txt'):(stage/name).write_text('')
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    (stage/'inventory.tsv').write_text(''.join(p.name+'\t'+sha(p)+'\n' for p in sorted(stage.iterdir())))
    out=tmp_path/'out'
    command=[sys.executable,'-m','tern',str(ROOT/'examples/build_native_task_corpus.tern'),str(stage),str(out),
             sha(stage/'plan.json'),sha(stage/'inventory.tsv')]
    process=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=15,
                           env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'})
    return process,out,doc


def test_native_writer_assembles_shared_frame_derives_source_masks_and_emits_uint32(tmp_path):
    process,out,doc=stage_fixture(tmp_path)
    assert process.returncode==0,process.stdout+process.stderr
    assert np.fromfile(out/'train.bin',dtype='<u4').tolist()==doc
    assert np.fromfile(out/'train.mask.bin',dtype=np.uint8).tolist()==[0]*6+[1,0,1,1]
    receipt=json.loads((out/'native_writer.json').read_text())
    assert receipt['accepted']==1 and receipt['rejected']==0 and receipt['supervised_targets']==3


@pytest.mark.parametrize('bad_target,overlap',[(True,False),(False,True)])
def test_native_writer_refuses_unreachable_targets_and_cross_split_composed_leaves(tmp_path,bad_target,overlap):
    process,_,_=stage_fixture(tmp_path,bad_target=bad_target,overlap=overlap)
    assert process.returncode!=0
    assert ('unreachable supervised target' if bad_target else 'acceptance divergence') in process.stdout+process.stderr
