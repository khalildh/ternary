"""CPU staging only; schedule the full dependency hash/export/native compile.

Python handles existing artifact formats and process compilation/fixtures. The
runtime never imports this generator; decisions execute in Tern trit graphs.
"""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from tern.compiler import build
from ternary.paths import BUILD, ROOT
from tfs import tools
from tfs.native import file_sha256
from tfs.skill_retirement import prepare


def stage(out):
    out=Path(out)
    if out.exists():raise ValueError('preserve prior staging/evidence; choose a fresh directory')
    bundle=BUILD/'stage1/local_native_v3_runtime'
    calls=BUILD/'stage1/local_native_prepared_v2/step_00224/native_calls'
    baseline=BUILD/'stage1/local_native_v3_conformance'
    identity='7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76'
    assert file_sha256(bundle/'manifest.json')==identity
    old=json.loads((baseline/'manifest.json').read_text())
    assert old['bundle_manifest_sha256']==identity and old['positions']==93
    out.mkdir(parents=True)
    extension=out/'extension'
    call_identity=file_sha256(calls/'manifest.json')
    manifest=prepare(bundle,identity,calls,call_identity,extension)
    for name in ('tape','expected','expected_records'):
        src=baseline/(name+'.npy')
        assert file_sha256(src)==old[name+'_sha256']
        shutil.copyfile(src,out/('baseline-'+name+'.npy'))
    fs_profile=bundle/'canonical_fs'
    fsmeta=json.loads((fs_profile/'manifest.json').read_text())
    byte_ids=np.load(fs_profile/'codec/byte_token_ids.npy')
    fs=tools.FsLayout(fsmeta['token_lo'],18,path_slots=64)
    toolmeta=json.loads((Path(json.loads((bundle/'manifest.json').read_text())['source_checkpoint'])/'tools.json').read_text())
    calcrow=next(row for row in toolmeta['tools'] if row['kind']=='calc')
    calc=tools.CalcTool(calcrow['lo'],manifest['vocabulary']).lay
    def b(text):return [int(byte_ids[x]) for x in text.encode()]
    prefix=[[token,0,1] for token in [0,fs.WRITE,*b('seed'),fs.TEXT,*b('persist'),fs.END]]
    prefix += [[-1,-1,1],[fs.WRITE,0,1],[int(byte_ids[195]),0,1]]
    continuation=[[token,0,1] for token in [calc.CALC,calc.own[1],calc.own[2],calc.ADD,calc.own[3],calc.own[4],calc.EQ]]
    continuation += [[-1,-1,1]]*3+[[fs.WRITE,0,1],[0,0,1]]
    np.save(out/'adverse-prefix.npy',np.array(prefix,np.int64))
    np.save(out/'adverse-continuation.npy',np.array(continuation,np.int64))
    os.environ['TERN_PATH']=str(ROOT/'examples')
    source=ROOT/'examples/skill_retirement_probe.tern'
    build(source.read_text(),out/'skill_retirement_probe',source)
    for mode in ('baseline','adverse'):(out/mode).mkdir()
    files={str(f.relative_to(out)):file_sha256(f) for f in sorted(out.rglob('*'))
           if f.is_file() and (f.suffix in ('.npy','.json','.tern') or f.name=='skill_retirement_probe')}
    commands=[]
    for mode in (0,1):
        commands.append([str(out/'skill_retirement_probe'),str(bundle),str(calls),str(extension),str(mode),
                         str(out/('baseline-tape.npy' if mode==0 else 'adverse-prefix.npy')),
                         str(out/'adverse-continuation.npy'),str(out/('baseline' if mode==0 else 'adverse'))])
    result=dict(version=1,scope='supplied native component retirement; no LM, training, learned actor decisions or CALL promotion',
                bundle=str(bundle),bundle_sha256=identity,calls=str(calls),calls_sha256=call_identity,
                extension_sha256=file_sha256(extension/'manifest.json'),files=files,commands=commands,
                source_sha256=file_sha256(source),vocabulary=179334,components=23,
                positive_skills=['calc','FS64'],available=manifest['available'],
                baseline=dict(rows=93,independent_expected_sha256=old['expected_sha256']),
                adverse=dict(prefix_rows=len(prefix),continuation_rows=len(continuation),
                             cancellation='actual ledger closes original actor live ticket before Q reset',
                             retired_cap=0,protected_history='committed seed file plus incomplete UTF8 path',
                             generated_opener='sampler deny bit; no language model sampling in this fixture'),
                bounds=dict(seconds=90,group_rss_bytes=6*1024**3,free_percent_strictly_above=25,
                            expected_shared_immutable_bytes=1896873816,expected_two_private_cache_bytes=596106560))
    (out/'staging.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=Path(sys.argv[1]) if len(sys.argv)>1 else BUILD/'stage1/common_retirement_v1'
    result=stage(p)
    print(json.dumps(dict(directory=str(p),staging_sha256=file_sha256(p/'staging.json'),commands=result['commands']),indent=2))
