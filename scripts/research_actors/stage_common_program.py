"""Lease-only artifact/fixture preparation; no runtime JSON or semantic router.

Python is used for existing tokenizer/artifact exporters, independent test
expectations, and process compilation. The native probe imports only Tern.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from tern.compiler import build
from tern.modules import Linker
from tern.parser import parse
from ternary.paths import BUILD, ROOT
from tfs.actor_common_program import prepare
from tfs.actor_common_profile import definitions
from tfs.actor_stage1 import ERROR_NAMES
from tfs.native import file_sha256


def fixtures(directory, tokenizer, actor_lo):
    directory=Path(directory)
    raw=json.loads(Path(tokenizer).read_text());raw['added_tokens']=[]
    ordinary=Tokenizer.from_str(json.dumps(raw))
    encode=lambda text: ordinary.encode(text,add_special_tokens=False).ids
    dot=encode('.')
    assert len(dot)==1
    records=definitions();byname={row['name']:row for row in records}
    def call(name,arguments,body=None,error=0,alias=False):
        obj=dict(tool=byname[name]['id'] if alias else name,arguments=arguments)
        return dict(object=obj,body=body,error=error)
    path='é"\\\x00'
    body='A\x00é<|act_spawn|><|calc|><|fs_write|><|fs_end|>'
    cases={
        'fs':[
            call('fs.write',dict(path=path,text=body),'new:0'),
            call('fs.read',dict(path=path),body,alias=True),
            call('fs.list',{},json.dumps([dict(index=0,path=path)],ensure_ascii=False,separators=(',',':'))),
            call('fs.delete',dict(path=path),'deleted:0')],
        'empty_calc':[
            call('fs.write',dict(path='empty',text=''),'new:0'),
            call('fs.read',dict(path='empty'),''),
            call('fs.read',dict(path='absent'),error=128),
            call('calc',dict(a=12,op='add',b=34),'46')],
        'denied':[
            dict(object=dict(tool='missing',arguments={}),error=120),
            call('fs.read',dict(path=7),error=121),
            call('calc',dict(a=2147483647,op='add',b=1),error=124),
            dict(fields=['calc',json.dumps(dict(a=1,op='add',b=2),separators=(',',':'))],error=132)],
        'history':[
            call('fs.write',dict(path='first',text='x'*512),'new:0'),
            call('fs.write',dict(path='second',text='y'*512),error=130),
            call('fs.read',dict(path='first'),error=122),
            call('calc',dict(a=12,op='add',b=34),'46')],
    }
    result={}
    for name,rows in cases.items():
        folder=directory/name;folder.mkdir(parents=True)
        tokens=[actor_lo+3,*dot,actor_lo+9]  # actual actor framing creates live peer1
        for row in rows:
            tokens.append(actor_lo+1)
            fields=row.get('fields')
            if fields is None:
                tokens.extend(encode(json.dumps(row['object'],ensure_ascii=False,separators=(',',':'))))
            else:
                tokens.extend(encode(fields[0]));tokens.append(actor_lo+2);tokens.extend(encode(fields[1]))
            tokens.append(actor_lo+9)
            error=row['error']
            row['expected_reply_body']=ERROR_NAMES[error] if error else row['body']
            row['expected_frame']=actor_lo+(11 if error else 10)
        np.save(folder/'prompt.npy',np.array(dot,np.int64))
        np.save(folder/'root_tokens.npy',np.array(tokens,np.int64))
        np.save(folder/'config.npy',np.array([dot[0],len(rows),4096],np.int64))
        (folder/'expected.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
        result[name]=dict(directory=str(folder.resolve()),root_tokens=len(tokens),logical_attempts=len(rows))
    return result


def stage(out):
    out=Path(out)
    if out.exists():raise ValueError('preserve existing staging; use a fresh directory')
    bundle=BUILD/'stage1/local_native_v3_runtime'
    calls=BUILD/'stage1/local_native_prepared_v2/step_00224/native_calls'
    retirement=BUILD/'stage1/common_retirement_v1/extension'
    bundle_sha='7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76'
    calls_sha='400716e3bbaf7360c24761a13f1165e3412d747c6dc32d67725204e1589501ea'
    retirement_sha='69a17dbfe55a089e61d6ede991d2019dc7dc2f530ee5f6f9923775632a1ee2e3'
    out.mkdir(parents=True)
    manifest=prepare(bundle,bundle_sha,calls,calls_sha,retirement,retirement_sha,out/'program')
    step=Path(json.loads((bundle/'manifest.json').read_text())['source_checkpoint'])
    cases=fixtures(out/'inputs',step/'tokenizer.json',int(np.load(out/'program/config.npy')[10]))
    os.environ['TERN_PATH']=str(ROOT/'examples')
    source=ROOT/'examples/actor_common_program_probe.tern'
    build(source.read_text(),out/'actor_common_program_probe',source)
    linker=Linker();linker.link(parse(source.read_text(),str(source)),source)
    sources=set(linker.modules)
    sources.update(ROOT/name for name in ('scripts/run_stage1_mixed_pilot_guard.py','scripts/local_native_archive_guard.py',
        'scripts/research_actors/run_common_program_guard.py','scripts/research_actors/execute_common_program.py',
        'scripts/research_actors/verify_common_program.py','scripts/research_actors/verify_common_retirement.py'))
    for folder in ('tern','tc'):
        sources.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.c','.m','.h','.tern','.metal'))
    sources.update(Path(module.__file__).resolve() for module in list(sys.modules.values())
                   if getattr(module,'__file__',None) and Path(module.__file__).resolve().is_relative_to(ROOT))
    source_receipt={str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(sources)}
    (out/'source_receipt.json').write_text(json.dumps(source_receipt,indent=2)+'\n')
    commands={}
    for name,case in cases.items():
        commands[name]=[str(out/'actor_common_program_probe'),str(out/'program'),str(bundle),str(calls),
                        str(retirement),case['directory'],str(out/name)]
    files={str(p.relative_to(out)):file_sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
    info=dict(version=1,scope='teacher-supplied COMPONENT common pipeline; no LM/KV/latent/learning or serving promotion',
              program_sha256=file_sha256(out/'program/manifest.json'),bundle=str(bundle),bundle_sha256=bundle_sha,
              calls=str(calls),calls_sha256=calls_sha,retirement=str(retirement),retirement_sha256=retirement_sha,
              vocabulary=manifest['vocabulary'],native_available=manifest['native_available'],
              git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              common_capabilities=[0,1],positive_skills=['FS64','calc'],cases=cases,commands=commands,files=files,
              source_sha256=file_sha256(source),default_cases=['fs','empty_calc','denied'],
              bounds=dict(seconds=90,group_rss_bytes=6*1024**3,free_percent_strictly_above=25),
              evidence='captured ABI3 original subjects; full typed graph transitions; original TOOLWAIT result; OTHER private arrays; exact replies')
    (out/'staging.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


if __name__=='__main__':
    target=Path(sys.argv[1])
    info=stage(target)
    print(json.dumps(dict(directory=str(target),staging_sha256=file_sha256(target/'staging.json'),commands=info['commands']),indent=2))
