"""Offline staging/certification for genuine native actor phase captures.

The native Tern program supplies numeric readiness and authorization. This
module only freezes inputs and certifies saved controller wires/positions before
writing the agreed exact-N/K training arrays; it never simulates latent math.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT
from grow import core as G
from .actor_artifact import WireGraph,normalize


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1048576),b''):h.update(block)
    return h.hexdigest()


def decoder_profile(base):
    base=Path(base);ql=0;ri=1;ry=[0,0]
    for directory in (base.parent,base):
        if (directory/'qlevels.npy').exists():ql=int(np.load(directory/'qlevels.npy')[0])
        if (directory/'ropeint.npy').exists():ri=int(np.load(directory/'ropeint.npy')[0])
        if (directory/'rope.npy').exists():ry=np.load(directory/'rope.npy').tolist()
    cfg=G.load_cfg(str(base))
    return dict(trained_T0=int(ry[0] if ry[0]>0 else cfg.T),yarn_length=int(ry[1]),query_levels=ql,
                rope_int=ri,probability_bits=15,decoder_capacity=64,prefill_chunk=0,
                embedding_mode='auto packed trits when exact',KVQ=cfg.KVQ)


def stage(directory,base,latent):
    from tern.compiler import build
    directory,base,latent=map(Path,(directory,base,latent))
    rows=[json.loads(line) for line in (directory/'prefix_records.jsonl').read_text().splitlines()]
    cfg=G.load_cfg(str(base));lmeta=np.load(latent/'latent/meta.npy')
    if cfg.D!=768 or cfg.NL!=12 or lmeta[2]<2:raise ValueError('capture is pinned to full next6 D768/L12 and enabledK2 module')
    padding=set(np.load(base/'padding.npy').tolist())
    index=[];think=None
    for row in rows:
        prefix=directory/row['prefix_file'];tokens=np.load(prefix)
        if digest(prefix)!=row['prefix_sha256'] or tokens.shape!=(row['n'],):raise ValueError('staged prefix changed')
        if any(int(t) in padding or not 0<=t<cfg.V for t in tokens):raise ValueError('prefix vocabulary/padding mismatch')
        source=json.loads((Path(row['source_corpus'])/'meta.json').read_text())
        tid=source['layout']['v0']+7
        if think is not None and tid!=think:raise ValueError('mixed actor vocabularies')
        think=tid
        np.save(directory/f'capture_{row["record"]}.tokens.npy',tokens)
        index.append([row['record'],row['actor_id'],row['actor_epoch'],row['n'],row['k'],row['target_token_id'],think])
    np.save(directory/'capture_index.npy',np.array(index,np.int64))
    programs={'auth':f'import actor_latent_control as L\nlet a=args()\nL.export(L.build(2,{think},2,2,2,true),a[0])\n'}
    for k in (1,2):
        programs[f'actor_K{k}']='import actor_control as C\nfrom actor_control import Config\nlet a=args()\n'+f'let cfg=Config {{ actors:2,inbox:1,depth:2,context:64,work:4,calls:1,quantum:{k},turns:100 }}\nC.export(C.build(cfg),a[0])\n'
    for name,source in programs.items():
        path=directory/(name+'_wire');path.mkdir(exist_ok=True)
        program=path/'compile.tern';program.write_text(source)
        proc=subprocess.run([sys.executable,'-m','tern',str(program),str(path)],cwd=ROOT,
            env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,text=True,timeout=60)
        if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
        normalize(path,directory/(name+'.npy'))
    binary=directory/'actor_phase_capture'
    os.environ['TERN_PATH']=str(ROOT/'examples')
    program=ROOT/'examples/actor_phase_capture.tern'
    build(program.read_text(),binary,program)
    reference_program=ROOT/'examples/actor_phase_reference.tern'
    reference_binary=directory/'actor_phase_reference'
    build(reference_program.read_text(),reference_binary,reference_program)
    files=[reference_binary,directory/'capture_index.npy',directory/'prefix_records.jsonl',binary]
    files.extend(directory.glob('capture_*.tokens.npy'))
    files.extend(directory/name for name in ['auth.npy','actor_K1.npy','actor_K2.npy'])
    identity=dict(version=2,kind='native-actor-phase-capture-staging',base=str(base.resolve()),latent=str(latent.resolve()),
        D=cfg.D,layers=cfg.NL,V=cfg.V,records=len(rows),think_token=think,decoder_profile=decoder_profile(base),
        base_cfg_sha256=digest(base/'cfg.npy'),base_native_preparation_sha256=digest(base/'native_preparation.json'),
        latent_files={str(p.relative_to(latent)):digest(p) for p in sorted((latent/'latent').glob('*.npy'))},
        files={str(p.relative_to(directory)):digest(p) for p in files},program_sha256=digest(program),
        teacher_targets=True,learned_decisions=False,authorization_captured=False,
        numeric_module_status='two-update structural fixture, not held-out approved',
        execution_profile='native_capture_and_separate_readonly_reference',reference_program_sha256=digest(reference_program))
    (directory/'capture_staging.json').write_text(json.dumps(identity,indent=2)+'\n')
    return identity


def verify(directory):
    directory=Path(directory)
    staging=json.loads((directory/'capture_staging.json').read_text())
    if staging.get('version')!=2:raise ValueError('superseded capture decoder profile; requires source-faithful v2')
    for name,sha in staging['files'].items():
        if digest(directory/name)!=sha:raise ValueError('staged input/binary changed: '+name)
    execution=json.loads((directory/'capture_execution.json').read_text())
    if staging.get('execution_profile')!='native_capture_and_separate_readonly_reference':raise ValueError('requires isolated native/reference execution profile')
    if len(execution.get('runs',[]))!=2 or any(run['exit_code']!=0 for run in execution['runs']):raise ValueError('missing separate successful native/reference receipts')
    if execution['exit_code']!=0 or execution.get('teacher_targets') is not True or execution.get('learned_decisions') is not False:raise ValueError('no successful native teacher capture receipt')
    kernel_log=(directory/'capture.stderr.log').read_text()
    if 'gpu: kernel latent_kernels.capture' not in kernel_log or 'gpu: kernel hybrid_int_kernels.' not in kernel_log:raise ValueError('missing actual native GPU kernel evidence')
    rows=[json.loads(line) for line in (directory/'prefix_records.jsonl').read_text().splitlines()]
    profile=staging['decoder_profile']
    expected_profile=[profile[key] for key in ['trained_T0','yarn_length','query_levels','rope_int','probability_bits','decoder_capacity']]
    np.testing.assert_array_equal(np.load(directory/'capture_decoder_profile.npy'),expected_profile)
    auth=WireGraph(directory/'auth_wire');ns=len(auth.inputs)-12
    records=[]
    for row in rows:
        pre=directory/f'capture_{row["record"]}';n,k,actor,epoch=[row[key] for key in ['n','k','actor_id','actor_epoch']]
        ai=np.load(str(pre)+'.auth_inputs.npy');ao=np.load(str(pre)+'.auth_outputs.npy')
        if ai.shape!=(n+k+2,ns+12):raise ValueError('native authorization trace shape')
        state=np.zeros(ns,np.int64)
        for step,inputs in enumerate(ai):
            np.testing.assert_array_equal(inputs[:ns],state)
            output=auth.step(inputs);state=output[:ns]
            if step>=n+2:
                phase=step-(n+2)
                np.testing.assert_array_equal(output,ao[phase])
                if inputs[-2:].tolist()!=[1,n]:raise ValueError('no actual matching numeric readiness')
                if output[ns:ns+8].tolist()!=[1,actor,0,phase+1,phase+1,phase+1,n+phase+1,6]:raise ValueError('unauthorized phase control')
                if output[ns+9]!=0:raise ValueError('accepted THINK was committed')
        control=WireGraph(directory/f'actor_K{k}_wire');cn=len(control.inputs)-5
        state=np.zeros(cn,np.int64)
        tape=[[0,0,0,n-1 if actor==0 else 0,0],[2,0,0,n-1 if actor==1 else 1,0]]
        if actor==1:tape.append([10,0,0,0,0])
        tape.append([12,actor,0,n,0])
        for event in tape:state=control.step(np.r_[state,event])[:cn]
        co=np.load(str(pre)+'.actor_outputs.npy')
        for phase in range(k):
            output=control.step(np.r_[state,[18,actor,0,0,0]]);state=output[:cn]
            np.testing.assert_array_equal(output,co[phase])
        if state[1]!=1-actor or state[2]!=k:raise ValueError('rotation isolation was not exercised')
        if np.load(str(pre)+'.position.npy').tolist()!=[n,n,0,1-actor]:raise ValueError('numeric position/other actor changed')
        if np.load(str(pre)+'.identity.npy').tolist()!=[actor,epoch,n,0,0]:raise ValueError('SUBJECT identity mismatch')
        tokens=np.load(str(pre)+'.tokens.npy')
        if staging['think_token'] in tokens:raise ValueError('THINK encoded as committed phase input')
        initial=np.load(str(pre)+'.initial_z.npy');ledger=np.load(str(pre)+'.ledger.npy')
        hidden=np.load(str(pre)+'.hidden.npy');greedy=np.load(str(pre)+'.greedy.npy')
        reference=np.load(str(pre)+'.reference_hidden.npy')
        np.testing.assert_array_equal(hidden,reference,err_msg='source-profile incremental/full-prefix mismatch')
        other_files={}
        for before in sorted(directory.glob(pre.name+'.other_before.*.npy')):
            after=Path(str(before).replace('.other_before.','.other_after.'))
            np.testing.assert_array_equal(np.load(before),np.load(after),err_msg='other actor buffer changed: '+before.name)
            other_files[before.name]=digest(before);other_files[after.name]=digest(after)
        if len(other_files)!=2*(6+6*staging['layers']):raise ValueError('missing complete other actor numeric/KV buffers')
        if tokens.dtype!=np.int64 or initial.dtype!=np.int32 or ledger.dtype!=np.int32 or hidden.dtype!=np.int32 or greedy.dtype!=np.int64:raise ValueError('numeric capture dtype differs')
        if initial.shape!=(1,staging['D']) or ledger.shape!=(n,staging['D']) or hidden.shape!=(k+1,staging['D']) or greedy.shape!=(k+1,):raise ValueError('numeric data shapes')
        targets=np.full((1,k+1,n),-1,np.int64)
        targets[0,:k,-1]=staging['think_token'];targets[0,k,-1]=row['target_token_id']
        bucket=directory/Path(row['prefix_file']).parent
        # Initial eight records are unique within each split/N/K bucket. Refuse
        # accidental append-overwrite until a multi-record exporter is explicit.
        if sum(r['split']==row['split'] and r['n']==n and r['k']==k for r in rows)!=1:raise ValueError('bucket needs explicit multi-record packing')
        for name,array in [('tokens',tokens[None,:]),('targets',targets),('ledger',ledger[None,:,:]),('initial_z',initial)]:
            np.save(bucket/(name+'.npy'),array)
        cert=dict(row)
        cert.update(authorization_captured=True,numeric_readiness_source='native Dec/Lat device capture',
            subject_binding='snapshot before event18 rotation; independent private decoder/numeric context',
            decoder_profile=profile,source_profile_hidden_parity=True,full_other_buffer_parity=True,
            reference_hidden_sha256=digest(str(pre)+'.reference_hidden.npy'),other_buffer_sha256=other_files,
            controller_trace_sha256=digest(str(pre)+'.auth_outputs.npy'),readiness_trace_sha256=digest(str(pre)+'.auth_inputs.npy'),
            actor_work_trace_sha256=digest(str(pre)+'.actor_outputs.npy'),hidden_sha256=digest(str(pre)+'.hidden.npy'),
            greedy_tokens=greedy.tolist(),teacher_final_target=row['target_token_id'],
            K=k,N=n,S=1,D=staging['D'],files={name+'.npy':digest(bucket/(name+'.npy')) for name in ['tokens','targets','ledger','initial_z']})
        (bucket/'phase_metadata.jsonl').write_text(json.dumps(cert)+'\n')
        records.append(cert)
    manifest=dict(version=2,kind='native-authorized-actor-phase-dataset',records=len(records),
        staging_sha256=digest(directory/'capture_staging.json'),source_base=staging['base'],source_latent=staging['latent'],
        D=staging['D'],layers=staging['layers'],V=staging['V'],decoder_profile=profile,source_profile_hidden_parity=True,full_other_buffer_parity=True,teacher_targets=True,learned_decisions=False,
        numeric_module_status=staging['numeric_module_status'],authorization_captured=True,
        buckets=[dict(path=str((directory/Path(r['prefix_file']).parent).resolve()),split=r['split'],N=r['n'],K=r['k'],S=1,
                      metadata_sha256=digest(directory/Path(r['prefix_file']).parent/'phase_metadata.jsonl'),files=r['files']) for r in records])
    manifest['sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (directory/'phase_dataset.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for bucket in manifest['buckets']:
        bucket_profile=dict(version=2,kind='actor-authorized-phase-bucket',N=bucket['N'],K=bucket['K'],S=bucket['S'],D=staging['D'],
            split=bucket['split'],decoder_profile=profile,source_profile_hidden_parity=True,full_other_buffer_parity=True,authorization_captured=True,teacher_targets=True,learned_decisions=False,
            aggregate_manifest_sha256=manifest['sha256'],aggregate_file_sha256=digest(directory/'phase_dataset.json'),
            metadata_sha256=bucket['metadata_sha256'],files=bucket['files'])
        (Path(bucket['path'])/'phase_manifest.json').write_text(json.dumps(bucket_profile,indent=2)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('operation',choices=['stage','verify']);p.add_argument('directory');p.add_argument('base',nargs='?');p.add_argument('latent',nargs='?')
    a=p.parse_args();print(json.dumps(stage(a.directory,a.base,a.latent) if a.operation=='stage' else verify(a.directory),indent=2))

if __name__=='__main__':main()
