"""Bounded orchestration of native alignment/control experiments; no model math.

Requires an already granted exclusive GPU lease. Separate processes cap lifetime
and retain exact 64-update checkpoints. Original M5c files are read-only inputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from native_qualification_guard import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['scale', 'mapping', 'language', 'skills', 'score', 'workflow'])
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lease', required=True)
    p.add_argument('--initial', type=Path)
    p.add_argument('--mode', choices=['learned', 'fixed', 'no-trunk'], default='learned')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--updates', type=int, default=128)
    p.add_argument('--block-size', type=int, default=64)
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--package', type=Path)
    p.add_argument('--data', type=Path, help='Training, scoring or workflow DATA override')
    p.add_argument('--replay-data',type=Path,help='Explicit language replay corpus for skills')
    p.add_argument('--replay-period',type=int,choices=[2,4,8],default=4)
    p.add_argument('--cases', type=int, default=31)
    p.add_argument('--event-budget', type=int, default=256)
    p.add_argument('--baseline-candidate', type=Path, help='Compare two ordinary M5c checkpoints instead of H-Net')
    p.add_argument('--baseline-workflow-binary', default='tryte_hnet_baseline_workflow_partial',
                   choices=['tryte_hnet_baseline_workflow_partial','tryte_hnet_baseline_workflow'])
    a = p.parse_args()
    if not 1 <= a.seconds <= 1800 or not 1 <= a.updates <= 1024 or a.offset < 0 or not 1 <= a.block_size <= 64:
        p.error('bounded seconds/updates/offset required')
    if a.phase in ['skills', 'score'] and a.initial is None:
        p.error('--initial required')
    if a.phase=='workflow' and (a.initial is None)==(a.baseline_candidate is None):
        p.error('workflow requires exactly one of --initial or --baseline-candidate')
    if not 1<=a.cases<=32 or not 1<=a.event_budget<=512:
        p.error('workflow cases/event budget out of bounds')
    if a.phase == 'workflow' and a.package is None:
        p.error('--package required')
    a.out.mkdir(parents=True, exist_ok=False)
    a.out = a.out.resolve()
    env = {**os.environ, 'TERN_DEVICE':'gpu', 'TERN_NO_GPU':'0', 'TERN_THREADS':'4',
           'TERN_GC_MAX_MB':'256', 'TERN_GC_STATS':'1',
           'TERN_METAL_HEAP_WINDOW_MB':'16', 'TERN_METAL_HEAP_TRACE':'1', 'TERN_LINE_BUFFERED':'1', 'OMP_NUM_THREADS':'4',
           'VECLIB_MAXIMUM_THREADS':'4', 'TERN_TRYTE_VERIFY_RETRY':'1'}
    env['TERN_TRYTE_REPLAY_PERIOD']=str(a.replay_period)
    started = time.monotonic()
    manifest = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                    sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted((ROOT/'examples').rglob('*.tern'))}, binaries={},stages=[])
    manifest['runtime_sources']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted((ROOT/'tern').glob('rt*')) if path.is_file()}
    manifest['execution_environment']={k:v for k,v in env.items() if k.startswith('TERN_') or k in ['OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']}
    def pin_directory(path):
        path=Path(path).resolve()
        return dict(path=str(path),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(path.iterdir()) if p.is_file() and p.suffix in ('.npy','.json','.txt')})
    manifest['explicit_inputs']={name:pin_directory(path) for name,path in [('data',a.data),('replay',a.replay_data),('initial',a.initial)] if path}
    def persist():
        (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def stage(name,binary,arguments,cap=120,base=None):
        remaining=int(a.seconds-(time.monotonic()-started))
        if remaining < 1:raise RuntimeError('Lease budget exhausted; completed checkpoints retained')
        output=a.out/name
        executable=ROOT/'build'/binary
        manifest['binaries'][binary]=hashlib.sha256(executable.read_bytes()).hexdigest()
        command=['/usr/bin/time','-l',str(executable),str(base or a.base),*map(str,arguments(output))]
        persist()
        rc=run(command,a.out/(name+'-guard'),seconds=min(cap,remaining),rss_mib=4096,
               environment=env,lease=a.lease)
        manifest['stages'].append(dict(name=name,returncode=rc,output=str(output)))
        persist()
        if rc:raise RuntimeError(f'{name} failed; inspect numerical/memory evidence before continuing')
        return output
    train=ROOT/'runs/language-train-v3'
    valid=ROOT/'runs/language-valid-v2'
    graph=ROOT/'runs/graph-train-v2'
    graph_valid=ROOT/'runs/graph-valid-v2'
    if a.phase=='mapping':
        import numpy as np
        from summarize_metal_windows import summarize
        outputs={}
        for stride in ['256','16']:
            env['TERN_METAL_HEAP_WINDOW_MB']=stride
            name='mapping-'+stride
            outputs[stride]=stage(name,'tryte_hnet_aligned_adapt',lambda out:
                                  [train,out,'-',3,512,.03,1,0,'learned',128,'-'],60)
            manifest.setdefault('mapping',{})[stride]=summarize(a.out/(name+'-guard'))
            persist()
        compared=[]
        for name in ['embedding','enc','wq','wk','down','up','residual','dec','head','architecture']:
            np.testing.assert_array_equal(np.load(outputs['256']/(name+'.npy')),
                                          np.load(outputs['16']/(name+'.npy')))
            compared.append(name)
        columns=[i for i in range(19) if i!=7]
        np.testing.assert_array_equal(np.load(outputs['256']/'documents.npy')[:,columns],
                                      np.load(outputs['16']/'documents.npy')[:,columns])
        manifest['mapping_exact_arrays']=compared+['documents_except_timing']
        persist()
        output=stage('mapping-16-growth','tryte_hnet_aligned_adapt',lambda out:
                     [train,out,'-',16,2048,.03,1,0,'learned',128,'-'],90)
        manifest['mapping_growth']=summarize(a.out/'mapping-16-growth-guard')
        persist()
        return
    if a.phase=='scale':
        cache_out=a.out/'cache-check';cache_out.mkdir()
        stage('cache-check','tryte_hnet_cached_test',lambda _: [cache_out],90)
        for length in [128,512,2048]:
            stage(f'scale-{length}','tryte_hnet_aligned_adapt',lambda out,length=length:
                  [train,out,'-',3,length,.03,1,0,'learned',128,'-'],90)
        return
    if a.phase=='score':
        # Development uses separate documents32..39; historical32-document test
        # set remains unchanged and is reported as previously inspected.
        panels=[('dev',8,32),('historical-test',32,0)] if a.data is None else [('explicit',a.cases,a.offset)]
        for split,count,offset in panels:
            stage(split,'tryte_hnet_aligned_score',lambda out,count=count,offset=offset:
                  [a.data or valid,out,a.initial,count,2048,1,offset])
        if a.data is None:
            stage('graph-teacher-forced','tryte_hnet_aligned_score',lambda out:
                  [graph_valid,out,a.initial,31,2048,1,0])
        return
    if a.phase=='workflow':
        from tfs.session2 import verify_bundle
        from tfs.native import file_sha256
        package=a.package.resolve()
        pins=json.loads((ROOT/'experiments/tryte_hnet/current_workflow_pins.json').read_text())
        pin=pins['session_manifest_sha256']
        verify_bundle(package/'session',pin)
        if file_sha256(package/'calls/manifest.json')!=pins['calls_manifest_sha256']:
            raise ValueError('Pinned Calls manifest differs')
        calls_manifest=json.loads((package/'calls/manifest.json').read_text())
        if calls_manifest['session2_manifest_sha256']!=pin:
            raise ValueError('Calls points to a different Session2 package')
        for name,digest in calls_manifest['artifacts'].items():
            path=(package/'calls'/name).resolve()
            if package/'calls' not in path.parents or file_sha256(path)!=digest:
                raise ValueError('Calls dependency path/hash differs: '+name)
        for checkpoint in [a.base]+([a.baseline_candidate] if a.baseline_candidate else []):
            for name in ['tokenizer','tools']:
                if file_sha256(checkpoint/(name+'.json'))!=pins[name+'_sha256']:
                    raise ValueError('Pinned model metadata differs: '+str(checkpoint)+'/'+name)
        from tfs.skill_bind_adapter import verify as verify_binding
        binding=package/pins['binding_directory']
        verify_binding(binding,pins['binding_manifest_sha256'],pin)
        manifest['package']={'path':str(package),'session_manifest_sha256':pin,
                             'calls_manifest_sha256':file_sha256(package/'calls/manifest.json'),
                             'binding':str(binding),'binding_manifest_sha256':pins['binding_manifest_sha256']}
        persist()
        if a.data and (a.data/'manifest.json').exists():
            corpus=json.loads((a.data/'manifest.json').read_text())
            for name,digest in corpus['data_hashes'].items():
                if file_sha256(a.data/name)!=digest:raise ValueError('Heldout data differs: '+name)
            manifest['corpus_manifest_sha256']=file_sha256(a.data/'manifest.json')
            persist()
        comparisons=[('baseline',a.baseline_workflow_binary,'-',a.base)]
        if a.baseline_candidate:
            comparisons.append(('candidate',a.baseline_workflow_binary,'-',a.baseline_candidate))
        else:comparisons.append(('hnet','tryte_hnet_workflow',a.initial,a.base))
        for name,binary,initial,checkpoint in comparisons:
            stage(name,binary,lambda out,initial=initial:
                  [a.data or graph_valid,out,initial,package,a.cases,a.event_budget,1,a.offset,binding],
                  cap=600,base=checkpoint)
        return
    current=a.initial.resolve() if a.initial else '-'
    data=a.data or (train if a.phase=='language' else graph)
    replay='-' if a.phase=='language' else (a.replay_data or train)
    for local in range(0,a.updates,a.block_size):
        previous=current
        count=min(a.block_size,a.updates-local)
        global_offset=a.offset+local
        current=stage(f'{a.mode}-{global_offset+count:04}','tryte_hnet_aligned_adapt',
                      lambda out,previous=previous,count=count,global_offset=global_offset:
                      [data,out,previous,count,2048,.03,1,global_offset,a.mode,128,replay],cap=180)
    import numpy as np
    rows=np.concatenate([np.load(Path(s['output'])/'documents.npy') for s in manifest['stages']])
    manifest['completed']={'wall_seconds':time.monotonic()-started,'final_outer':str(current),
                           'scheduled_windows':a.updates,'applied_optimizer_updates':int(np.count_nonzero(rows[:,9])),
                           'supervised_bytes':int(rows[:,4].sum()),'supervised_symbols':int(rows[:,9].sum()),
                           'language_replay_windows':int(rows[:,17].sum()),'next_iteration':a.offset+a.updates}
    persist()


if __name__=='__main__':main()
