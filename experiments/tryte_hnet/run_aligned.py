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
sys.path.insert(0, str(ROOT / 'scripts'))
from native_qualification_guard import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['scale', 'language', 'skills', 'score', 'workflow'])
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lease', required=True)
    p.add_argument('--initial', type=Path)
    p.add_argument('--mode', choices=['learned', 'fixed', 'no-trunk'], default='learned')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--updates', type=int, default=256)
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--package', type=Path)
    a = p.parse_args()
    if not 1 <= a.seconds <= 1800 or not 1 <= a.updates <= 1024 or a.offset < 0:
        p.error('bounded seconds/updates/offset required')
    if a.phase in ['skills', 'score', 'workflow'] and a.initial is None:
        p.error('--initial required')
    if a.phase == 'workflow' and a.package is None:
        p.error('--package required')
    a.out.mkdir(parents=True, exist_ok=False)
    a.out = a.out.resolve()
    env = {**os.environ, 'TERN_DEVICE':'gpu', 'TERN_NO_GPU':'0', 'TERN_THREADS':'4',
           'TERN_GC_MAX_MB':'512', 'TERN_LINE_BUFFERED':'1', 'OMP_NUM_THREADS':'4',
           'VECLIB_MAXIMUM_THREADS':'4', 'TERN_TRYTE_VERIFY_RETRY':'1'}
    started = time.monotonic()
    manifest = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                    sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted((ROOT/'examples').rglob('*.tern'))}, binaries={},stages=[])
    def persist():
        (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def stage(name,binary,arguments,cap=120):
        remaining=int(a.seconds-(time.monotonic()-started))
        if remaining < 1:raise RuntimeError('Lease budget exhausted; completed checkpoints retained')
        output=a.out/name
        executable=ROOT/'build'/binary
        manifest['binaries'][binary]=hashlib.sha256(executable.read_bytes()).hexdigest()
        command=['/usr/bin/time','-l',str(executable),str(a.base),*map(str,arguments(output))]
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
        for split,count,offset in [('dev',8,32),('historical-test',32,0)]:
            stage(split,'tryte_hnet_aligned_score',lambda out,count=count,offset=offset:
                  [valid,out,a.initial,count,2048,1,offset])
        stage('graph-teacher-forced','tryte_hnet_aligned_score',lambda out:
              [graph_valid,out,a.initial,31,2048,1,0])
        return
    if a.phase=='workflow':
        from tfs.session2 import verify_bundle
        from tfs.native import file_sha256
        package=a.package.resolve()
        pin=file_sha256(package/'session/manifest.json')
        verify_bundle(package/'session',pin)
        manifest['package']={'path':str(package),'session_manifest_sha256':pin,
                             'calls_manifest_sha256':file_sha256(package/'calls/manifest.json')}
        persist()
        for name,binary,initial in [('baseline','tryte_hnet_baseline_workflow','-'),
                                    ('hnet','tryte_hnet_workflow',a.initial)]:
            stage(name,binary,lambda out,initial=initial:
                  [graph_valid,out,initial,package,31,256,1,0],cap=600)
        return
    current=a.initial.resolve() if a.initial else '-'
    data=train if a.phase=='language' else graph
    replay='-' if a.phase=='language' else train
    for local in range(0,a.updates,64):
        previous=current
        count=min(64,a.updates-local)
        global_offset=a.offset+local
        current=stage(f'{a.mode}-{global_offset+count:04}','tryte_hnet_aligned_adapt',
                      lambda out,previous=previous,count=count,global_offset=global_offset:
                      [data,out,previous,count,2048,.03,1,global_offset,a.mode,128,replay],cap=180)
    manifest['completed']={'wall_seconds':time.monotonic()-started,'final_outer':str(current),
                           'updates':a.updates,'next_iteration':a.offset+a.updates}
    persist()


if __name__=='__main__':main()
