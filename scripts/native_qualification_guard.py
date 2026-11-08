"""Run one separately owner-leased qualification stage with fixed resource caps.

The lease string records authorization; this wrapper cannot obtain a lease.
Host check:45s/512MiB; compile:60s/1GiB; GPU probe:60s/6GiB. Free floor25%.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from local_native_archive_guard import free_percent,processes


def run(command,out,*,seconds,rss_mib,environment,lease):
    out=Path(out)
    if out.exists() or out.is_symlink():raise ValueError('fresh qualification guard output required')
    minimum=free_percent()
    if minimum<25:raise RuntimeError('free memory below floor; child not started')
    out.mkdir(parents=True)
    (out/'command.json').write_text(json.dumps(dict(command=command,lease=lease,seconds=seconds,
        group_rss_limit_kib=rss_mib*1024,minimum_free_percent=25,
        environment={k:v for k,v in environment.items() if k.startswith('TERN_')}),indent=2)+'\n')
    started=time.monotonic();stop=None;peak=0;owned={};proc=None
    with (out/'stdout.log').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
        try:
            proc=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=environment,start_new_session=True)
            while proc.poll() is None:
                current=processes(proc.pid);owned.update(current)
                peak=max(peak,sum(p['rss_kib'] for p in current.values()));minimum=min(minimum,free_percent())
                if minimum<25:stop='memory_floor'
                elif peak>rss_mib*1024:stop='group_rss_cap'
                elif time.monotonic()-started>=seconds:stop='time_cap'
                if stop:break
                time.sleep(.1)
        except BaseException:
            stop='guard_observation_or_execution_error';raise
        finally:
            if proc is not None:
                if proc.poll() is None:
                    try:os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                try:current=processes(proc.pid)
                except Exception:current={};stop=stop or 'cleanup_observation_error'
                for pid,p in current.items():
                    if pid in owned and owned[pid]['identity']==p['identity']:
                        try:os.kill(pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=2)
                try:remaining=processes(proc.pid)
                except Exception:remaining={};stop=stop or 'cleanup_observation_error'
                for pid,p in remaining.items():
                    if pid in owned and owned[pid]['identity']==p['identity']:
                        try:os.kill(pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                try:leftovers=processes(proc.pid)
                except Exception:leftovers={'unverified':{}};stop=stop or 'cleanup_observation_error'
                result=dict(returncode=proc.returncode,seconds=time.monotonic()-started,min_free_percent=minimum,
                    peak_group_rss_kib=peak,stop_reason=stop,leftover_owned_pids=list(leftovers),observed_processes=owned)
                (out/'execution.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return 0 if proc.returncode==0 and stop is None and not leftovers else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('host-check','compile','gpu-probe'))
    parser.add_argument('request');parser.add_argument('expected_request_sha256');parser.add_argument('guard_out')
    parser.add_argument('--lease',required=True);parser.add_argument('--binary-sha256')
    a=parser.parse_args();request=Path(a.request)
    if request.stat().st_size>1<<20 or hashlib.sha256(request.read_bytes()).hexdigest()!=a.expected_request_sha256:
        raise ValueError('qualification request differs from external pin')
    q=json.loads(request.read_text());root=Path(__file__).resolve().parents[1]
    if q['format']!='tern-native-current-archive-qualification-request-v1':raise ValueError('qualification profile')
    package=Path(q['package']).resolve();guard=Path(a.guard_out).resolve()
    if guard==package or package in guard.parents:raise ValueError('guard output must not modify package')
    binary=Path(q['binary']);directory=binary.parent
    for name,pin in q['source_pins'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=pin:
            raise ValueError('native entry-point source differs')
    env={**os.environ,'TERN_THREADS':'1','TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2',
        'OMP_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','TERN_NO_GPU':'1','TERN_DEVICE':'cpu'}
    scripts=Path(__file__).resolve().parent
    if a.phase=='host-check':
        command=[sys.executable,str(scripts/'verify_native_training_archive.py'),a.request,
            a.expected_request_sha256,str(directory/'host-verified-inputs.json')];seconds=45;rss=512
    elif a.phase=='compile':
        if binary.exists() or binary.is_symlink():raise ValueError('fresh native executable required')
        directory.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-m','tern.compiler',str(root/'examples/skill_session2_generate.tern'),'-o',str(binary)]
        seconds=60;rss=1024
    else:
        if not a.binary_sha256:raise ValueError('independently pinned compile output required')
        command=[sys.executable,str(scripts/'qualify_native_training_archive.py'),a.request,a.expected_request_sha256,
            a.binary_sha256,str(directory/'case21.npy'),str(directory/'execution.json'),'--execute']
        seconds=60;rss=6144;env.update(TERN_NO_GPU='0',TERN_DEVICE='gpu',TERN_GPU_LOG='1',TERN_METAL_LOG='1')
    return run(command,a.guard_out,seconds=seconds,rss_mib=rss,environment=env,lease=a.lease)


if __name__=='__main__':sys.exit(main())
