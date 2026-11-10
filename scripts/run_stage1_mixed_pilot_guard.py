"""Version2 owner-leased guard; preserve v1 evidence and require Metal proof.

One phase only, with no automatic retry. Observer subprocesses use2s timeouts
from the shared archive guard. Small fixture tests never launch a model/GPU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from local_native_archive_guard import free_percent,processes
from stage1_mixed_input_view import FIXED


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def authenticate_input(view,table_path,pin):
    """Streaming authentication of an existing immutable local input, no copy."""
    assert sha(table_path)==pin,'combined input table pin differs'
    expected=json.loads(table_path.read_text());actual=set()
    for p in view.rglob('*'):
        assert not p.is_symlink(),'input member symlink'
        if p.is_file():actual.add(str(p.relative_to(view)))
    assert actual==set(expected),'input member inventory differs'
    for name,e in expected.items():
        h=hashlib.sha256();p=view/name
        assert p.stat().st_size==e['size'],'input member size differs'
        with p.open('rb') as stream:
            while chunk:=stream.read(1<<20):h.update(chunk)
        assert h.hexdigest()==e['sha256'],'input member bytes differ'
    return dict(inventory_sha256=pin,regular_files=len(actual),all_member_bytes_authenticated=True)


def environment(stage,root,*,curriculum=False):
    train=stage=='train'
    controlled=dict(TERN_DEVICE='gpu' if train else 'cpu',TERN_NO_GPU='0' if train else '1',
        TERN_GPU_LOG='1' if train else '0',TERN_METAL_LOG='1' if train else '0',TERN_PATH=str(root/'examples'),
        TERN_GC_MAX_MB='512',TERN_THREADS='4',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4')
    if train and curriculum:
        controlled.update(TERN_GPU_LOG_LIMIT='256',TERN_METAL_LOG='0',TERN_LINE_BUFFERED='1')
    else:
        controlled['TERN_GPU_LOG_LIMIT']=''
    return {**os.environ,**controlled},controlled


def python_commands(pilot,job,repo,binary,pin):
    return {
        'base':[sys.executable,'scripts/stage1_mixed_input_view.py','base',str(pilot),'--pilot-sha256',pin,'--out',str(job),'--repo',str(repo)],
        'join':[sys.executable,'scripts/stage1_mixed_input_view.py','join',str(pilot),'--pilot-sha256',pin,'--out',str(job)],
        'compile':[sys.executable,'-m','tern.compiler','examples/latent_mixed_train.tern','-o',str(binary)],
    }


def metal_evidence(path):
    ready=[];kernels=0;fallback=False
    with path.open(errors='replace') as stream:
        for line in stream:
            if line.startswith('tern: metal ready on ') or re.fullmatch(r'gpu: Apple [^\n]+\n?',line):
                ready.append(line.strip())
            if re.match(r'^gpu: kernel [^,]+, .*(?:queued|GPU [0-9.]+ us)',line):kernels+=1
            if 'gpu: no Metal device' in line:fallback=True
    return dict(readiness=ready,kernel_dispatch_lines=kernels,cpu_fallback_seen=fallback,
                confirmed=bool(ready) and kernels>0 and not fallback)


def _cleanup(child,owned):
    """Terminate the owned live group, then identity-matched surviving members."""
    errors=[];leftovers={}
    def members():
        try:return processes(child.pid)
        except BaseException as exc:
            errors.append(type(exc).__name__+': '+str(exc));return None
    def kill_group(sig):
        try:os.killpg(child.pid,sig)
        except ProcessLookupError:pass
    def kill_known(current,sig):
        if current is None:return
        for pid,entry in current.items():
            if pid in owned and owned[pid]['identity']==entry['identity']:
                try:os.kill(pid,sig)
                except ProcessLookupError:pass
    if child.poll() is None:
        kill_group(signal.SIGTERM)
        try:child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            kill_group(signal.SIGKILL)
            try:child.wait(timeout=2)
            except subprocess.TimeoutExpired:errors.append('child did not reap after SIGKILL')
    current=members();kill_known(current,signal.SIGTERM)
    until=time.monotonic()+2
    while current and time.monotonic()<until:
        time.sleep(.05);current=members()
    kill_known(current,signal.SIGKILL)
    if current:time.sleep(.05)
    final=members()
    if final is None:leftovers={'unverified':{}}
    else:leftovers=final
    return leftovers,errors


def run_child(command,*,cwd,env,log,seconds,cap_kib,require_metal=False):
    started=time.monotonic();samples=[];minimum=None;peak=0;owned={};child=None;stop=None;error=None
    leftovers={};cleanup_errors=[]
    with log.open('x') as stream:
        try:
            minimum=free_percent()
            if minimum<25:stop='memory_floor_before_launch'
            else:
                child=subprocess.Popen(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                while True:
                    current=processes(child.pid)
                    for pid,entry in current.items():
                        if pid in owned and owned[pid]['identity']!=entry['identity']:raise RuntimeError('observed PID identity changed')
                        owned[pid]=entry
                    if child.poll() is not None:break
                    free=free_percent();minimum=min(minimum,free);rss=sum(p['rss_kib'] for p in current.values());peak=max(peak,rss)
                    elapsed=time.monotonic()-started;samples.append([elapsed,free,rss])
                    if elapsed>=seconds:stop='time_cap'
                    elif free<25:stop='memory_floor'
                    elif rss>cap_kib:stop='group_rss_cap'
                    if stop:break
                    time.sleep(.1)
        except BaseException as exc:
            stop='guard_observation_or_execution_error';error=dict(type=type(exc).__name__,message=str(exc))
        finally:
            if child is not None:
                try:leftovers,cleanup_errors=_cleanup(child,owned)
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__+': '+str(exc));leftovers={'unverified':{}}
                    if child.poll() is None:
                        try:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=2)
                        except BaseException:pass
            if cleanup_errors:stop=stop or 'cleanup_observation_error'
            if leftovers:stop=stop or 'leftover_owned_group'
    metal=metal_evidence(log)
    if require_metal and not metal['confirmed']:stop=stop or 'metal_execution_evidence_missing'
    owned_leftovers=[pid for pid,entry in leftovers.items() if pid in owned and owned[pid]['identity']==entry.get('identity')]
    return dict(code=None if child is None else child.returncode,stop=stop,error=error,
        seconds=time.monotonic()-started,sample_count=len(samples),samples=samples,min_free_percent=minimum,
        peak_group_rss_kib=peak,owned_processes=owned,leftover_owned_pids=owned_leftovers,leftover_group_pids=list(leftovers),cleanup_errors=cleanup_errors,
        metal=metal,python_executable=sys.executable)


def run(a):
    root=Path(__file__).resolve().parents[1];pilot=a.pilot.resolve();job=a.job.resolve();repo=a.repo.resolve()
    assert sha(pilot/'pilot.json')==a.pilot_sha256
    spec=json.loads((pilot/'pilot.json').read_text());assert spec['selected_source'] is not None
    source=Path(spec['selected_source']['step']);run_source=Path(spec['selected_source']['run'])
    def snapshots():
        paths=list(source.iterdir())+[run_source/name for name in FIXED if (run_source/name).exists()]
        return {str(p):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino) for p in paths if p.is_file()}
    before=snapshots();binary=a.binary_path.resolve() if a.binary_path else root/'build/latent_mixed_pilot'
    phases=python_commands(pilot,job,repo,binary,a.pilot_sha256)
    if a.stage in ['init','train']:
        phases[a.stage]=json.loads((job/('init.command.json' if a.stage=='init' else 'train.command.json')).read_text())
    pins=dict(pilot=a.pilot_sha256,materializer=sha(root/'scripts/stage1_mixed_input_view.py'),
              trainer_source=sha(root/'examples/latent_mixed_train.tern'),metal_runtime=sha(root/'tern/rt_gpu_lang.m'),metal_heap=sha(root/'tern/rt_metal.m'),guard=sha(Path(__file__)))
    authenticated=None;combined_pin=None
    if a.stage=='compile':assert not binary.exists(),'preserve existing compiled binary; use fresh --binary-path'
    if a.stage=='train':
        assert a.binary_sha256 and sha(binary)==a.binary_sha256
        pins['binary']=a.binary_sha256;phases['train'][0]=str(binary)
        destination=a.train_output.resolve() if a.train_output else job/'train'
        assert not destination.exists(),'preserve previous training output'
        phases['train'][5]=str(destination)
        parent=json.loads((job/'mixed_input.receipt.json').read_text());combined_pin=parent['mixed_input_inventory_sha256']
        assert 'source_inventory_sha256='+combined_pin in phases['train']
        assert Path(phases['train'][2]).resolve()==job/'input'
        for name,key in [('logical.json','logical_sha256'),('mapping.json','mapping_sha256'),('profile.json','profile_sha256')]:
            assert sha(job/name)==spec[key],'job data metadata pin differs'
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}',a.attempt)
    prefix=job.parent/(job.name+'.'+a.attempt+'.'+a.stage)
    log=Path(str(prefix)+'.log');record=Path(str(prefix)+'.telemetry.json')
    assert not record.exists() and not log.exists(),'fresh attempt evidence required'
    curriculum=spec.get('kind')=='local-fresh-mixed-curriculum-plan'
    env,controlled=environment(a.stage,root,curriculum=curriculum);command=phases[a.stage]
    metal_window=getattr(a,'metal_window_mb',None)
    if metal_window is not None:
        assert a.stage=='train' and curriculum and metal_window in (16,32,64,128,256)
        window_env=dict(TERN_METAL_HEAP_WINDOW_MB=str(metal_window),TERN_METAL_HEAP_TRACE='1')
        env.update(window_env);controlled.update(window_env)
    early_checkpoint=getattr(a,'early_checkpoint',None)
    if early_checkpoint is not None:
        assert a.stage=='train' and curriculum and 1<=early_checkpoint<=spec['steps']
        assert not any(value.startswith('ckpt_early=') for value in command)
        command.append('ckpt_early='+str(early_checkpoint))
    native_command=None;auth_receipt=Path(str(prefix)+'.input_auth.json')
    if a.stage=='train':
        assert not auth_receipt.exists(),'fresh input authentication receipt required'
        native_command=list(command)
        # Hashing is part of the monitored child phase, then exec preserves its
        # owned PID/group. No unbounded model hash runs in the guard process.
        command=[sys.executable,str(Path(__file__).resolve()),'_authenticate_exec',str(job/'input'),
            str(job/'mixed_input_inventory.json'),combined_pin,str(auth_receipt),*native_command]
    train_seconds=getattr(a,'train_seconds',None)
    assert not train_seconds or (a.stage=='train' and curriculum and 1<=train_seconds<=86400)
    evidence=run_child(command,cwd=root,env=env,log=log,seconds=(train_seconds or 120) if a.stage=='train' else 60,
        cap_kib=(8 if a.stage=='train' else 1)*1024*1024,require_metal=a.stage=='train')
    unchanged=False
    try:
        if evidence['code']==0 and a.stage=='compile':pins['binary']=sha(binary)
        if evidence['code']==0 and a.stage=='train':
            authenticated=json.loads(auth_receipt.read_text())
            assert authenticated['inventory_sha256']==combined_pin and authenticated['all_member_bytes_authenticated']
        unchanged=before==snapshots()
    except BaseException as exc:
        evidence['stop']=evidence['stop'] or 'post_execution_verification_error'
        evidence['error']=dict(type=type(exc).__name__,message=str(exc))
    evidence.update(version=2,stage=a.stage,attempt=a.attempt,command=command,pins=pins,
        effective_environment=controlled,inherited_gpu_controls={k:os.environ.get(k) for k in ['TERN_NO_GPU','TERN_DEVICE','TERN_GPU_LOG','TERN_METAL_LOG']},
        raw_STEP_RUN_sizes_mtime_inode_unchanged=unchanged,RUN_stat_member_names=[name for name in FIXED if (run_source/name).exists()],
        authenticated_training_input=authenticated,
        native_command=native_command,
        serving_authority=False,scope='local K0 plus offline latent teacher curriculum; no serving promotion' if curriculum
        else 'provisional local fresh ordinary-K0 research pilot; no actor/donor/quality promotion')
    record.write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(evidence))
    with log.open('rb') as f:f.seek(max(0,log.stat().st_size-5000));print(f.read().decode(errors='replace'))
    return evidence['code'] if evidence['code'] else int(evidence['stop'] is not None or not unchanged)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_authenticate_exec':
        assert len(sys.argv)>=8
        view,table,pin,receipt=map(str,sys.argv[2:6])
        result=authenticate_input(Path(view),Path(table),pin)
        with Path(receipt).open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
        os.execvpe(sys.argv[6],sys.argv[6:],os.environ)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['base','init','join','compile','train'])
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--pilot-sha256',required=True)
    p.add_argument('--job',type=Path,required=True);p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--binary-sha256');p.add_argument('--binary-path',type=Path);p.add_argument('--train-output',type=Path)
    p.add_argument('--train-seconds',type=int);p.add_argument('--early-checkpoint',type=int);p.add_argument('--metal-window-mb',type=int)
    p.add_argument('--attempt',default='v2');raise SystemExit(run(p.parse_args()))
