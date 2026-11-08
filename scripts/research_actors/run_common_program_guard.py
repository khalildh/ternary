"""Lease-only whole-process-tree supervisor; no phase launches without CLI pins."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ternary.paths import ROOT
from tfs.native import file_sha256


def free_memory():
    value=subprocess.check_output(['memory_pressure','-Q'],text=True,timeout=5)
    return int(re.search(r'free percentage:\s*(\d+)%',value)[1])


def members(group):
    value=subprocess.check_output(['ps','-axo','pid=,pgid=,rss=,comm='],text=True,timeout=5)
    rows=[line.split(None,3) for line in value.splitlines()]
    return [dict(pid=int(r[0]),rss_bytes=int(r[2])*1024,command=r[3]) for r in rows if len(r)==4 and int(r[1])==group]


def run(phase,directory,source_sha,probe_sha,staging_sha,cases):
    if phase not in ('stage','gpu'):raise ValueError('phase must be stage or gpu')
    if phase=='stage' and cases:raise ValueError('staging has no native fixture arguments')
    if phase=='gpu' and not cases:raise ValueError('explicit pinned GPU fixture names required')
    out=Path(directory)
    if phase=='stage' and staging_sha!='-':raise ValueError('fresh staging has no prior manifest pin')
    if phase=='gpu' and file_sha256(out/'staging.json')!=staging_sha:raise ValueError('approved staging pin changed')
    suffix=phase+('-'+'-'.join(cases) if cases else '')
    receipt=Path(str(out)+'.'+suffix+'-guard.json')
    log=Path(str(out)+'.'+suffix+'-guard.log')
    if receipt.exists() or log.exists() or (phase=='stage' and out.exists()):
        raise ValueError('preserve terminal/partial evidence; choose a fresh version')
    source=ROOT/'scripts/research_actors'/('stage_common_program.py' if phase=='stage' else 'execute_common_program.py')
    probe=ROOT/'examples/actor_common_program_probe.tern'
    if file_sha256(source)!=source_sha or file_sha256(probe)!=probe_sha:raise ValueError('approved source pins changed')
    limit=3*1024**3 if phase=='stage' else 6*1024**3
    command=[sys.executable,str(source),str(out),*cases]
    env={**os.environ,'TERN_DEVICE':'cpu' if phase=='stage' else 'gpu','TERN_GPU_LOG':'1',
         'TERN_GC_MAX_MB':'256','TERN_GC_GROWTH':'2','TERN_CPU_THREADS':'4'}
    if phase=='stage':env['TERN_NO_GPU']='1'
    else:env.pop('TERN_NO_GPU',None)
    start=time.monotonic();minimum=free_memory();peak=0;child=None;code=None;reason=None;left=[]
    def interrupted(number,frame):raise InterruptedError('supervisor signal '+str(number))
    previous={number:signal.signal(number,interrupted) for number in (signal.SIGINT,signal.SIGTERM)}
    try:
        if minimum<=25:reason='25% free-memory floor before launch'
        else:
            with log.open('w') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    minimum=min(minimum,free_memory())
                    rss=sum(p['rss_bytes'] for p in members(child.pid));peak=max(peak,rss)
                    if minimum<=25:reason='25% free-memory floor'
                    if rss>limit:reason='process-tree RSS ceiling'
                    if time.monotonic()-start>90:reason='90s aggregate process-tree deadline'
                    if reason:os.killpg(child.pid,signal.SIGKILL);break
                    time.sleep(.2)
                code=child.wait()
                left=members(child.pid)
                if left:
                    reason=reason or 'leftover descendants'
                    os.killpg(child.pid,signal.SIGKILL)
    except Exception as exc:
        reason=reason or type(exc).__name__+': '+str(exc)
    finally:
        if child is not None:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                code=child.wait()
            remaining=members(child.pid)
            if remaining:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                time.sleep(.1)
            remaining=members(child.pid)
        else:remaining=[]
        result=dict(status='exited' if code==0 and reason is None and not remaining else 'stopped',phase=phase,
                    command=command,returncode=code,stop_reason=reason,seconds=time.monotonic()-start,
                    min_free_percent=minimum,peak_group_rss_bytes=peak,limits=dict(seconds=90,group_rss_bytes=limit,free_percent_strictly_above=25),
                    leftovers_before_cleanup=left,leftovers_after_cleanup=remaining,
                    source_sha256=source_sha,probe_sha256=probe_sha,approved_staging_sha256=staging_sha)
        if (out/'staging.json').exists():result['staging_sha256']=file_sha256(out/'staging.json')
        receipt.write_text(json.dumps(result,indent=2)+'\n')
        for number,handler in previous.items():signal.signal(number,handler)
    if result['status']!='exited':raise RuntimeError(result)
    return result


if __name__=='__main__':
    print(json.dumps(run(*sys.argv[1:6],sys.argv[6:]),indent=2))
