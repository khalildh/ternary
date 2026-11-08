"""Run only inside a coordinated GPU lease: bounded30s, tiny graphs, no LM."""
import os,signal,subprocess,time,resource,json,hashlib
from pathlib import Path
from ternary.paths import BUILD
p=BUILD/'stage1/actor_native_proof'
staged=json.loads((p/'staging.json').read_text())
for name,digest in staged['files'].items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest, 'staged artifact changed: '+name
commands=[[str(p/'actor_common_probe'),str(p/'parser.npy'),str(p/'json_input.npy'),str(p/'json_output.npy'),str(p/'json_arena.npy')],
[str(p/'actor_pending_probe'),str(p/'actor_external_validate.npy'),str(p/'actor_external_ledger.npy'),str(p/'frames.npy'),str(p/'controls.npy'),str(p/'pending_trace.npy')]]
env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'128','TERN_GPU_PIN_MB':'64'}
start=time.monotonic(); reports=[]
for index,cmd in enumerate(commands):
 memory=subprocess.check_output(['memory_pressure','-Q'],text=True)
 percent=int(memory.split('free percentage: ')[1].split('%')[0]);assert percent>=25,memory
 t=time.monotonic();child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True)
 try:log,_=child.communicate(timeout=max(0.1,30-(time.monotonic()-start)))
 except subprocess.TimeoutExpired:
  os.killpg(child.pid,signal.SIGKILL);log,_=child.communicate();(p/f'gpu_{index}.log').write_text(log);raise
 (p/f'gpu_{index}.log').write_text(log)
 reports.append(dict(command=cmd,seconds=time.monotonic()-t,returncode=child.returncode,free_percent=percent))
 if child.returncode:break
report=dict(seconds=time.monotonic()-start,runs=reports,peak_child_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
(p/'gpu_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
