"""Run only in a coordinated full-model GPU lease; bounded90s, no training."""
import hashlib,json,os,signal,subprocess,time,resource
from pathlib import Path
from ternary.paths import BUILD
p=BUILD/'stage1/actor_phase_capture'
s=json.loads((p/'capture_staging.json').read_text())
for name,sha in s['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha,name
for name,sha in s['latent_files'].items():assert hashlib.sha256((Path(s['latent'])/name).read_bytes()).hexdigest()==sha,name
assert hashlib.sha256((Path(s['base'])/'cfg.npy').read_bytes()).hexdigest()==s['base_cfg_sha256']
memory=subprocess.check_output(['memory_pressure','-Q'],text=True)
free=int(memory.split('free percentage: ')[1].split('%')[0]);assert free>=25,memory
cmd=[str(p/'actor_phase_capture'),s['base'],s['latent'],str(p),str(p/'auth.npy'),str(p)]
env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'384','TERN_GPU_PIN_MB':'128','VECLIB_MAXIMUM_THREADS':'4','OMP_NUM_THREADS':'4'}
t=time.monotonic();child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,start_new_session=True)
try:out,err=child.communicate(timeout=90)
except subprocess.TimeoutExpired:
 os.killpg(child.pid,signal.SIGKILL);out,err=child.communicate();raise
finally:
 (p/'capture.stdout.log').write_text(out);(p/'capture.stderr.log').write_text(err)
 report=dict(command=cmd,seconds=time.monotonic()-t,exit_code=child.returncode,free_before_percent=free,peak_child_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,teacher_targets=True,learned_decisions=False)
 (p/'capture_execution.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));print(out);print(err[-1000:])
