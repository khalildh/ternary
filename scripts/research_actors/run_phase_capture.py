"""Run only in a coordinated full-model GPU lease; bounded90s, no training."""
import hashlib,json,os,signal,subprocess,time,resource,sys
from pathlib import Path
from ternary.paths import BUILD
assert len(sys.argv)==2, 'run_phase_capture.py PREFIX_DIR (requires coordinated GPU lease)'
p=Path(sys.argv[1])
s=json.loads((p/'capture_staging.json').read_text())
assert s.get('version')==2, 'refuse superseded source-incompatible decoder profile'
for name,sha in s['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha,name
for name,sha in s['latent_files'].items():assert hashlib.sha256((Path(s['latent'])/name).read_bytes()).hexdigest()==sha,name
assert hashlib.sha256((Path(s['base'])/'cfg.npy').read_bytes()).hexdigest()==s['base_cfg_sha256']
memory=subprocess.check_output(['memory_pressure','-Q'],text=True)
free=int(memory.split('free percentage: ')[1].split('%')[0]);assert free>=25,memory
commands=[[str(p/'actor_phase_capture'),s['base'],s['latent'],str(p),str(p/'auth.npy'),str(p)],
          [str(p/'actor_phase_reference'),s['base'],s['latent'],str(p)]]
env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1','TERN_GC_MAX_MB':'384','TERN_GPU_PIN_MB':'128','VECLIB_MAXIMUM_THREADS':'4','OMP_NUM_THREADS':'4'}
start=time.monotonic();runs=[];all_out=[];all_err=[]
for index,cmd in enumerate(commands):
    memory=subprocess.check_output(['memory_pressure','-Q'],text=True)
    free=int(memory.split('free percentage: ')[1].split('%')[0]);assert free>=25,memory
    began=time.monotonic()
    child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env,start_new_session=True)
    try:out,err=child.communicate(timeout=max(.1,90-(time.monotonic()-start)))
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL);out,err=child.communicate()
    (p/f'capture.process{index}.stdout.log').write_text(out)
    (p/f'capture.process{index}.stderr.log').write_text(err)
    all_out.append(out);all_err.append(err)
    runs.append(dict(command=cmd,seconds=time.monotonic()-began,exit_code=child.returncode,free_before_percent=free))
    if child.returncode:break
(p/'capture.stdout.log').write_text(''.join(all_out));(p/'capture.stderr.log').write_text(''.join(all_err))
report=dict(runs=runs,seconds=time.monotonic()-start,exit_code=runs[-1]['exit_code'],
            peak_child_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,teacher_targets=True,learned_decisions=False)
(p/'capture_execution.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report));print(''.join(all_out));print(''.join(all_err)[-1000:])
