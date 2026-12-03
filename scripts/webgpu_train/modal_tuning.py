"""Private launch configuration experiments on the qualified GPU image."""
import json
import os
from pathlib import Path
import sys
import threading
import time
import modal

image=modal.Image.from_id('im-FEztVWSj0BE4ruSboJzROz')
if modal.is_local():
    image=image.add_local_file(Path(__file__).with_name('launch_tuning.py'),
        '/opt/ternary/scripts/webgpu_train/launch_tuning.py',copy=True)
app=modal.App('tern-m5c-launch-tuning')
store=modal.Dict.from_name('tern-m5c-launch-tuning',create_if_missing=True)

@app.function(image=image,gpu='T4',cpu=2,memory=32768,timeout=10800,max_containers=1,retries=0,scaledown_window=2)
def experiment(run_id:str,arms:list[str],offset:int):
    from scripts.webgpu_train.cloud_artifacts import Artifacts
    sys.path.insert(0,'/opt/ternary/scripts')
    from native_qualification_guard import run
    from scripts.webgpu_train.launch_tuning import ARMS
    if any(a not in ['base']+[a['name'] for a in ARMS] for a in arms):raise ValueError('unknown arm')
    os.chdir('/opt/ternary')
    work=Path('/tmp')/run_id;work.mkdir()
    evidence=work/'gpu-evidence.jsonl'
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_THREADS':'1','TERN_GPU_LOG':'1',
        'TERN_GPU_RESIDENT':'0','TERN_GPU_BATCH_MB':'64','TERN_GPU_POOL_MB':'0',
        'TERN_GC_MAX_MB':'128','TERN_H2_LOW_MEMORY':'1','OMP_NUM_THREADS':'1',
        'TERN_GPU_EVIDENCE_LOG':str(evidence)}
    results={};artifacts=Artifacts(store,run_id)
    for arm in arms:
        output=work/arm;guard=work/(arm+'-guard');stopped=threading.Event()
        def progress():
            while not stopped.wait(5):
                try:
                    p=output/'progress.json'
                    if p.exists():store[run_id+'/progress']=json.loads(p.read_text())
                except (ValueError,OSError):pass
        thread=threading.Thread(target=progress,daemon=True);thread.start()
        try:
            store[run_id+'/progress']=dict(stage='starting',arm=arm,time=time.time())
            code=run([sys.executable,'-m','scripts.webgpu_train.launch_tuning','/campaign',str(output),arm,'--offset',str(offset)],
                guard,seconds=2100,rss_mib=20000,environment=env,
                lease='user requested full-model configuration tests for tonight launch; private experiment, no promotion')
            result=json.loads((output/'result.json').read_text()) if (output/'result.json').exists() else {}
            result.update(exit_code=code,guard=json.loads((guard/'execution.json').read_text()))
            result['stderr_tail']=(guard/'stderr.log').read_text()[-4000:]
            if code==0 and arm!='base':
                store[run_id+'/progress']=dict(stage='saving candidate',arm=arm,time=time.time())
                # Durable evidence permits independent final qualification without retraining.
                result['candidate_artifact']=artifacts.save(output/'candidate')
            result['logs_artifact']=artifacts.save(guard)
            if evidence.exists():result['gpu_operations']=[json.loads(line) for line in evidence.read_text().splitlines()]
            store[run_id+'/'+arm]=result;results[arm]=result
            if code:break
        finally:
            stopped.set();thread.join(timeout=6)
        # Keep only candidate artifacts in the private store, not all full checkpoints in ephemeral disk.
        import shutil
        shutil.rmtree(output,ignore_errors=True)
    store[run_id+'/progress']=dict(stage='finished',arms=list(results),time=time.time())
    return results

@app.local_entrypoint()
def main(run_id:str,output:str,arms:str='base,short,long,long_low_lr,long_language',offset:int=8):
    call=experiment.spawn(run_id,arms.split(','),offset)
    Path(output+'.call.json').write_text(json.dumps(dict(run_id=run_id,call_id=call.object_id)))
    print('Function call '+call.object_id,flush=True)
    value=call.get()
    Path(output).write_text(json.dumps(value,indent=2)+'\n')
    print('Finished '+','.join(value),flush=True)
