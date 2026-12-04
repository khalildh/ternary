"""Private, bounded cloud compatibility check after Mac configuration selection."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

import modal

image = modal.Image.from_id(os.environ['TERN_MODAL_QUALIFY_IMAGE']).env(
    {'TERN_MODAL_QUALIFY_IMAGE':os.environ['TERN_MODAL_QUALIFY_IMAGE']})
if modal.is_local():
    for name in ('launch_tuning.py', 'launch_qualification.py'):
        image = image.add_local_file(Path(__file__).with_name(name),
                                    '/opt/ternary/scripts/webgpu_train/' + name, copy=True)
app = modal.App('tern-m5c-launch-qualification')
store = modal.Dict.from_name('tern-m5c-launch-qualification', create_if_missing=True)


@app.function(image=image, gpu='T4', cpu=2, memory=32768, timeout=3000,
              max_containers=1, retries=0, scaledown_window=2)
def qualify(run_id: str, reference: dict):
    from scripts.webgpu_train.cloud_artifacts import Artifacts
    sys.path.insert(0, '/opt/ternary/scripts')
    from native_qualification_guard import run
    os.chdir('/opt/ternary')
    with tempfile.TemporaryDirectory(prefix='launch-qualification-') as temporary:
        work = Path(temporary)
        ref = work / 'reference.json'
        ref.write_text(json.dumps(reference))
        output = work / 'output'
        stop = threading.Event()
        def progress():
            while not stop.wait(5):
                files = sorted(output.glob('*/progress.json'), key=lambda p:p.stat().st_mtime)
                if files:
                    try:
                        store[run_id + '/progress'] = json.loads(files[-1].read_text())
                    except (OSError, ValueError):
                        pass
        thread = threading.Thread(target=progress, daemon=True)
        thread.start()
        env = {**os.environ, 'TERN_DEVICE':'gpu', 'TERN_THREADS':'1', 'TERN_GPU_LOG':'1',
               'TERN_GPU_RESIDENT':'0', 'TERN_GPU_BATCH_MB':'64', 'TERN_GPU_POOL_MB':'0',
               'TERN_GC_MAX_MB':'128', 'TERN_H2_LOW_MEMORY':'1', 'OMP_NUM_THREADS':'1',
               'TERN_GPU_EVIDENCE_LOG':str(work / 'gpu-evidence.jsonl')}
        try:
            code = run([sys.executable, '-m', 'scripts.webgpu_train.launch_qualification',
                        '/campaign', str(ref), str(output)], work / 'guard', seconds=2400,
                       rss_mib=20000, environment=env,
                       lease='launch compatibility: exact Mac/cloud full-model round and frozen gate, no public promotion')
        finally:
            stop.set()
            thread.join(timeout=6)
        path = output / 'result.json'
        evidence = work / 'gpu-evidence.jsonl'
        operations = [json.loads(x) for x in evidence.read_text().splitlines()] if evidence.exists() else []
        result = dict(exit_code=code, result=json.loads(path.read_text()) if path.exists() else None,
            guard=json.loads((work / 'guard/execution.json').read_text()),
            kernel_launches=sum(x['kernel_launches'] for x in operations),
            stderr_tail=(work / 'guard/stderr.log').read_text()[-4000:])
        result['logs'] = Artifacts(store, run_id).save(work / 'guard')
        store[run_id + '/result'] = result
        store[run_id + '/progress'] = dict(stage='completed', exit_code=code, time=time.time())
        return result


@app.local_entrypoint()
def main(reference: str, output: str, run_id: str='sha-coverage-20261203'):
    value = json.loads(Path(reference).read_text())
    call = qualify.spawn(run_id, {'shard_files':value['shard_files']})
    Path(output + '.call.json').write_text(json.dumps(dict(run_id=run_id, call_id=call.object_id)))
    result = call.get()
    Path(output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
