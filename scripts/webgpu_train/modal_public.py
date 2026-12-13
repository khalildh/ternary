"""Public CPU donation service with private, bounded Modal GPU verification.

Deploy with the frozen source/input environment used by modal_campaign.py.
The workspace net spend cap must be zero. This uses no persistent Volume.
Stop the old deployment before replacing it: the receiver is a single writer.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

import modal

if os.environ.get('TERN_MODAL_CAMPAIGN_IMAGE'):
    image = modal.Image.from_id(os.environ['TERN_MODAL_CAMPAIGN_IMAGE'])
else:
    from scripts.webgpu_train.modal_campaign import image

# Presentation-only releases reuse the qualified campaign image and identity.
# Only HTML is overlaid. The trainer scripts, Wasm, Python service, model and
# evaluator remain those of the qualified image. The web entrypoint below
# serves the new landing page without changing the campaign handler.
if modal.is_local() and os.environ.get('TERN_MODAL_CAMPAIGN_IMAGE'):
    image = modal.Image.from_id(os.environ['TERN_MODAL_CAMPAIGN_IMAGE'])
    for filename in ('public.html', 'llm.html', 'train_llm.html'):
        image = image.add_local_file(
            Path(os.environ['TERN_MODAL_SOURCE']) / 'crowd/static' / filename,
            '/opt/ternary/crowd/static/' + filename, copy=True)

app = modal.App('tern-m5c-public-pilot')
# Recovery changes affect only the HTTP receiver. The private verifier keeps
# its qualified image, binaries, model inputs and evaluation dependencies.
web_image = image
if modal.is_local() and os.environ.get('TERN_MODAL_SERVING_SOURCE'):
    for filename in ('cloud_startup.py', 'cloud_serving.py', 'cloud_restore.py'):
        web_image = web_image.add_local_file(
            Path(os.environ['TERN_MODAL_SERVING_SOURCE']) / 'scripts/webgpu_train' / filename,
            '/opt/ternary/scripts/webgpu_train/' + filename, copy=True)
state = modal.Dict.from_name('tern-m5c-public-pilot-dec01', create_if_missing=True)
NAMESPACE = 'm5c-dec01-pilot-v1'


@app.function(image=image, gpu='T4', cpu=2, memory=32768, timeout=1800,
              max_containers=1, retries=0, scaledown_window=2)
def verify(namespace: str, request_pin: str):
    from crowd import agent_package as P
    from scripts.webgpu_train.cloud_artifacts import Artifacts, pin
    if namespace != NAMESPACE: raise ValueError('unknown pilot namespace')
    pin(request_pin)
    prefix = namespace + '/result/' + request_pin
    if state.contains(prefix): return {'cached':True}
    request = state[namespace + '/request/' + request_pin]
    if P.digest(request) != request_pin: raise ValueError('private request pin differs')
    if not state.put(namespace + '/claim/' + request_pin, {'started_at':time.time()}, skip_if_exists=True):
        return {'already_claimed':True}
    artifacts = Artifacts(state, namespace)
    result = {}
    with tempfile.TemporaryDirectory(prefix='tern-verify-') as temporary:
        work = Path(temporary)
        try:
            snapshot = work / 'snapshot'
            artifacts.restore(request['receiver'], snapshot)
            package = Path('/campaign/package')
            if request['checkpoint']:
                package = work / 'package'
                artifacts.restore(request['checkpoint'], package)
            request_file = work / 'request.json'; request_file.write_bytes(P.canonical(request))
            output = work / 'output'; output.mkdir()
            sys.path.insert(0,'/opt/ternary/scripts')
            from native_qualification_guard import run
            env = {**os.environ, 'TERN_DEVICE':'gpu','TERN_THREADS':'1','TERN_GPU_LOG':'1',
                'TERN_GPU_RESIDENT':'0','TERN_GPU_BATCH_MB':'64','TERN_GPU_POOL_MB':'0',
                'TERN_GC_MAX_MB':'128','TERN_H2_LOW_MEMORY':'1','OMP_NUM_THREADS':'1',
                'TERN_GPU_EVIDENCE_LOG':str(output / 'gpu-evidence.jsonl')}
            code = run([sys.executable,'-m','scripts.webgpu_train.cloud_verify','/campaign',
                str(snapshot),str(package),str(request_file),str(output)], work / 'guard',
                seconds=1200,rss_mib=20000,environment=env,
                lease='private two-shard public pilot verification; exact replay, merge and unchanged gate')
            guard = json.loads((work / 'guard/execution.json').read_text())
            value = json.loads((output / 'result.json').read_text()) if (output / 'result.json').is_file() else None
            evidence = output / 'gpu-evidence.jsonl'
            launches = [json.loads(line) for line in evidence.read_text().splitlines()] if evidence.exists() else []
            result = dict(guard=guard,result=value,checkpoint=None,gpu_operations=launches,
                kernel_launches=sum(row['kernel_launches'] for row in launches))
            if code == 0 and value and value['outcome']['promoted']:
                P.check_package(output / 'candidate', value['outcome']['active_package_id'])
                result['checkpoint'] = artifacts.save(output / 'candidate')
            result['logs'] = artifacts.save(work / 'guard')
        except Exception as error:
            result = dict(error=f'{type(error).__name__}: {error}', **result)
        # Only this private verifier publishes the result key. No public route
        # accepts receipts, gate decisions, checkpoint pins or promotion commands.
        state[prefix] = result
    return {'completed':bool(result.get('result',{}).get('completed')) if result.get('result') else False,
            'error':result.get('error')}


@app.function(image=web_image, cpu=2, memory=12288, timeout=600,
              max_containers=1, scaledown_window=60)
@modal.concurrent(max_inputs=16)
# Open HTTP immediately; checkpoint recovery runs behind responsive status.
@modal.web_server(8000, startup_timeout=120)
def web():
    from http.server import ThreadingHTTPServer
    from scripts.webgpu_train.cloud_startup import Startup, public_handler
    os.chdir('/opt/ternary')
    work = Path(tempfile.mkdtemp(prefix='tern-public-')) / 'receiver'
    service = Startup('/campaign',work,state,NAMESPACE,
                      lambda namespace,pin: verify.spawn(namespace,pin).object_id)
    server = ThreadingHTTPServer(('0.0.0.0',8000),public_handler(service,'/opt/ternary/crowd/static'))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    service.start()
