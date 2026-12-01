"""Launch one bounded full-model qualification; no public endpoint is created.

TERN_MODAL_BUNDLE=/absolute/prepared/bundle modal run \
  scripts/webgpu_train/modal_gpu.py --manifest-sha256 SHA --output result.json

Check free credits and set the workspace's net spend limit to $0 first.
"""
import json
import os
from pathlib import Path

import modal

image = modal.Image.debian_slim(python_version='3.11').apt_install(
    'clang', 'libomp-dev', 'libsimde-dev', 'procps', 'perl').pip_install('numpy==1.26.4')
# Explicit source directories exclude checkpoints, credentials, worktrees and
# unrelated experiments. No local model kernels run while staging the image.
if modal.is_local():
    # Modal imports this module from /root/modal_gpu.py inside its worker.
    # Only the client has the checkout layout and local bundle environment.
    source = Path(os.environ.get('TERN_MODAL_SOURCE', Path(__file__).resolve().parents[2])).resolve()
    bundle = Path(os.environ['TERN_MODAL_BUNDLE']).resolve()
    for directory in ('tern', 'ternary', 'crowd', 'tfs', 'grow', 'scripts'):
        image = image.add_local_dir(source / directory, '/opt/ternary/' + directory,
                                    ignore=['**/__pycache__/**', '**/*.pyc'], copy=True)
    image = image.add_local_dir(source / 'examples', '/opt/ternary/examples',
                                ignore=lambda p: p.is_file() and p.suffix != '.tern', copy=True)
    image = image.add_local_dir(bundle, '/qualification', copy=True)
image = image.env({'PYTHONPATH': '/opt/ternary'})
app = modal.App('tern-m5c-gpu-qualification')


@app.function(image=image, gpu='T4', cpu=2, memory=32768, timeout=2100,
              max_containers=1, retries=0, scaledown_window=2)
def qualify(manifest_sha256: str):
    from scripts.webgpu_train.modal_qualification import execute
    os.chdir('/opt/ternary')
    try:
        result = execute('/qualification', manifest_sha256, '/tmp/qualification-output')
    except Exception as error:
        result = {'passed': False, 'error': f'{type(error).__name__}: {error}'}
    logs = {}
    for name in ('compile.log', 'guard/stdout.log', 'guard/stderr.log'):
        path = Path('/tmp/qualification-output') / name
        if path.exists(): logs[name] = path.read_text()[-32000:]
    return {'result': result, 'logs': logs}


@app.local_entrypoint()
def main(manifest_sha256: str, output: str):
    result = qualify.remote(manifest_sha256)
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['result'], indent=2))
    if not result['result']['passed']:
        raise RuntimeError('remote qualification did not pass; inspect saved result')
