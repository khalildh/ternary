"""Build and inspect the cloud campaign; this module exposes no public routes.

TERN_MODAL_SOURCE=/frozen/source TERN_MODAL_CAMPAIGN_INPUTS=/staged/inputs \
TERN_MODAL_CAMPAIGN_PIN=SHA modal run scripts/webgpu_train/modal_campaign.py \
  --output /local/build-result.json
"""
import json
import os
from pathlib import Path

import modal

image = modal.Image.debian_slim(python_version='3.11').apt_install(
    'clang', 'libsimde-dev', 'procps', 'perl').pip_install('numpy==1.26.4')
if modal.is_local():
    source = Path(os.environ['TERN_MODAL_SOURCE']).resolve()
    inputs = Path(os.environ['TERN_MODAL_CAMPAIGN_INPUTS']).resolve()
    pin = os.environ['TERN_MODAL_CAMPAIGN_PIN']
    if len(pin) != 64 or any(c not in '0123456789abcdef' for c in pin):
        raise ValueError('invalid campaign input pin')
    for name in ('tern', 'ternary', 'crowd', 'tfs', 'grow', 'scripts'):
        image = image.add_local_dir(source / name, '/opt/ternary/' + name,
                                    ignore=['**/__pycache__/**', '**/*.pyc'], copy=True)
    image = image.add_local_dir(source / 'examples', '/opt/ternary/examples',
                                ignore=lambda p: p.is_file() and p.suffix != '.tern', copy=True)
    image = image.add_local_dir(inputs, '/campaign-inputs', copy=True)
    image = image.env({'PYTHONPATH':'/opt/ternary', 'TERN_PTX_ARCH':'sm_75'})
    image = image.run_commands('python -m scripts.webgpu_train.cloud_campaign build '
                              '/campaign-inputs ' + pin + ' /campaign')
app = modal.App('tern-m5c-campaign-build')


@app.function(image=image, cpu=1, memory=4096, timeout=180, max_containers=1, retries=0,
              scaledown_window=2)
def inspect_campaign():
    from scripts.webgpu_train.campaign_round import check_config
    from crowd import agent_package as P
    from scripts.webgpu_train.cloud_campaign import model_content_pin
    root = Path('/campaign')
    config = json.loads((root / 'campaign.json').read_text())
    check_config(root, config['campaign_id'])
    model = P.check_package(root / 'package', config['package_id'])
    return dict(config=config, replay_pins=model['replay_pins'], evaluation_pins=model['evaluation_pins'],
                model_content_sha256=model_content_pin(model),
                files=len(model['files']), bytes=sum(f['size'] for f in model['files'].values()),
                scope='Linux campaign build and immutable input validation; no browser donation or promotion')


@app.local_entrypoint()
def main(output: str):
    result = inspect_campaign.remote()
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
