"""Private runtime rebind preserving approved checkpoint file identities.

Run without --commit to inspect the exact proposed metadata change. Stop the
public receiver before committing with the same authenticated journal pin.
No training update or quality decision is authorized by this tool.
"""
import json
import os
from pathlib import Path

import modal

image = (modal.Image.from_id(os.environ['TERN_REBIND_IMAGE']) if modal.is_local()
         else modal.Image.debian_slim(python_version='3.11'))
app = modal.App('tern-m5c-runtime-rebind')
store = modal.Dict.from_name('tern-m5c-public-pilot-dec01')
NAMESPACE = 'm5c-dec01-pilot-v1'


@app.function(image=image, cpu=1, memory=4096, timeout=300,
              max_containers=1, retries=0, scaledown_window=2)
def rebind(old, expected, commit=False):
    import copy
    from crowd import agent_package as P
    from scripts.webgpu_train.cloud_campaign import model_content_pin, rebind_completed_checkpoint
    from scripts.webgpu_train.cloud_artifacts import Artifacts, canonical, digest

    root = Path('/campaign')
    config = json.loads((root / 'campaign.json').read_text())
    initial = P.check_package(root / 'package', config['package_id'])
    new = dict(config=config, replay_pins=initial['replay_pins'],
               evaluation_pins=initial['evaluation_pins'],
               model_content_sha256=model_content_pin(initial))
    journal = store[NAMESPACE + '/journal']
    # Operational journals include floating-point timings and telemetry; they
    # are not integer-only browser contracts.
    if digest(canonical(journal)) != expected:
        raise ValueError('journal changed before runtime rebind')
    artifacts = Artifacts(store, NAMESPACE)
    manifest = artifacts.manifest(journal['checkpoint'])
    row = manifest['files'][P.MANIFEST]
    if row['size'] > 4 << 20:
        raise ValueError('checkpoint metadata exceeds budget')
    raw = b''.join(store[artifacts.key('chunk', sha)] for sha in row['chunks'])
    if len(raw) != row['size'] or digest(raw) != row['sha256']:
        raise ValueError('checkpoint metadata differs')
    active = json.loads(raw)
    if set(manifest['files']) != set(active['files']) | {P.MANIFEST}:
        raise ValueError('checkpoint inventory differs')
    for name, info in active['files'].items():
        if any(info[key] != manifest['files'][name][key] for key in ('size', 'sha256')):
            raise ValueError('checkpoint file identity differs')

    rebound = copy.deepcopy(active)
    rebound.update(replay_pins=new['replay_pins'], evaluation_pins=new['evaluation_pins'])
    rebound.pop('package_id')
    rebound['package_id'] = P.digest(rebound)
    raw = canonical(rebound) + b'\n'
    if len(raw) > 4 << 20:
        raise ValueError('rebound metadata exceeds budget')
    updated = copy.deepcopy(manifest)
    updated['bytes'] += len(raw) - row['size']
    updated['files'][P.MANIFEST] = dict(size=len(raw), sha256=digest(raw), chunks=[digest(raw)])
    artifact_raw = canonical(updated)
    checkpoint = digest(artifact_raw)
    proposed = rebind_completed_checkpoint(journal, old, new, active, rebound, checkpoint)
    evidence = dict(old_journal_sha256=expected, new_journal_sha256=digest(canonical(proposed)),
                    old_package_id=active['package_id'], new_package_id=rebound['package_id'],
                    old_checkpoint=journal['checkpoint'], new_checkpoint=checkpoint,
                    unchanged_files=len(active['files']), round=journal['round'],
                    history_count=len(journal['history']), committed=False, new_identity=new)
    if commit:
        # Preserve every old chunk and artifact. Publish the replacement metadata
        # first; the one journal write is the only active-state transition.
        artifacts.put_bytes(raw)
        store[artifacts.key('manifest', checkpoint)] = artifact_raw
        if digest(canonical(store[NAMESPACE + '/journal'])) != expected:
            raise ValueError('receiver still writing; do not commit')
        store[NAMESPACE + '/runtime-rebind/' + P.digest(evidence)] = evidence
        store[NAMESPACE + '/journal'] = proposed
        if store[NAMESPACE + '/journal'] != proposed:
            raise ValueError('journal readback mismatch')
        evidence['committed'] = True
    return evidence


@app.local_entrypoint()
def main(old_identity: str, expected: str, output: str, commit: bool = False):
    result = rebind.remote(json.loads(Path(old_identity).read_text()), expected, commit)
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
