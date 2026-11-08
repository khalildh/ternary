"""Seal read-only LT.forward parity inputs from genuine executor captures.

This offline harness only copies/reshapes saved native arrays and compiles Tern;
it neither authorizes actions nor creates training examples or model outputs.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from tern.compiler import build
from ternary.paths import BUILD, ROOT
from tfs.native import file_sha256
from scripts.research_actors.verify_native_actor import verify


source = Path(sys.argv[1]) if len(sys.argv) > 1 else BUILD/'stage1/native_actor_v6'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else BUILD/'stage1/native_actor_v6_reference'
assert not out.exists() or not any(out.iterdir()), 'fresh reference directory required'
proof = verify(source)
staging = json.loads((source/'staging.json').read_text())
assert proof['status'] == 'passed' and len(proof['phases']) == 4
out.mkdir(parents=True, exist_ok=True)
records = []
origins = []
for i, phase in enumerate(proof['phases']):
    tick = phase['tick']
    prefix = str(source/'coordination/actual')+'.phase'+str(tick)
    tokens = np.load(prefix+'.tokens.npy')
    ledger = np.load(prefix+'.ledger.npy')
    z0 = np.load(prefix+'.initial_z.npy')
    z1 = np.load(prefix+'.z1.npy')
    h0, h1 = np.load(prefix+'.h0.npy'), np.load(prefix+'.h1.npy')
    auth = np.load(prefix+'.authority_input.npy')
    granted = np.load(prefix+'.authority_output.npy')
    n = len(auth)-12
    assert auth[n] == 1 and granted[n] == 1
    actor, epoch = map(int, auth[n+1:n+3])
    think = int(auth[n+3])
    assert actor == phase['actor'] and len(tokens) == phase['N'] and think not in tokens
    assert auth[n+8] == auth[n+11] == len(tokens) and auth[n+10] == 1
    assert ledger.shape == (len(tokens), 768) and z0.shape == z1.shape == (1, 768)
    assert h0.shape == h1.shape == (1, 768)
    values = dict(tokens=tokens, ledger=ledger, initial_z=z0,
                  hidden=np.concatenate((h0, h1)), z=np.concatenate((z0, z1)),
                  authority_input=auth, authority_output=granted)
    for key, value in values.items():
        np.save(out/(f'capture_{i}.{key}.npy'), value)
    # Target -1 is an intentional loss mask: this is hidden/state parity only,
    # not a phase-policy curriculum or a fabricated post-THINK decision label.
    records.append([i, actor, epoch, len(tokens), 1, -1, think, tick])
    origins.append(dict(record=i, native_tick=tick, actor=actor, epoch=epoch,
                        N=len(tokens), K=1, target=-1,
                        nonzero_initial_z=bool(np.any(z0)), nonzero_ledger=bool(np.any(ledger)),
                        native_prefix=prefix,
                        native_files={key: file_sha256(Path(prefix+'.'+key+'.npy'))
                                      for key in ('tokens', 'ledger', 'initial_z', 'h0', 'h1', 'z1',
                                                  'authority_input', 'authority_output')}))
np.save(out/'capture_index.npy', np.array(records, np.int64))
os.environ['TERN_PATH'] = str(ROOT/'examples')
src = ROOT/'examples/actor_phase_reference.tern'
build(src.read_text(), out/'actor_phase_reference', src)
environment = dict(TERN_DEVICE='gpu', TERN_GPU_LOG='1', TERN_GC_MAX_MB='256', TERN_GC_GROWTH='2',
                   TERN_THREADS='4', VECLIB_MAXIMUM_THREADS='4', OMP_NUM_THREADS='4')
manifest = dict(version=1, scope='read-only full-prefix hidden/state parity; no training authorization',
                base=staging['base'], latent=staging['latent'], decoder=staging['decoder'],
                source=str(source), source_staging_sha256=file_sha256(source/'staging.json'),
                source_verified_sha256=file_sha256(source/'verified.json'),
                base_cfg_sha256=staging['base_cfg_sha256'], latent_files=staging['latent_files'],
                records=origins, execution_environment=environment,
                resource_bounds=dict(seconds=60, processgroup_rss_bytes=6*1024**3, minimum_free_percent=25),
                files={str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob('*')) if p.is_file()},
                source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                training_authorized=False)
(out/'staging.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(dict(directory=str(out), records=records,
                     binary_sha256=manifest['files']['actor_phase_reference'],
                     staging_sha256=file_sha256(out/'staging.json')), indent=2))
