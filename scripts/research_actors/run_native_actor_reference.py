"""Exclusive lease only: read-only full next6 LT.forward parity, no updates."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from ternary.paths import BUILD
from tfs.native import file_sha256

p = Path(sys.argv[1]) if len(sys.argv) > 1 else BUILD/'stage1/native_actor_v6_reference'
m = json.loads((p/'staging.json').read_text())
assert m['version'] == 1 and m['training_authorized'] is False
assert not (p/'execution.json').exists(), 'preserve terminal attempt; stage a fresh directory'
for name, digest in m['files'].items():
    assert file_sha256(p/name) == digest, name
source = Path(m['source'])
assert file_sha256(source/'staging.json') == m['source_staging_sha256']
assert file_sha256(source/'verified.json') == m['source_verified_sha256']
assert file_sha256(Path(m['base'])/'cfg.npy') == m['base_cfg_sha256']
for name, digest in m['latent_files'].items():
    assert file_sha256(Path(m['latent'])/name) == digest, name
for record in m['records']:
    for name, digest in record['native_files'].items():
        assert file_sha256(Path(record['native_prefix']+'.'+name+'.npy')) == digest

def free():
    raw = subprocess.check_output(['memory_pressure', '-Q'], text=True)
    return int(raw.split('free percentage: ')[1].split('%')[0])

minimum = free()
assert minimum > 25
command = [str(p/'actor_phase_reference'), m['base'], m['latent'], str(p)]
env = {**os.environ, **m['execution_environment']}
env.pop('TERN_GPU_PIN_MB', None)
start = time.monotonic()
peak, reason = 0, None
with (p/'native.log').open('w') as log:
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        while child.poll() is None:
            minimum = min(minimum, free())
            raw = subprocess.check_output(['ps', '-axo', 'pgid=,rss='], text=True)
            rss = sum(int(row.split()[1])*1024 for row in raw.splitlines()
                      if len(row.split()) == 2 and int(row.split()[0]) == child.pid)
            peak = max(peak, rss)
            if minimum <= 25: reason = '25% free system memory floor'
            if rss > 6*1024**3: reason = '6GiB processgroup RSS bound'
            if time.monotonic()-start > 60: reason = '60s processgroup deadline'
            if reason:
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(.2)
        code = child.wait()
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
receipt = dict(returncode=code, stop_reason=reason, seconds=time.monotonic()-start,
               min_free_percent=minimum, peak_group_rss_bytes=peak, command=command,
               staging_sha256=file_sha256(p/'staging.json'), execution_environment=m['execution_environment'])
(p/'execution.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2), flush=True)
assert code == 0 and reason is None
assert 'gpu: kernel' in (p/'native.log').read_text()
records = []
for record in m['records']:
    pre = p/('capture_'+str(record['record']))
    hashes = {}
    for suffix in ('hidden', 'z'):
        actual, expected = Path(str(pre)+'.reference_'+suffix+'.npy'), Path(str(pre)+'.'+suffix+'.npy')
        np.testing.assert_array_equal(np.load(actual), np.load(expected), err_msg=str(pre)+' '+suffix)
        hashes[suffix] = file_sha256(actual)
    records.append(dict(**record, reference_sha256=hashes))
result = dict(status='passed', scope=m['scope'], records=records,
              training_authorized=False, execution=receipt)
(p/'verified.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
