"""Native exact continuation through explicit identity-preserving relocation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tests.test_hybrid_latent_buckets import ROOT, binary, fixture, run


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(path, value):
    path.write_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode())
    return sha(path)


def portable(schedule, target):
    target.mkdir()
    legacy = json.loads(schedule.read_text())
    entries = []
    locations = []
    for i, e in enumerate(legacy['buckets']):
        ident = f'explicit-bucket-{i}'  # Explicit IDs, not old path basenames.
        old = Path(e['path'])
        if not old.is_absolute():
            old = schedule.parent / old
        shutil.copytree(old, target / f'asset{i}')
        entries.append({k: e[k] for k in ('N', 'K', 'S', 'pin')} | {'id': ident})
        locations.append(dict(id=ident, path=f'asset{i}'))
    logical = target / 'logical.json'
    identity = canonical(logical, dict(version=2, kind='exact-phase-logical-schedule',
                         dataset_canonical_sha256='a' * 64, buckets=entries, order=legacy['order']))
    mapping = target / 'mapping.json'
    canonical(mapping, dict(version=1, kind='exact-phase-physical-mapping',
                           logical_schedule_sha256=identity, buckets=locations))
    return logical, mapping


def continuation_pin(source):
    inventory = 'phase-continuation-v1\n'
    for name in ['bucket.meta.npy', 'bucket.cursors.npy', 'bucket.profiles.npy',
                 'bucket.order.npy', 'policy.seeds.npy', 'schedule.pin']:
        p = source / name
        inventory += f'{name}:{p.stat().st_size}:{sha(p)}\n'
    return hashlib.sha256(inventory.encode()).hexdigest()


def receipt(source, logical, path):
    value = dict(version=1, kind='exact-phase-schedule-transition',
                 legacy_schedule_sha256=(source / 'schedule.pin').read_text().strip(),
                 logical_schedule_sha256=sha(logical),
                 source_continuation_sha256=continuation_pin(source),
                 legacy_bucket_ids=[b['id'] for b in json.loads(logical.read_text())['buckets']])
    canonical(path, value)
    return path


def invoke(binary, base, logical, mapping, out, count=1, *, transition=None,
           device='cpu', etrit=True, carry=True, cadence=100, expected=None):
    args = [str(binary), 'latent-buckets', str(base), str(base), str(logical), str(out), str(count),
            f'from_opt={int(carry)}', f'etrit={int(etrit)}', 'egamma=0.05', 'base_seed=123', 'seed=0',
            'allow_synthetic=1', f'ckpt_every={cadence}', 'mapping=' + str(mapping)]
    if transition is not None:
        args.append('transition=' + str(transition))
    p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=45,
                       env={**os.environ, 'TERN_DEVICE': device, 'TERN_GC_MAX_MB': '512', 'TERN_THREADS': '4'})
    if expected is not None:
        assert p.returncode != 0, p.stdout + p.stderr
        assert expected in p.stdout + p.stderr, p.stdout + p.stderr
        assert not list(out.glob('step_*'))
        return
    assert p.returncode == 0, p.stdout + p.stderr
    initial = int(np.load(base / 'bucket.meta.npy')[1]) if carry else 0
    return out / f'step_{initial + count}'


def equal_numeric(a, b, *, version_change=False):
    names = {p.relative_to(a) for p in a.rglob('*.npy')}
    assert names == {p.relative_to(b) for p in b.rglob('*.npy')}
    for name in names:
        x, y = np.load(a / name), np.load(b / name)
        if name.as_posix() == 'bucket.meta.npy' and version_change:
            assert x[0] == 2 and y[0] == 3
            x, y = x[1:], y[1:]
        np.testing.assert_array_equal(x, y, err_msg=str(name))
    descriptions = {p.relative_to(a) for p in a.rglob('*.tset.txt')}
    descriptions |= {Path('latent/latent.json'), Path('latent_origin.json')}
    for name in descriptions:
        assert (a / name).read_bytes() == (b / name).read_bytes(), str(name)


def inventory(path):
    return {str(p.relative_to(path)): sha(p) for p in path.rglob('*') if p.is_file()}


def prove(binary, tmp_path, device):
    base, old = fixture(tmp_path, True)
    # Distinct base/latent seeds; SRM and E/latent U are carried independently.
    first = run(binary, base, base, old, tmp_path / 'first', 3, etrit=True, device=device)
    assert np.any(np.load(first / 'latent/trit.acc.npy'))
    assert np.any(np.load(first / 'E.tacc.npy'))
    frozen = inventory(first)
    want = run(binary, first, first, old, tmp_path / 'legacy_expected', 3,
               carry=True, etrit=True, device=device)
    logical, mapping = portable(old, tmp_path / 'relocated')
    transition = receipt(first, logical, tmp_path / 'transition.json')
    old_bytes = old.read_bytes()
    shutil.rmtree(tmp_path / 'data0'); shutil.rmtree(tmp_path / 'data1')
    # Three transitions with NO intermediate checkpoint; old paths no longer exist.
    actual = invoke(binary, first, logical, mapping, tmp_path / 'portable', 3,
                    transition=transition, device=device)
    equal_numeric(want, actual, version_change=True)
    assert inventory(first) == frozen and old.read_bytes() == old_bytes
    assert (actual / 'schedule.json').read_bytes() == logical.read_bytes()
    assert (actual / 'schedule.pin').read_text() == sha(logical) + '\n'
    assert (actual / 'schedule.legacy.json').read_bytes() == old_bytes
    assert (actual / 'schedule.transition.json').read_bytes() == transition.read_bytes()
    assert len(list(actual.parent.glob('step_*'))) == 1
    # Re-root the complete mapping package: both raw pins remain identical.
    other = tmp_path / 'another_root'
    shutil.copytree(logical.parent, other)
    resumed = invoke(binary, actual, other / logical.name, other / mapping.name,
                     tmp_path / 'resumed', 2, device=device)
    whole = invoke(binary, first, logical, mapping, tmp_path / 'whole', 5,
                   transition=transition, device=device)
    equal_numeric(whole, resumed)
    assert (resumed / 'schedule.mapping.pin').read_bytes() == (actual / 'schedule.mapping.pin').read_bytes()
    assert (resumed / 'schedule.transition.json').read_bytes() == transition.read_bytes()
    # Sparse cadence is independent of synchronization performed by save_state.
    dense = invoke(binary, first, logical, mapping, tmp_path / 'dense', 3,
                   transition=transition, device=device, cadence=1)
    equal_numeric(actual, dense)
    if device == 'gpu':
        cpu = invoke(binary, first, logical, mapping, tmp_path / 'cpu', 3,
                     transition=transition, device='cpu')
        equal_numeric(actual, cpu)
    # No claim that all optimizer families have the same counter: trit E does
    # not run its SRM update. E-U and latent U have separate legitimate offsets.
    np.testing.assert_array_equal(np.load(actual / 'E.ct.npy'), np.load(first / 'E.ct.npy'))
    assert np.load(actual / 'E.tst.npy')[0] == np.load(first / 'E.tst.npy')[0] + 3
    assert np.load(actual / 'latent/trit.meta.npy')[0] == np.load(first / 'latent/trit.meta.npy')[0] + 3


def test_cpu_portable_transition_exact(binary, tmp_path):
    prove(binary, tmp_path, 'cpu')


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU') != '1', reason='requires explicit single-job GPU lease')
def test_gpu_portable_transition_exact(binary, tmp_path):
    prove(binary, tmp_path, 'gpu')


def test_v2_fresh_and_mapping_layout_change(binary, tmp_path):
    base, old = fixture(tmp_path, True)
    expected = run(binary, base, base, old, tmp_path / 'legacy', 4, etrit=True)
    logical, mapping = portable(old, tmp_path / 'portable_data')
    actual = invoke(binary, base, logical, mapping, tmp_path / 'new', 4, carry=False)
    equal_numeric(expected, actual, version_change=True)
    spec = json.loads(mapping.read_text())
    shutil.move(mapping.parent / 'asset0', mapping.parent / 'different_layout')
    spec['buckets'][0]['path'] = 'different_layout'
    canonical(mapping, spec)
    # A new protected job may pin this mapping independently of schedule identity.
    next_step = invoke(binary, actual, logical, mapping, tmp_path / 'layout_resume')
    assert (actual / 'schedule.pin').read_bytes() == (next_step / 'schedule.pin').read_bytes()
    assert (actual / 'schedule.mapping.pin').read_bytes() != (next_step / 'schedule.mapping.pin').read_bytes()
    assert (actual / 'schedule.mapping.json').read_bytes() != mapping.read_bytes()


def test_readonly_interpreter_native_transition_parity(binary, tmp_path):
    base, old = fixture(tmp_path, True)
    saved = run(binary, base, base, old, tmp_path / 'first', 1, etrit=True)
    logical, mapping = portable(old, tmp_path / 'portable')
    trans = receipt(saved, logical, tmp_path / 'transition.json')
    probe = ROOT / 'tests/latent_schedule_portable_probe.tern'
    env = {**os.environ, 'TERN_PATH': str(ROOT / 'examples'), 'TERN_DEVICE': 'cpu', 'TERN_THREADS': '4'}
    compiled = tmp_path / 'portable_probe'
    p = subprocess.run([sys.executable, '-m', 'tern.compiler', str(probe), '-o', str(compiled)],
                       cwd=ROOT, env=env, text=True, capture_output=True, timeout=45)
    assert p.returncode == 0, p.stdout + p.stderr
    args = ['portable-check', str(base), str(logical), str(mapping), str(saved), str(trans)]
    outputs = []
    for command in [[sys.executable, '-m', 'tern', str(probe)], [str(compiled)]]:
        p = subprocess.run(command + args, cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
        assert p.returncode == 0, p.stdout + p.stderr
        outputs.append(p.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0].startswith(sha(logical) + ' ' + sha(mapping))


@pytest.mark.parametrize('change,why', [
    ('abs', 'relative path'), ('dot', 'dot/empty path'), ('backslash', 'relative path'),
    ('duplicate_id', 'duplicate/invalid ID'), ('missing_id', 'bounds'),
    ('extra_key', 'object keys'), ('duplicate_key', 'duplicate/unknown key'),
    ('wrong_logical_pin', 'logical pin mismatch'), ('symlink_dir', 'symlink'),
    ('symlink_file', 'symlink'), ('dangling_sidecar', 'symlink'),
    ('data_byte', 'bucket pin mismatch'), ('sidecar', 'bucket pin mismatch'),
])
def test_mapping_rejections_before_update(binary, tmp_path, change, why):
    base, old = fixture(tmp_path, True)
    logical, mapping = portable(old, tmp_path / 'portable')
    spec = json.loads(mapping.read_text())
    entry = spec['buckets'][0]
    if change == 'abs': entry['path'] = str(mapping.parent / 'asset0')
    elif change == 'dot': entry['path'] = './asset0'
    elif change == 'backslash': entry['path'] = 'bad\\asset0'
    elif change == 'duplicate_id': spec['buckets'][1]['id'] = entry['id']
    elif change == 'missing_id': spec['buckets'].pop()
    elif change == 'extra_key': spec['surprise'] = 1
    elif change == 'wrong_logical_pin': spec['logical_schedule_sha256'] = 'b' * 64
    elif change == 'symlink_dir':
        shutil.move(mapping.parent / 'asset0', mapping.parent / 'real')
        (mapping.parent / 'asset0').symlink_to('real', target_is_directory=True)
    elif change == 'symlink_file':
        p = mapping.parent / 'asset0/tokens.npy'; p.rename(p.with_suffix('.actual'))
        p.symlink_to('tokens.actual')
    elif change == 'dangling_sidecar':
        (mapping.parent / 'asset0/phase_metadata.jsonl').symlink_to('missing')
    elif change == 'data_byte':
        p = mapping.parent / 'asset0/tokens.npy'; value = np.load(p); value[0, 1] = 4; np.save(p, value)
    elif change == 'sidecar': (mapping.parent / 'asset0/phase_metadata.jsonl').write_text('{}\n')
    canonical(mapping, spec)
    if change == 'duplicate_key':
        raw = mapping.read_text().replace('"version":1', '"kind":"duplicate"')
        mapping.write_text(raw)
    invoke(binary, base, logical, mapping, tmp_path / 'bad', carry=False, expected=why)


@pytest.mark.parametrize('change,why', [
    ('absent', 'requires transition'), ('ids', 'explicit ID order'),
    ('cursor', 'continuation inventory'), ('seed', 'seed vector mismatch'),
    ('legacy_pin', 'legacy pin mismatch'), ('order', 'transition order mismatch'),
])
def test_transition_rejections(binary, tmp_path, change, why):
    base, old = fixture(tmp_path, True)
    first = run(binary, base, base, old, tmp_path / 'first', 1, etrit=True)
    logical, mapping = portable(old, tmp_path / 'portable')
    trans = receipt(first, logical, tmp_path / 'transition.json')
    value = json.loads(trans.read_text())
    if change == 'absent': trans = None
    elif change == 'ids': value['legacy_bucket_ids'].reverse()
    elif change == 'cursor':
        p = first / 'bucket.cursors.npy'; a = np.load(p); a[1] = 1; np.save(p, a)
    elif change == 'seed':
        np.save(first / 'policy.seeds.npy', np.array([999, 0], np.int64))
    elif change == 'legacy_pin': value['legacy_schedule_sha256'] = 'a' * 64
    elif change == 'order':
        spec = json.loads(logical.read_text()); spec['order'].reverse(); canonical(logical, spec)
        ms = json.loads(mapping.read_text()); ms['logical_schedule_sha256'] = sha(logical); canonical(mapping, ms)
        value['logical_schedule_sha256'] = sha(logical)
    if trans is not None: canonical(trans, value)
    invoke(binary, first, logical, mapping, tmp_path / 'bad', transition=trans, expected=why)


@pytest.mark.parametrize('change,why', [
    ('unknown_top', 'object keys'), ('unknown_entry', 'object keys'),
    ('duplicate_top', 'duplicate/unknown key'), ('duplicate_entry', 'duplicate/unknown key'),
    ('duplicate_id', 'duplicate/missing ID'),
])
def test_logical_schema_rejections(binary, tmp_path, change, why):
    base, old = fixture(tmp_path, True)
    logical, mapping = portable(old, tmp_path / 'portable')
    spec = json.loads(logical.read_text())
    if change == 'unknown_top': spec['locator'] = '/old/path'
    elif change == 'unknown_entry': spec['buckets'][0]['path'] = '/old/path'
    elif change == 'duplicate_id': spec['buckets'][1]['id'] = spec['buckets'][0]['id']
    canonical(logical, spec)
    if change == 'duplicate_top':
        logical.write_text(logical.read_text().replace('"dataset_canonical_sha256":"' + 'a' * 64 + '"', '"kind":"duplicate"'))
    elif change == 'duplicate_entry':
        logical.write_text(logical.read_text().replace('"N":6', '"K":6'))
    ms = json.loads(mapping.read_text()); ms['logical_schedule_sha256'] = sha(logical); canonical(mapping, ms)
    invoke(binary, base, logical, mapping, tmp_path / 'bad', carry=False, expected=why)


def test_logical_raw_bytes_are_resume_identity(binary, tmp_path):
    base, old = fixture(tmp_path, True)
    logical, mapping = portable(old, tmp_path / 'portable')
    saved = invoke(binary, base, logical, mapping, tmp_path / 'first', carry=False)
    logical.write_bytes(logical.read_bytes() + b'\n')
    ms = json.loads(mapping.read_text()); ms['logical_schedule_sha256'] = sha(logical); canonical(mapping, ms)
    invoke(binary, saved, logical, mapping, tmp_path / 'changed', expected='schedule pin mismatch')


@pytest.mark.parametrize('missing', ['E.tacc.npy', 'E.r2hi.npy', 'grp.npy', 'gf.m.npy'])
def test_missing_authoritative_state_refuses_restart(binary, tmp_path, missing):
    base, old = fixture(tmp_path, True)
    saved = run(binary, base, base, old, tmp_path / 'first', 1, etrit=True)
    logical, mapping = portable(old, tmp_path / 'portable')
    trans = receipt(saved, logical, tmp_path / 'transition.json')
    (saved / missing).unlink()
    invoke(binary, saved, logical, mapping, tmp_path / 'bad', transition=trans, expected='missing')
