"""K0 numeric helpers: direct SFT parity and byte-exact unused latent state.

This admits no new schedule/data/job profile. All fixtures run tiny native CPU.
"""
import os
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid as H, intref_hybrid_decode as HD, intref_latent as L
from tests.test_hybrid_latent_native import grouped_step, TOKENS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp('ordinarybin') / 'ordinary'
    p = subprocess.run([sys.executable, '-m', 'tern.compiler', str(ROOT / 'tests/latent_ordinary_probe.tern'),
                        '-o', str(out)], cwd=ROOT, text=True, capture_output=True, timeout=60,
                       env={**os.environ, 'TERN_PATH': str(ROOT / 'examples'), 'TERN_DEVICE': 'cpu'})
    assert p.returncode == 0, p.stdout + p.stderr
    return out


def fixture(tmp_path, etrit):
    base = grouped_step(tmp_path)
    c, _ = HD.load_params(str(base))
    if etrit:
        np.save(base / 'E.npy', (np.sign(np.load(base / 'E.npy')) * 256).astype(np.int16))
        np.save(base / 'E.e.npy', np.full(c.V, 1 << 25, np.int64))
    L.save(L.make_trit_params(c, 0, kmax=2), base)
    np.save(tmp_path / 'tokens.npy', TOKENS)
    y = np.full(len(TOKENS), -1, np.int64)
    y[2], y[4], y[-1] = 12, 40, 9
    np.save(tmp_path / 'targets.npy', y)
    return base


def invoke(binary, base, tmp_path, name, *, etrit, mode='policy', steps=4, carry=False, start=0, dense=False,
           mutate=False, expected=None, device=None):
    out = tmp_path / name; out.mkdir()
    args = [str(binary), 'ordinary-probe', str(base), str(tmp_path / 'tokens.npy'), str(tmp_path / 'targets.npy'),
            str(out), str(steps), 'mode=' + mode, f'carry={int(carry)}', f'start={start}',
            f'dense={int(dense)}', f'etrit={int(etrit)}', 'egamma=0.05', 'source=' + str(base), f'mutate={int(mutate)}']
    p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=30,
                       env={**os.environ, 'TERN_DEVICE': device or os.environ.get('TERN_K0_DEVICE', 'cpu'), 'TERN_PATH': str(ROOT / 'examples'),
                            'TERN_GC_MAX_MB': '512', 'TERN_THREADS': '4'})
    if expected is None:
        assert p.returncode == 0, p.stdout + p.stderr
    else:
        assert p.returncode != 0 and expected in p.stdout + p.stderr, p.stdout + p.stderr
        assert not (out / 'invalid/latent/meta.npy').exists()
    return out


def state_bytes(path):
    return {p.name: p.read_bytes() for p in path.iterdir() if p.is_file()}


def numeric_equal(a, b):
    files = {f.relative_to(a) for f in a.rglob('*.npy')}
    assert files == {f.relative_to(b) for f in b.rglob('*.npy')}
    for name in files:
        np.testing.assert_array_equal(np.load(a / name), np.load(b / name), err_msg=str(name))
    for name in ['latent/latent.json', 'E.tset.txt']:
        if (a / name).exists():
            assert (a / name).read_bytes() == (b / name).read_bytes()


@pytest.mark.parametrize('etrit', [False, True])
def test_k0_direct_hm_parity_masking_and_latent_bytes(binary, tmp_path, etrit):
    base = fixture(tmp_path, etrit)
    actual = invoke(binary, base, tmp_path, 'policy', etrit=etrit)
    direct = invoke(binary, base, tmp_path, 'direct', etrit=etrit, mode='direct')
    numeric_equal(actual / 'result', direct / 'result')
    # Includes every per-step hidden/readout/loss, matrix/gain gradient and the
    # distinct dense K0 nonzero-history forward/backward control after the run.
    for f in actual.glob('*.npy'):
        np.testing.assert_array_equal(np.load(f), np.load(direct / f.name), err_msg=f.name)
    latent = state_bytes(actual / 'before/latent')
    assert len(latent) == 8
    meta = np.load(actual / 'before/latent/trit.meta.npy')
    assert meta[0] == 2 and meta[1] > 0 and meta[2] > 0 and meta[5] > 0
    assert np.any(np.load(actual / 'before/latent/trit.acc.npy'))
    assert np.any(np.load(actual / 'before/latent/lat.npy'))
    for directory in ['result', 'after_dense_k0', *[f'latent_after_{i}' for i in range(1, 5)]]:
        assert state_bytes(actual / directory / 'latent') == latent
    # All ordinary visits perform real base/head updates, not a no-op probe.
    assert not np.array_equal(np.load(base / 'grp.npy'), np.load(actual / 'result/grp.npy'))
    assert any(not np.array_equal(H.w8(np.load(base / name)), H.w8(np.load(actual / 'result' / name)))
               for name in ['E.npy', 'grp.npy'])
    mask = np.load(tmp_path / 'targets.npy') < 0
    for i in range(1, 5):
        assert np.all(np.load(actual / f'step{i}.loss.npy')[mask] == 0)
        assert np.all(np.load(actual / f'step{i}.head.npy')[mask] == 0)
        assert np.all(np.load(actual / f'step{i}.groups.npy')[mask] == 0)
    hook = np.load(actual / 'saturation_hook.npy')
    ordinary = np.load(actual / 'saturation_ordinary.npy')
    assert hook[0, :2].tolist() == [0, 0] and np.all(hook[1:] == 1)
    assert np.all(ordinary == 1), 'ordinary backward must bypass zero-hook clamp derivative'


@pytest.mark.parametrize('etrit', [False, True])
def test_k0_sparse_dense_and_split_resume_keep_latent_state(binary, tmp_path, etrit):
    base = fixture(tmp_path, etrit)
    whole = invoke(binary, base, tmp_path, 'whole', etrit=etrit)
    dense = invoke(binary, base, tmp_path, 'dense', etrit=etrit, dense=True)
    first = invoke(binary, base, tmp_path, 'first', etrit=etrit, steps=2)
    resumed = invoke(binary, first / 'result', tmp_path, 'resume', etrit=etrit, steps=2, carry=True, start=2)
    numeric_equal(whole / 'result', dense / 'result')
    numeric_equal(whole / 'result', resumed / 'result')
    latent = state_bytes(whole / 'before/latent')
    for path in [first / 'result/latent', resumed / 'before/latent', resumed / 'result/latent',
                 *[dense / f'dense_{i}/latent' for i in range(1, 5)]]:
        assert state_bytes(path) == latent
    for i in [3, 4]:
        for f in whole.glob(f'step{i}.*.npy'):
            np.testing.assert_array_equal(np.load(f), np.load(resumed / f.name), err_msg=f.name)


def test_k0_save_preserves_valid_source_formatting_and_rejects_changed_u(binary, tmp_path):
    base = fixture(tmp_path, True)
    first = invoke(binary, base, tmp_path, 'first', etrit=True, steps=1)
    source = first / 'result'
    description = source / 'latent/latent.json'
    description.write_text(json.dumps(json.loads(description.read_text()), indent=3) + '\n\n')
    # A semantically identical NPY header must also retain its exact input bytes.
    p = source / 'latent/lat.npy'
    raw = bytearray(p.read_bytes())
    end = 10 + int.from_bytes(raw[8:10], 'little')
    at = raw.rfind(b' ', 10, end)
    assert at >= 10
    raw[at] = 9
    p.write_bytes(raw)
    np.testing.assert_array_equal(np.load(p), np.load(first / 'before/latent/lat.npy'))
    before = state_bytes(source / 'latent')
    resumed = invoke(binary, source, tmp_path, 'resume', etrit=True, steps=2, carry=True, start=1)
    for directory in ['before', 'result', 'latent_after_2', 'latent_after_3', 'after_dense_k0']:
        assert state_bytes(resumed / directory / 'latent') == before
    assert state_bytes(source / 'latent') == before
    invoke(binary, source, tmp_path, 'bad', etrit=True, carry=True, start=1, steps=1,
           mutate=True, expected='unchanged save accumulator mismatch')
    assert state_bytes(source / 'latent') == before


@pytest.mark.skipif(os.environ.get('TERN_LATENT_GPU') != '1', reason='requires explicit exclusive GPU lease')
def test_gpu_k0_direct_hm_latent_bytes_and_resume(binary, tmp_path, monkeypatch):
    monkeypatch.setenv('TERN_K0_DEVICE', 'gpu')
    for name, case in [('numeric', test_k0_direct_hm_parity_masking_and_latent_bytes),
                       ('resume', test_k0_sparse_dense_and_split_resume_keep_latent_state)]:
        path = tmp_path / name; path.mkdir()
        case(binary, path, True)
    path = tmp_path / 'numeric'
    cpu = invoke(binary, path / 'model/step_00001', path, 'cpu', etrit=True, device='cpu')
    numeric_equal(path / 'policy/result', cpu / 'result')
    path = tmp_path / 'formatting'; path.mkdir()
    test_k0_save_preserves_valid_source_formatting_and_rejects_changed_u(binary, path)
