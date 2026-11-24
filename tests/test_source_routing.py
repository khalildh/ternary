"""Exercise real source routing and masks without starting a model or compiler."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def probe(tmp_path, body, *args, training_helpers=False):
    path = tmp_path / 'routing_probe.tern'
    modules = 'import source_routing as Routes\n'
    if training_helpers:
        modules += 'import hybrid_int_train as HT\n'
    path.write_text(modules + body)
    env = dict(os.environ, TERN_PATH=str(ROOT / 'examples'), TERN_DEVICE='cpu', TERN_NO_GPU='1')
    return subprocess.run([sys.executable, '-m', 'tern', str(path), 'source-fixture', *map(str, args)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)


def test_selected_source_mask_and_cadence(tmp_path):
    tool = tmp_path / 'tool'
    language = tmp_path / 'language'
    for folder, values, mask in [(tool, [21, 22, 23, 24, 25], [0, 1, 0, 1, 1]),
                                 (language, [11, 12, 13, 14, 15], [1, 0, 1, 0, 1])]:
        folder.mkdir()
        np.asarray(values, dtype='<u2').tofile(folder / 'train.bin')
        np.asarray(mask, dtype='u1').tofile(folder / 'train.mask.bin')
        np.save(folder / 'train.starts.npy', np.array([0], dtype='<i8'))
    result = probe(tmp_path, '''
let a = args()
let sources = HT.src_new(a[1]+":1,"+a[2]+":1", 0, 8, 4, true)
let options = Routes.objectives("ar,mixed", 2, 1, 4)
let pool = Routes.load_pool(a[2]+"/train.starts.npy", 5, 4)
let pools = [Routes.load_pool(a[1]+"/train.starts.npy", 5, 4), pool]
let (j1, start1, rng1) = HT.src_draw(sources, pools, 1, 7)
let (j2, start2, rng2) = HT.src_draw(sources, pools, 2, rng1)
let saved = tensor([1, rng1], "int64")
let (resumed_source, resumed_start, resumed_rng) = HT.src_draw(sources, pools, saved[0]+1, saved[1])
assert(j2 == resumed_source & start2 == resumed_start & rng2 == resumed_rng, "source draw changed on resume")
print(j1, start1, rng1, j2, start2, rng2)
let selected = [Routes.sample(pool, 2147483646)]
let eligible = ints_zeros(4)
assert(-HT.src_diff_elig(options, [0], [sources.masks[0]], selected, 4, eligible, true), "AR-only source entered diffusion")
assert(-HT.src_diff_elig(options, [1], [sources.masks[1]], selected, 4, eligible, false), "diffusion outside cadence")
assert(HT.src_diff_elig(options, [1], [sources.masks[1]], selected, 4, eligible, true), "eligible language failed to route")
assert(tensor_of(eligible) == tensor([1,0,1,0], "int64"), "wrong source or shifted diffusion mask")
let tok = ints_zeros(4)
let tgt = ints_zeros(4)
assert(HT.fill_window_rows([sources.paths[1]], [sources.masks[1]], selected, 1, 4, tok, tgt) == 2, "wrong AR target count")
assert(tensor_of(tok) == tensor([11,12,13,14], "int64") & tensor_of(tgt) == tensor([-1,13,-1,15], "int64"), "wrong AR targets")
print(pool.pin)
''', tool, language, training_helpers=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[-1] == hashlib.sha256((language / 'train.starts.npy').read_bytes()).hexdigest()
    rng = 7
    expected = []
    for _ in range(2):
        source_draw = 48271 * rng % 2147483647
        rng = 48271 * source_draw % 2147483647
        expected += [int(source_draw % 131072 >= 65536), 0, rng]
    assert [int(value) for value in lines[-2].split()] == expected


def test_resume_routes_same_draws_and_rejects_changed_profile(tmp_path):
    pool = tmp_path / 'train.starts.npy'
    np.save(pool, np.array([0, 5, 12], dtype='<i8'))
    result = probe(tmp_path, '''
let a = args()
let pool = Routes.load_pool(a[1], 20, 4)
let kept = Routes.profile("ar,mixed", "1", "/language", [1,4,6,4,2,1,8,8], "span 0 8\\n", [pool.pin])
assert_list_eq(Routes.kept_options(kept), ["ar,mixed", "1", "/language"])
Routes.require_same(kept, kept)
assert(Routes.sample(pool, 48271) == 5 & Routes.sample(pool, 7) == 5 & Routes.sample(pool, 8) == 12, "start modulo changed")
Routes.require_same(kept, Routes.profile("mixed,ar", "1", "/language", [1,4,6,4,2,1,8,8], "span 0 8\\n", [pool.pin]))
''', pool)
    assert result.returncode != 0
    assert 'routed resume changed source order' in result.stderr


@pytest.mark.parametrize('values, dtype, error', [([16], '<i8', 'complete T+1'), ([0], '<f8', 'little-endian int64')])
def test_uncertified_start_shape_refused(tmp_path, values, dtype, error):
    pool = tmp_path / 'train.starts.npy'
    np.save(pool, np.array(values, dtype=dtype))
    result = probe(tmp_path, 'let pool = Routes.load_pool(args()[1], 20, 4)\n', pool)
    assert result.returncode != 0
    assert error in result.stderr


@pytest.mark.parametrize('spec, batch, expected', [('', 1, 'explicit source_objectives'),
                                                   ('ar,mixed', 2, 'requires batch=1'),
                                                   ('mixed', 1, 'one ar or mixed entry')])
def test_ambiguous_mixed_routes_refused(tmp_path, spec, batch, expected):
    result = probe(tmp_path, 'let route = Routes.objectives(args()[1], 2, parse_int(args()[2]), 4)\n', spec, batch)
    assert result.returncode != 0
    assert expected in result.stderr
