"""The out-of-range repair loop (docs/reglu_selfimprove.md): the split, the fuzzer against tern's rand32, the
compiled-skill labeler against the Python teacher, the spec trainer against the native one, chunked training, and the
checked arithmetic's faults collected into dom. Tests needing the agent's local artifacts (build/reglu_selfimprove)
skip without them."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tfs import reglu_selfimprove_spec as S

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / 'build' / 'reglu_selfimprove'
ENV = {**os.environ, 'TERN_NO_GPU': '1', 'TERN_DEVICE': 'cpu', 'TERN_THREADS': '2'}
need = pytest.mark.skipif(not (B / 'agent_data' / 'skill').exists() or not (B / 'agent_step06000').exists(),
                          reason='the agent checkpoint and data (build/reglu_selfimprove) are local artifacts')


def test_split_pinned_and_disjoint():
    sp = S.split()
    assert S.split_sha().startswith('a8401bf9076b52aa')
    assert [len(sp[k]) for k in ('sealed', 'dev', 'train')] == [60, 12, 48]
    assert not set(sp['sealed']) & set(sp['dev']) and not set(sp['sealed']) & set(sp['train'])
    assert not set(sp['dev']) & set(sp['train'])
    assert {tuple(sorted((a, b))) for _, a, b, _ in S.sealed_primary()} <= set(sp['sealed'])
    assert {x for p in sp['train'] for x in p} >= set(range(16, 31))
    assert len(S.sealed_primary()) == 60 and len(S.sealed_fresh()) == 48 and len(S.inrange_dev()) == 96


def test_fuzzer_is_terns_rand32(tmp_path):
    from tfs import reglu_selfimprove_loop as L
    prog = tmp_path / 'r.tern'
    prog.write_text('for s in 0..3 {\n    let t = ""\n    for v in to_ints(rand32([8], 141 + 1048576 * 1024, s + 1)) { t = t + format("{} ", v) }\n'
                    '    print(t)\n}\n')
    out = subprocess.run([sys.executable, '-m', 'tern', str(prog)], cwd=ROOT, env=ENV, capture_output=True,
                         text=True, check=True).stdout.split('\n')
    for s in range(3):
        assert out[s].split() == [str(v) for v in L.fuzz_draws(L.fuzz_seed(10, 1024), s)]


@need
def test_labeler_equals_teacher():
    from tfs import reglu_selfimprove_loop as L
    table, lab = L.repair_table(), L.Labeler()
    ct, cg, cs = (np.load(B / 'ood_train' / f'train.{k}.npy') for k in ('tokens', 'targets', 'shifts'))
    assert len(table) == len(ct) // 2 == 1152
    for q in range(0, len(table), 7):
        for m, (a, b, c) in enumerate(lab.rows(*table[q])):
            assert np.array_equal(a, ct[2 * q + m]) and np.array_equal(b, cg[2 * q + m]) and \
                np.array_equal(c, cs[2 * q + m])


@need
@pytest.mark.skipif(not (B / 'train').exists(), reason='the native driver is compiled into build/reglu_selfimprove')
def test_native_chunks_and_spec(tmp_path):
    from tfs import reglu_selfimprove_loop as L
    from tfs import reglu_selfimprove_ref as R
    lab, table = L.Labeler(), L.repair_table()
    buf = tmp_path / 'buf'
    L.write_buffer(buf, L.fuzz_seed(10), 0, 2, lab, table)
    whole = L.train(L.START, tmp_path / 'a', 10, 0, 2, L.fuzz_seed(10), buf, dump=tmp_path / 'd')
    L.write_buffer(tmp_path / 'b1', L.fuzz_seed(10), 1, 2, lab, table)
    part = L.train(tmp_path / 'a' / 'step_06001', tmp_path / 'c', 10, 1, 2, L.fuzz_seed(10), tmp_path / 'b1')
    assert part[2] == whole[2]
    L.lockstep(L.START, tmp_path / 'a' / 'step_06001', tmp_path / 'd', 0, 10)
    tr = R.load_trainer(tmp_path / 'a' / 'step_06002', seed=10)
    assert tr.t == L.T0 + 2


def test_checked_faults_into_dom(tmp_path):
    from tern import intref_hybrid as H
    from tfs import lower_arithmetic as LA
    from tfs.arithmetic_circuits import export, load
    from tfs.tensor_recurrence import Graph
    src = Graph()
    x = src.state('x', np.zeros((2, 8), np.int64))
    q = src.op('quant', x)
    src.outputs = {'x': x}
    src.observers = {'q': src.op('tuple_item', q, index=0), 'a': src.op('tuple_item', q, index=1)}
    plain = LA.lower(src, load(export(tmp_path / 'plain')))
    checked = LA.lower(src, load(export(tmp_path / 'checked', round_bits=63, checked=True)))
    assert 'dom' not in plain.initial and 'dom' in checked.initial
    rng = np.random.default_rng(5)
    for _ in range(5):
        v = rng.integers(-(1 << 30), 1 << 30, (2, 8))
        s1, o1 = plain({'x': v})
        s2, o2 = checked({'x': v, 'dom': np.zeros(1, np.int64)})
        q8, a = H.quant(v)
        assert np.array_equal(o1['q'], q8) and np.array_equal(o2['q'], q8) and np.array_equal(o2['a'], a)
        assert int(s2['dom'][0]) == 0
