"""Exact integer baseline parity, explicit unroll/backprop, and dataset isolation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tern import intref_hybrid as IH
from triadic.looped_ffn import (LoopedTrainer, boolean_data, bool_batch,
                                integer_init, make_trainer, wider_width)


def checksum(state):
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode()); h.update(np.asarray(state[key], dtype='<i8').tobytes())
    return h.hexdigest()


@pytest.mark.parametrize('mode', ['triadic', 'swiglu', 'codegate', 'lora'])
def test_refactor_preserves_legacy_integer_training(mode):
    fixture = json.loads((Path(__file__).parent / 'fixtures/looped_ffn_legacy.json').read_text())
    cfg = IH.Cfg(32, 16, 2, 2, 4, 4, 2, 8, CQ=45, FK=int(mode == 'swiglu'))
    kwargs = {'codegate': (1, 2, 0)} if mode == 'codegate' else {'lora': 2} if mode == 'lora' else {}
    tr = IH.Trainer(cfg, integer_init(cfg, 3), seed=7, steps=10, warmup=2, **kwargs)
    rng = np.random.default_rng(9)
    losses = []
    for _ in range(3):
        x, y = rng.integers(0, cfg.V, (2, cfg.N), dtype=np.int64)
        losses.append(tr.step(x, y)['loss'])
    assert losses == fixture['cases'][mode]['losses']
    assert checksum(tr.state()) == fixture['cases'][mode]['state_sha256']


def test_one_iteration_matches_current_outputs_gradients_and_updates():
    a = make_trainer('current', dim=16, width=4, batch=2, length=8, steps=10)
    b = make_trainer('loop1', dim=16, width=4, batch=2, length=8, steps=10)
    rng = np.random.default_rng(4)
    for _ in range(3):
        x, y = rng.integers(0, 256, (2, 16), dtype=np.int64)
        assert a.step(x, y) == b.step(x, y)
        np.testing.assert_array_equal(a.last['f']['logits'], b.last['f']['logits'])
        for key in a.last['G']:
            np.testing.assert_array_equal(a.last['G'][key], b.last['G'][key])
        assert checksum(a.state()) == checksum(b.state())


@pytest.mark.parametrize('iterations', [2, 4])
def test_loop_matches_explicit_unroll_and_summed_shared_gradients(iterations):
    tr = make_trainer(f'loop{iterations}', dim=16, width=4, batch=2, length=8)
    current = make_trainer('current', dim=16, width=4, batch=2, length=8)
    rng = np.random.default_rng(11)
    x = rng.integers(-65536, 65536, (16, 16), dtype=np.int64)
    tape = {}; got = tr._ffn_forward(tape, 0, x)
    state = x; local = []
    for _ in range(iterations):
        item = {}; full = current._ffn_forward(item, 0, state)
        state = IH.clampc(state + IH.rshr((full-state)*tr.alpha_q16, 16), IH.I32MAX)
        local.append(item)
    np.testing.assert_array_equal(got, state)
    assert not np.array_equal(tape['loop_tape'][0]['p'], tape['loop_tape'][1]['p'])
    upstream = rng.integers(-100000, 100000, x.shape, dtype=np.int64)
    ctr = lambda j, w: 256 + 2*j + w
    g = {}; got_dx = tr._ffn_backward(g, tape, 0, upstream, 1 << 32, ctr, True, 0, 1, IH.sqd(16))
    dx = upstream; all_grads = []
    for r in reversed(range(iterations)):
        one = {}; scaled = IH.rshr(dx*tr.alpha_q16, 16)
        dx_branch = current._ffn_backward(one, local[r], 0, scaled,
                                         (1 << 32)+(r << 40), ctr, True, 0, 1, IH.sqd(16))
        dx = IH.satc(dx + dx_branch-scaled); all_grads.append(one)
    np.testing.assert_array_equal(got_dx, dx)
    for key in g:
        np.testing.assert_array_equal(g[key], IH.satc(sum(one[key] for one in all_grads)))
    assert any(not np.array_equal(g[k], all_grads[0][k]) for k in g)
    assert sum(s.P.size for s in tr.st.values()) == sum(s.P.size for s in current.st.values())
    assert all(np.asarray(v).dtype.kind in 'iuO' for v in g.values())


def test_width_matching_and_common_initialization():
    assert wider_width(16, 2) == 23
    assert wider_width(16, 4) == 33
    for k in (2, 4):
        f = wider_width(16, k)
        assert abs((f*f+2*f)/(k*(16*16+32))-1) < .003
    a = make_trainer('current'); b = make_trainer('wide4')
    for key in a.params():
        if not key.startswith(('0.xy', '0.C')):
            np.testing.assert_array_equal(a.params()[key], b.params()[key])


def test_boolean_splits_balanced_disjoint_and_labels_correct():
    data = boolean_data(per_label=16)
    seen = set()
    for name, rows in data.items():
        prompts = {r[0] for r in rows}
        assert len(prompts) == len(rows) and not seen.intersection(prompts)
        seen.update(prompts)
        for depth in {r[2] for r in rows}:
            labels = [r[1] for r in rows if r[2] == depth]
            assert labels.count('0') == labels.count('1')
        for prompt, answer, _ in rows:
            bits, expr = prompt[:-1].split(':')
            # Independent recursive parser, no execution of generated strings.
            def parse(pos):
                if expr[pos] != '(':
                    return int(bits[ord(expr[pos])-97]), pos+1
                left, at = parse(pos+1); op = expr[at]
                right, at = parse(at+1)
                assert expr[at] == ')'
                return {'&': left & right, '|': left | right, '^': left ^ right}[op], at+1
            value, end = parse(0)
            assert end == len(expr) and str(value) == answer
    x, y = bool_batch(data['test'][:2], 2, 72)
    assert (y >= 0).sum() == 2 and set(y[y >= 0]) <= {48, 49}


def test_invalid_iterations():
    cfg = IH.Cfg(32, 16, 1, 2, 4, 4, 1, 8)
    with pytest.raises(ValueError): LoopedTrainer(cfg, integer_init(cfg, 0), iterations=3)


@pytest.mark.parametrize('iterations', [2, 4])
def test_integer_tapes_and_reproducible_shared_weight_updates(iterations):
    a = make_trainer(f'loop{iterations}', dim=16, width=4, batch=2, length=8, steps=10)
    b = make_trainer(f'loop{iterations}', dim=16, width=4, batch=2, length=8, steps=10)
    before = {n: a.st[n].P.copy() for n in ('0.xy', '0.C')}

    def check_arrays(value):
        if isinstance(value, np.ndarray):
            assert value.dtype.kind in 'biuO', value.dtype
            if value.dtype.kind == 'O':
                assert all(isinstance(v, (int, np.integer)) for v in value.flat)
        elif isinstance(value, dict):
            for v in value.values(): check_arrays(v)
        elif isinstance(value, (tuple, list)):
            for v in value: check_arrays(v)

    rng = np.random.default_rng(8)
    for _ in range(3):
        x, y = rng.integers(0, 256, (2, 16), dtype=np.int64)
        assert a.step(x, y) == b.step(x, y)
        assert checksum(a.state()) == checksum(b.state())
        check_arrays(a.last)
        check_arrays(a.state())
    assert all(not np.array_equal(a.st[n].P, before[n]) for n in before)
    # Iteration seeds must actually separate the reference's 32-bit draw keys.
    keys = [IH.B.prng_key((1 << 32) + (r << 40), 256) for r in range(iterations)]
    assert len(set(keys)) == iterations
