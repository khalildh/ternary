"""The verified self-training loop, step 2b (tfs/selftrain2*.py, docs/verified_selftrain.md "Step 2b: the hybrid in
the loop"): the split, fuzzer v2, tool and serializer against calc's spec and the tern reference; the whole clocked
circuit (fuzz -> tool -> buffer -> the integer hybrid's training step on a candidate copy) against the reference loop
composed from intref_hybrid's Trainer, tick by tick, through the judge's confirmation instances and adoption writes;
the two-tier judge."""
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import calc as C
from tfs import selftrain2 as L2
from tfs import selftrain2_eval as E
from tfs import selftrain2_judge as J
from tfs import selftrain2_spec as S2


@pytest.mark.parametrize('K', [5, 16])
def test_split_tool_and_fuzzer(K):
    sp = S2.split(K)
    allt = S2.all_tasks(K)
    keys = [set((a, op, b) for a, op, b, _ in sp[s]) for s in ('train', 'dev', 'sealed')]
    assert sum(map(len, keys)) == len(allt) and set().union(*keys) == set(allt)
    assert len(sp['dev']) == len(sp['sealed']) == round(0.15 * len(allt))
    lay = C.Layout(0)
    for a, op, b, r in sp['train'] + sp['dev'] + sp['sealed']:
        call = lay.call(a, 'sub' if op else 'add', b)
        assert C.respond(lay, [0] + call, len(call)) == lay.number(r) + [lay.DONE]
        assert 0 <= r <= 2 * K - 2
    drawn = {S2.fuzz(K, n, i, sp['train']) for n in range(600) for i in (0, 1, 1024)}
    assert drawn <= keys[0]                                  # never a dev or sealed task
    assert len(drawn) > 0.9 * len(keys[0])


def test_tern_reference_matches_spec():
    for K, inst in ((5, 0), (16, 7)):
        r = subprocess.run([sys.executable, '-m', 'tern', str(ROOT / 'examples/selftrain2_fuzz.tern'), str(K),
                            str(inst), '24'], capture_output=True, text=True, cwd=ROOT, timeout=300)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.strip().splitlines()
        assert len(lines) == 24
        for n, line in enumerate(lines):
            a, op, b = S2.fuzz(K, n, inst)
            rr = S2.tool(a, op, b)
            tok, tgt = S2.serialize(K, a, op, b, rr)
            assert line == f"{n} {a} {op} {b} {rr} | {' '.join(map(str, tok))} | {' '.join(map(str, tgt))}"


@pytest.fixture(scope='module')
def loop():
    lc = L2.LoopConfig(K=3, R=3, D=4, F=2, steps=12, warmup=2)
    return lc, L2.Loop(lc)


def test_lockstep_with_confirmation_and_writes(loop):
    lc, lp = loop
    res = E.lockstep(lc, lp, 4, 1, log=lambda *a, **k: None)
    assert res['ticks'] == res['exact'] and not res['mismatches']
    assert res['writes'] >= 1 and res['confirm_ticks'] >= 2 * (lc.R + 1) and res['dom_max'] == 0


def test_buffer_is_written_by_the_circuit(loop):
    lc, lp = loop
    s = L2.initial_state(lc, L2.new_trainer(lc, 0), 3)
    for n in range(4):
        s, obs = lp.tick(s)
        a, op, b = S2.fuzz(lc.K, n, 3)
        tok, tgt = S2.serialize(lc.K, a, op, b, S2.tool(a, op, b))
        assert np.array_equal(s['tok'], tok) and np.array_equal(s['tgt'], tgt) and int(s['full']) == 1
        assert [int(v) for v in obs['task']] == [a, op, b, S2.tool(a, op, b)]


def test_adoption_touches_only_cur(loop):
    lc, lp = loop
    s = L2.initial_state(lc, L2.new_trainer(lc, 0), 0)
    for _ in range(lc.R):
        s, _ = lp.tick(s)
    assert int(s['cand.t']) > int(s['cur.t'])
    s2 = L2.adopt(s)
    changed = [n for n in s if not np.array_equal(s[n], s2[n])]
    assert changed and all(n.startswith('cur.') for n in changed) and int(s2['cur.t']) == int(s2['cand.t'])


def test_domain_counter_counts_the_loop_counter(loop):
    lc, lp = loop
    s = L2.initial_state(lc, L2.new_trainer(lc, 0), 0)
    s['n'] = np.array(S2.N_MAX, np.int64)
    s2, _ = lp.tick(s)
    assert int(s2['dom']) == 1


def test_judge_two_tiers_and_ledger():
    cur = dict(loss_q16=1000)
    assert J.select(cur, [dict(loss_q16=v) for v in (900, 910, 905)])[0]
    assert not J.select(cur, [dict(loss_q16=v) for v in (900, 1100, 950)])[0]     # within seed noise
    assert not J.select(cur, [dict(loss_q16=v) for v in (1001, 900, 900)])[0]     # instance 0 did not improve
    assert J.confirm(cur, [dict(loss_q16=990), dict(loss_q16=999)])[0]
    assert not J.confirm(cur, [dict(loss_q16=990), dict(loss_q16=1000)])[0]
    assert not set(J.confirm_streams(0) + J.confirm_streams(500)) & set(range(E.SEL))
    lc = L2.LoopConfig(K=16, D=4, F=4)
    sp = S2.split(16)
    p = J.pins(lc)
    J.check_pins(lc, p)
    assert p['split_sha256'] == J.split_hash(16) and len(sp['dev']) == 59
    led = J.Ledger()
    for r in range(3):
        led.add(round=r, adopt=r == 1)
    assert J.Ledger.check(led.entries)
    led.entries[1]['adopt'] = False
    assert not J.Ledger.check(led.entries)
