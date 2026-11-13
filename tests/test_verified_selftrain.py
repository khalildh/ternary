"""The verified self-training loop, step 1 (tfs/selftrain*.py, docs/verified_selftrain.md "Step 1: built"): the
fuzzer / tool / serializer against calc's spec and the tern reference, and the whole clocked circuit (fuzz -> tool ->
buffer -> training step on a candidate copy) against the reference loop composed from intref_trainstep's Trainer,
tick by tick, across rounds, instances and the judge's adoption write."""
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import calc as C
from tfs import reglu_block as RB
from tfs import selftrain as ST
from tfs import selftrain_eval as E
from tfs import selftrain_judge as J


def test_tool_is_calc_and_fuzzer_covers_its_support():
    lay = C.Layout(0)
    support = ST.tasks()
    assert len(support) == 15
    for a, op, b, r in support:
        call = lay.call(a, 'sub' if op else 'add', b)
        assert C.respond(lay, [0] + call, len(call)) == lay.number(r) + [lay.DONE]
    seen = {ST.fuzz(n, i) for n in range(200) for i in range(2)}
    assert seen == {(a, op, b) for a, op, b, _ in support}


def test_tern_reference_matches_spec():
    for inst in (0, 7):
        r = subprocess.run([sys.executable, '-m', 'tern', str(ROOT / 'examples/selftrain_fuzz.tern'), str(inst), '24'],
                           capture_output=True, text=True, cwd=ROOT, timeout=300)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.strip().splitlines()
        assert len(lines) == 24
        for n, line in enumerate(lines):
            a, op, b = ST.fuzz(n, inst)
            rr = ST.tool(a, op, b)
            tok, tgt = ST.serialize(a, op, b, rr)
            want = f"{n} {a} {op} {b} {rr} | {' '.join(map(str, tok))} | {' '.join(map(str, tgt))}"
            assert line == want, (inst, n, line, want)


@pytest.fixture(scope='module')
def loop():
    lc = ST.LoopConfig(R=3, block=RB.BlockConfig(V=ST.VOCAB, D=4, H=2, F=2, T=3, steps=12, warmup=2))
    return lc, ST.Loop(lc)


def test_loop_matches_reference_with_judge(loop):
    lc, lp = loop
    res = E.run_loop(lc, 3, 4, model_seed=1, loop=lp, log=lambda *a, **k: None)
    assert res['ticks'] == 3 * 4 * 3 and res['exact_ticks'] == res['ticks'] and not res['mismatches']
    assert res['dom_max'] == 0 and res['ledger_ok']


def test_adoption_and_reset(loop):
    """The host's write cur := cand, then the circuit's reset cand := cur at phase 0, as the reference does them."""
    lc, lp = loop
    with tempfile.TemporaryDirectory() as d:
        ref = ST.RefInstance(lc, ST.new_trainer(lc.block, 0, d), 5)
        s = ref.state()
        for k in range(2 * lc.R + 1):
            ref.tick()
            s, _ = lp.tick(s)
            assert not ST.compare(ref.state(), s), k
            if k == lc.R:                                  # mid-round: cand has trained, cur has not
                assert int(s['cand.t']) > int(s['cur.t'])
                before = s
                ref.adopt()
                s = ST.adopt(s)
                changed = [n for n in s if not np.array_equal(s[n], before[n])]
                assert changed and all(n.startswith('cur.') for n in changed)
                assert int(s['cur.t']) == int(s['cand.t'])
        assert int(s['dom']) == 0


def test_buffer_is_written_by_the_circuit(loop):
    """The batch the training step reads is the previous tick's fuzz -> tool -> serialize, not a host write."""
    lc, lp = loop
    with tempfile.TemporaryDirectory() as d:
        s = ST.RefInstance(lc, ST.new_trainer(lc.block, 0, d), 3).state()
    for n in range(4):
        s, obs = lp.tick(s)
        a, op, b = ST.fuzz(n, 3)
        tok, tgt = ST.serialize(a, op, b, ST.tool(a, op, b))
        assert np.array_equal(s['tok'], tok) and np.array_equal(s['tgt'], tgt) and int(s['full']) == 1


def test_domain_counter_counts_the_loop_counter(loop):
    lc, lp = loop
    with tempfile.TemporaryDirectory() as d:
        s = ST.RefInstance(lc, ST.new_trainer(lc.block, 0, d), 0).state()
    s['n'] = np.array(ST.N_MAX, np.int64)
    s2, _ = lp.tick(s)
    assert int(s2['dom']) == 1 and int(s2['n']) == ST.N_MAX


def test_judge_rule_and_ledger():
    cur = dict(loss_q16=1000)
    assert J.decide(cur, [dict(loss_q16=v) for v in (900, 910, 905)])[0]
    assert not J.decide(cur, [dict(loss_q16=v) for v in (900, 1100, 950)])[0]     # within seed noise
    assert not J.decide(cur, [dict(loss_q16=v) for v in (1001, 900, 900)])[0]     # instance 0 did not improve
    led = J.Ledger()
    for r in range(3):
        led.add(round=r, adopt=r == 1)
    assert J.Ledger.check(led.entries)
    led.entries[1]['adopt'] = False
    assert not J.Ledger.check(led.entries)
