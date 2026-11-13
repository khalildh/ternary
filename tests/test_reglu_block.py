"""The block training circuit (tfs/reglu_block*.py, docs/reglu_learn.md "A whole training step"): each lowered part
of the integer trainer bit for bit against its intref function, and the composed step of a tiny transformer block
against tern/intref_trainstep.py's Trainer, every parameter and optimizer state after every step."""
import tempfile

import numpy as np
import pytest

from tfs import reglu_block as RB
from tfs import reglu_block_eval as E


@pytest.mark.parametrize('name,args', [('norm', (2, 4)), ('attn', (3, 4, 2)), ('head', (3, 4, 5)), ('linbwd', (3, 4, 4))])
def test_part_matches_spec(name, args):
    _, bad = E.check_part(name, args, 12, 1)
    assert bad == 0


def test_ffn_tables_match_spec():
    _, bad = E.check_part('ffn', (2, 4, 2), 8, 2)
    assert bad == 0


def test_trit_update_with_schedule_wires():
    _, bad, k = E.check_trit(3, 4, 2, 2, 8, 3)
    assert bad == 0 and k == 16


@pytest.mark.parametrize('g,n,emb', [(1, 5, False), (3, 4, True)])
def test_sr_rule(g, n, emb):
    _, bad, k, ud = E.check_sr(g, n, emb, 2, 7, 4)
    assert bad == 0 and k == 14
    assert not emb or (ud[0] > 0 and ud[1] > 0)        # the row scale doubled and halved


def test_schedule():
    _, bad, k = E.check_sched(40, 5)
    assert bad == 0 and k > 60


def test_domain_counter_flags_a_violation():
    """An assumption the spec relies on (here: a BitLinear multiplier scale a < 2^44, where intref raises) is
    counted, not silently wrong."""
    from tfs import reglu_block_parts as P
    c = RB.Circuit([('hq', (1, 2), -127, 127), ('ha', (1,), 0, (1 << 31) - 1), ('W', (2, 2), -1, 1),
                    ('s', (), 1, (1 << 24) - 1)],
                   lambda L, i: dict(y=P.bitlinear(L, i['W'], i['s'], 37, 16, dict(q=i['hq'], a=i['ha']))))
    ok = c.run(dict(hq=[[3, -4]], ha=[1 << 10], W=[[1, 0], [0, -1]], s=1 << 20))
    bad = c.run(dict(hq=[[3, -4]], ha=[1 << 30], W=[[1, 0], [0, -1]], s=1 << 20))
    assert ok['dom'] == 0 and bad['dom'] == 1


@pytest.fixture(scope='module')
def block():
    cfg = RB.BlockConfig(V=3, D=4, H=2, F=2, T=2, steps=12, warmup=2)
    return cfg, RB.Block(cfg)


def test_block_step_matches_trainer(block):
    cfg, blk = block
    with tempfile.TemporaryDirectory() as d:
        for seed in range(2):
            for i, (ts, cs, obs, info) in enumerate(RB.run_both(cfg, blk, seed, seed, 4, d)):
                assert not RB.compare(cfg, ts, cs), (seed, i, RB.compare(cfg, ts, cs))
                assert int(cs['dom']) == 0 and int(cs['t']) == i + 1
            assert int(obs['eta']) < 7864        # into the cosine decay
