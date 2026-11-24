"""The integer hybrid's training step in gates (tfs/reglu_hybrid*.py, docs/reglu_learn.md "The integer hybrid's
training step"): each lowered component bit for bit against its tern/intref_hybrid.py function, and the composed step
of a one-layer hybrid against intref_hybrid.Trainer, every parameter and rule state after every step."""
import numpy as np
import pytest

from tfs import reglu_hybrid as RH
from tfs import reglu_hybrid_eval as E


@pytest.mark.parametrize('name,args', [('embed', (3, 4, 5)), ('norm', (3, 4)), ('attn', (3, 4, 2)), ('lin', (3, 4, 4)),
                                       ('head', (3, 4, 5)), ('clip', ([(5, 4), (4, 4), (8,)],))])
def test_part_matches_spec(name, args):
    _, bad = E.check_part(name, args, 10, 1)
    assert bad == 0


def test_triadic_ffn_matches_spec():
    _, bad = E.check_part('ffn', (2, 4, 2), 8, 2)
    assert bad == 0


@pytest.mark.parametrize('g,n,emb', [(1, 4, False), (3, 4, True)])
def test_srm_rule(g, n, emb):
    _, bad, k, ud = E.check_srm(g, n, emb, 2, 7, 4)
    assert bad == 0 and k == 14
    assert not emb or (ud[0] > 0 and ud[1] > 0)        # a row scale doubled and one halved


def test_domain_counter_flags_a_violation():
    """A step whose next state leaves the declared domain (here a gain past 16.0 real) is counted, not wrapped."""
    from tfs.reglu_block import Circuit
    c = Circuit([('g', (2,), -(1 << 22), 1 << 22)], lambda L, i: dict(g=L.assume(i['g'], -RH.G_MAX, RH.G_MAX)))
    assert c.run(dict(g=[1 << 16, -5]))['dom'] == 0 and c.run(dict(g=[1 << 21, 3]))['dom'] == 1


@pytest.fixture(scope='module')
def hybrid():
    cfg = RH.HybridConfig(V=3, D=4, H=2, F=2, T=2, steps=8, warmup=2)
    return cfg, RH.Hybrid(cfg)


def test_hybrid_step_matches_trainer(hybrid):
    cfg, circ = hybrid
    for seed in range(2):
        for i, (ts, cs, obs, info) in enumerate(RH.run_both(cfg, circ, seed, seed, 3)):
            assert not RH.compare(cfg, ts, cs), (seed, i, RH.compare(cfg, ts, cs))
            assert int(cs['dom']) == 0 and int(cs['t']) == i + 1
        assert int(obs['lr']) == 8589935                  # past the warmup at the peak lr
        assert not np.array_equal(cs['0.C.P'], RH.trainer_state(cfg, RH.make_trainer(cfg, seed))['0.C.P'])
