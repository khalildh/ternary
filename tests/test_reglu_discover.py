"""tfs/reglu_discover.py: the array-patch replay equals the lens's replay, skipping clean stretches is exact, the
task split is deterministic and disjoint, the bisection and ddmin find planted sets, and the known-story table
classifies the documented mechanisms. The circuit checks use training-set leaves (not the held-out tasks of the
screen) and skip without the archive (python -m tfs.reglu_weights) or the provenance sidecar
(python -m tfs.reglu_lens provenance)."""
import numpy as np
import pytest
from tfs import reglu_discover as RD
from tfs import reglu_lens as RL

OWN, DONOR = ('leaf', 1, 2, 0), ('leaf', 3, 5, 1)     # training-set leaves


@pytest.fixture(scope='module')
def pair():
    if not (RL.WEIGHTS / 'inline.npz').exists() or not (RL.OUT / 'inline' / 'provenance.npz').exists():
        pytest.skip('no trained archive or provenance sidecar')
    eng = RD.Engine()
    return RD.Pair(eng, RD.Trace(eng, OWN), RD.Trace(eng, DONOR))


def brute(pair, iv):
    """The intervention replayed from tick 1 with no skipping: the definition."""
    eng, own, donor = pair.eng, pair.own, pair.donor
    at = {}
    for item in iv:
        for t in item[2]:
            at.setdefault(t, []).append(item)
    flat = own.flat(1)
    for t in range(1, own.T + 1):
        gates = []
        for kind, what, _ in at.get(t, ()):
            if kind == 'state':
                flat[what] = donor.flats[t, what]
            elif kind == 'zero-state':
                flat[what] = 0
            else:
                gates.append(what)
        if gates:
            d = eng.evaluate(donor.flat(t)).copy()
            pw = np.sort(np.concatenate([eng.group_wires[g] for g in gates]))
            bank = eng.evaluate(flat, pw, d[pw])
        else:
            bank = eng.evaluate(flat)
        flat = eng.next_state(bank)
    return flat


def test_trace_and_noop(pair):
    own = pair.own
    assert own.answer == [7] and own.tokens[6] == RD.D.PUBLISH
    assert own.answer_tokens == [RD.D.encoded(3, 0)]
    assert np.array_equal(own.flat(own.T + 1)[own.ti:own.ti + len(own.tokens)], own.tokens)
    same = RD.Pair(pair.eng, own, own)
    for n, iv in RD.unit_list(pair.eng, own)[::37]:
        out = same.run(iv)
        assert out['exact_noop'] and out['category'] == 'kept' and out['e'] == 0


def test_replay_equals_lens_and_definition(pair):
    eng, own, donor = pair.eng, pair.own, pair.donor
    g = next(i for i, k in enumerate(eng.groups) if k[0] == 'attn.o')
    ticks = [t for t in range(1, own.T + 1) if own.labels[t] == 'b2']
    iv = [('gate', g, ticks)]
    out = pair.run(iv)
    # the lens's dict-patch replay from tick 1 with the same forcing
    patches = {}
    for t in ticks:
        d = eng.evaluate(donor.flat(t)).copy()
        w = eng.group_wires[g]
        patches[t] = list(zip(w.tolist(), d[w].tolist()))
    r = RL.replay(eng.net, own.flat(1), 1, patches=patches, ticks=own.T)
    got = [RD.name(int(r.state['t'][a])) for a in own.answer]
    assert got == out['answer']
    flat = brute(pair, iv)
    assert [RD.name(int(flat[own.ti + a])) for a in own.answer] == out['answer']
    # a state unit and a combined one, against the definition
    for iv in (RD.state_units(eng, own)[[k for k in eng.ports].index('VT')][1],
               [('gate', g, ticks[:3])] + [('state', eng.net.port_index('x').ravel(), list(range(20, 30)))]):
        out = pair.run(iv)
        flat = brute(pair, iv)
        assert [RD.name(int(flat[own.ti + a])) for a in own.answer] == out['answer']


def test_split_is_deterministic_and_disjoint():
    a, b = RD.task_split(), RD.task_split()
    assert a == b
    for fam in RD.FAMILIES:
        s, c = a['screen'][fam], a['confirm'][fam]
        assert {RD.operands(tuple(x)) for x in s['pool']}.isdisjoint({RD.operands(tuple(x)) for x in c['pool']})
        assert RD.differs(tuple(s['own']), tuple(s['donor'])) and tuple(s['own']) in map(tuple, s['pool'])


class Oracle:
    """A fake pair whose intervention is high-effect iff it contains every atom of one of the planted sets."""

    def __init__(self, planted):
        self.planted = [set(p) for p in planted]
        self.calls = 0

    def run(self, iv):
        self.calls += 1
        got = {w for _, w, _ in iv}
        hit = any(p <= got for p in self.planted)
        return dict(category='other' if hit else 'kept', e=2.0 if hit else 0.0)


def test_localize_and_ddmin_find_planted_sets():
    ats = [(f'a{i}', [('gate', i, [1])]) for i in range(16)]
    found, _ = RD.localize(Oracle([{3}, {11}]), ats)
    assert sorted(f['atoms'] for f in found) == [['a11'], ['a3']]
    found, _ = RD.localize(Oracle([{2, 13}]), ats)          # joint: neither alone, found as one set
    assert len(found) == 1 and found[0]['joint'] and {'a2', 'a13'} <= set(found[0]['atoms'])
    mins, runs, complete = RD.ddmin(Oracle([{2, 13}]), ats)
    assert sorted(mins) == ['a13', 'a2'] and complete


def test_reading_and_carriers():
    own, donor = ('nested', 13, 15, 1), ('nested', 0, 12, 0)
    lab = lambda s, b: f'label{int(RD.D.BOOKS[b, s])}'
    assert 'sum:donor,book:own' in RD.reading([lab(12, 1)], own, donor)[0]
    assert 'sum:own,book:donor' in RD.reading([lab(28, 0)], own, donor)[0]
    assert RD.reading(['UNKNOWN'], ('deep', 1, 2, 0), ('deep', 3, 4, 1)) == ['?']
    assert RD.sums(('siblings', 1, 9, 1, 3, 5)) == [10, 8] and RD.sums(('chain', 5, 2, 0, 5)) == [12]
    assert RD.is_carrier('gate:cache.write.VT:compiled@b2') and RD.is_carrier('gate:state.x:compiled@b1')
    assert not RD.is_carrier('gate:attn.o:learned@b2') and not RD.is_carrier('state:VT')


def test_known_story_table():
    r = lambda **k: dict(dict(source='struct', writes=None, kind='learned', leaf_actor=False), **k)
    assert RD.known('attn.qkv', 'b2', r(source='number', kind='prompt')).startswith('number code')
    assert RD.known('ffn.cube', 'b4', r(source='number', kind='prompt')) is None
    assert RD.known('attn.softmax', 'b2', r(writes='number')).startswith('operand read')
    assert RD.known('ffn.cube', 'b4', r(writes='answer', leaf_actor=True)).startswith('book x sum')
    assert RD.known('skill.add', 'b2', r(writes='answer', leaf_actor=True)).startswith('sum path')
    assert RD.known('ffn.cube', 'b3', r(source='number', kind='copy', leaf_actor=True)) is None
    assert RD.known_state('VT', (1, 5), r(source='number', kind='prompt')).startswith('number code')
    assert RD.known_state('VT', (2, 5), r(source='number', kind='prompt')) is None
    assert RD.known_state('KT', (3, 2), r(source='book', kind='prompt')).startswith('book path')
