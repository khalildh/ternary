"""tfs/reglu_gates.py: static cones, live differences, ddmin, mid-tick cuts and the wire-line recorder, on small
programs; the trained-circuit check (the copy decision's cone reads only registers) skips without the archive or the
provenance sidecar (python -m tfs.reglu_weights; python -m tfs.reglu_lens provenance)."""
import numpy as np
import pytest
from tfs import reglu_gates as RG
from tfs import reglu_lens as RL
from tfs.lower_reglu import lower
from tfs.packed_reglu import pack
from tests.test_reglu_lens import toy_graph


@pytest.fixture(scope='module')
def toy():
    g = toy_graph()
    net = RL.LensNetwork(pack(lower(g, None)))
    return g, net, RG.Graph(net)


def states(seed=3):
    rng = np.random.default_rng(seed)
    return [dict(s=rng.integers(-40, 40, 1), acc=rng.integers(-200, 200, 3).astype(np.int32),
                 w=rng.integers(-9, 9, (3, 3))) for _ in range(2)]


def test_cone_is_exactly_what_an_output_depends_on(toy):
    _, net, gr = toy
    a, _ = states()
    fa = net.flat(a)
    for port in ('s', 'acc'):
        outs = net.output_wires(port).ravel()
        gates, leaves = gr.cone(outs)
        assert np.all((gr.gate_of[leaves] < 0))
        # zeroing every gate outside the cone changes nothing in the output
        bank = net.evaluate(fa).copy()
        rest = np.setdiff1d(np.arange(len(gr.ow)), gates)
        out = net.evaluate(fa, [(int(gr.ow[g]), 0) for g in rest])[outs]
        assert np.array_equal(out, bank[outs])
    # the counter s = s + 1 reads no input of w or acc
    _, leaves = gr.cone(net.output_wires('s').ravel())
    assert set(leaves[gr.is_input[leaves]]) <= set(gr.fw[net.port_index('s').ravel()].tolist())


def test_cut_of_differing_gates_transplants_the_output(toy):
    _, net, gr = toy
    a, b = (net.flat(x) for x in states())
    ba, bb = net.evaluate(a).copy(), net.evaluate(b).copy()
    outs = net.output_wires('acc').ravel()
    gates, _ = gr.cone(outs)
    # The cone's gates that read state directly plus everything downstream: patch all differing cone gates of b
    # into a -> a's outputs become b's wherever a and b share the remaining inputs (here: none differ outside).
    d = gates[ba[gr.ow[gates]] != bb[gr.ow[gates]]]
    got = net.evaluate(a, RL.patch_from(bb, gr.ow[d]))[outs]
    assert np.array_equal(got, bb[outs])
    # live differences are a subset of the differing gates and include the differing outputs' gates
    sd = np.flatnonzero(a != b)
    dall = np.flatnonzero(ba[gr.ow] != bb[gr.ow])
    live = RG.live_gates(gr, net, ba, bb, dall, sd)
    assert set(live) <= set(dall)
    outd = net._yw[:net.nf][ba[net._yw[:net.nf]] != bb[net._yw[:net.nf]]]
    og = gr.gate_of[outd]
    assert set(og[og >= 0]) <= set(live)


def test_ddmin_finds_a_one_minimal_set():
    need = {3, 17, 42}
    calls = []

    def test(s):
        calls.append(1)
        return need <= set(s)
    got = RG.ddmin(range(64), test)
    assert set(got) == need
    # a disjunctive predicate: either {5} or {9, 11}
    got = RG.ddmin(range(32), lambda s: 5 in s or {9, 11} <= set(s))
    assert got in ([5], [9, 11])


def test_wire_lines_recorder(tmp_path):
    rec = RG.record_wires('examples/wire/clock_net.tern', ['5', '3'], tmp_path)
    names = dict(zip((tmp_path / 'names.txt').read_text().split(), np.load(tmp_path / 'names_w.npy').tolist()))
    src = 'examples/wire/clock_net.tern'

    def line(w):
        return RG.source_line(rec[w], src)[0]
    assert RG.line_text(src, line(names['token'])).startswith('let token=gate_by(c,selected,active)')
    assert 'push(nt,choose(c,write,token' in RG.line_text(src, line(names['t1']))
    assert line(names['next_at']) == next(i for i, t in enumerate((RG.ROOT / src).read_text().splitlines(), 1)
                                          if '"next_at"' in t)


def trained():
    if not (RL.OUT / 'inline' / 'nodes.json').exists():
        pytest.skip('no provenance sidecar (python -m tfs.reglu_lens provenance)')
    if not (RL.WEIGHTS / 'inline.npz').exists():
        pytest.skip('no archive (python -m tfs.reglu_weights)')
    return RL.LensNetwork.load(), RL.Provenance()


def test_trained_copy_decision_reads_only_registers():
    net, prov = trained()
    gr = RG.Graph(net)
    gates, leaves = gr.cone(net.output_wires('t', RG.COPY_AT).ravel())
    kinds = set(prov.node_kind[prov.wire_node[gr.ow[gates]]].tolist())
    assert kinds == {'compiled'}
    assert np.all(gr.is_input[leaves] | (gr.gate_of[leaves] < 0))
    # and a learned output does reach compiled gates, but only in cones of state outputs (the registers)
    xs, _ = gr.cone(net.output_wires('logits').ravel())
    assert 'learned' in set(prov.node_kind[prov.wire_node[gr.ow[xs]]].tolist())
