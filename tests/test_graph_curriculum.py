import numpy as np
from tfs import graphs as G
from tfs.graph_curriculum import dependent, resample, assignment


def test_resampling_keeps_dependency_graph_and_checks_each_result():
    original = G.Graph([G.Node('calc', 'add', [12, 4]),
                        G.Node('big', 'mul', [('ref', 1, 1), 3]),
                        G.Node('big', 'add', [('ref', 2, 1), 7])])
    assert G.evaluate(original.nodes) is not None
    assert dependent(original)
    shape = G.shape(original.nodes)
    rng = np.random.default_rng(991)
    variants = [resample(original, rng) for _ in range(30)]
    assert all(g is not None and dependent(g) and G.shape(g.nodes) == shape for g in variants)
    assert len({assignment(g) for g in variants}) == 30
    for g in variants:
        a, b = g.nodes[0].args
        assert g.nodes[0].value == a+b
        assert g.nodes[1].value == (a+b)*g.nodes[1].args[1]
        assert g.value == (a+b)*g.nodes[1].args[1]+g.nodes[2].args[1]
    assert original.nodes[0].args == [12, 4]  # no template mutation


def test_independent_calls_are_not_counted_as_a_dependent_chain():
    g = G.Graph([G.Node('vm', 'sum', [4]), G.Node('calc', 'add', [2, 3])])
    assert not dependent(g)
    g.nodes[1].args[0] = ('ref', 1, 1)
    assert dependent(g)
    rng = np.random.default_rng(16)
    for _ in range(10):
        v = resample(g, rng)
        assert v and v.nodes[0].value == sum(range(1, v.nodes[0].args[0]+1))
        assert v.value == v.nodes[0].value + v.nodes[1].args[1]
