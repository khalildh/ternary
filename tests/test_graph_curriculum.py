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


def test_five_call_mixed_chain_preserves_old_and_immediate_dependencies():
    g = G.Graph([G.Node('sort', 'min', [[12, 40, 23]]),
                 G.Node('calc', 'add', [('ref', 1, 1), 2]),
                 G.Node('big', 'mul', [('ref', 2, 1), 3]),
                 G.Node('big', 'add', [('ref', 3, 1), ('ref', 1, 1)]),
                 G.Node('big', 'sub', [('ref', 4, 1), ('ref', 2, 1)])])
    assert G.evaluate(g.nodes) is not None and dependent(g)
    rng = np.random.default_rng(711)
    for _ in range(20):
        v = resample(g, rng)
        assert v is not None and dependent(v) and len(v.calls()) == 5
        a = min(v.nodes[0].args[0]); b = a + v.nodes[1].args[1]
        assert v.value == b * v.nodes[2].args[1] + a - b
        assert G.shape(v.nodes) == G.shape(g.nodes)


def test_invalid_family_lengths_fail_before_creating_output(tmp_path):
    import pytest
    from tfs.graph_curriculum import prepare
    for lengths in [(), (1,), (2, 2), (G.LMAX + 1,), (True,)]:
        out = tmp_path / 'data'
        with pytest.raises(ValueError, match='family lengths'):
            prepare('unused', out, 'unused', lengths=lengths)
        assert not out.exists()
