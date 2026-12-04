"""The rounding width is a numerical contract, including its rounding offset."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from tfs.arithmetic_circuits import Circuit, export


def test_wide_round32(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'examples/wire/arithmetic_net.tern'
    nets = {}
    for width in (0, 40, 63):
        dest = tmp_path / str(width)
        dest.mkdir()
        subprocess.run([sys.executable, '-m', 'tern', str(source), 'round32', str(width), str(dest)],
                       check=True, env={**os.environ, 'TERN_NO_GPU':'1', 'TERN_DEVICE':'cpu'})
        nets[width] = Circuit(dest)
    for default, explicit in zip(nets[0].program, nets[63].program):
        np.testing.assert_array_equal(default, explicit)
    # Values passed to the circuit exclude the internally added rounding offset.
    half = 1 << 31
    maximum = (1 << 63) - 1 - half
    points = [0, 1, half-1, half, half+1, (1<<40)-half-1, (1<<40)-half,
              1632229668182-half, 1618820664444-half, 1621049404445-half,
              1378626548330-half, 1353519795764-half, maximum-1, maximum]
    rng = np.random.default_rng(20261119)
    points += rng.integers(0, maximum, 2000, dtype=np.int64).tolist()
    values = np.array(points, np.int64)
    expected = np.array([(int(x)+half)//(1<<32) for x in values], np.int64)
    np.testing.assert_array_equal(nets[63](values)['q'], expected)
    ordinary = values[values < (1<<40)-half]
    np.testing.assert_array_equal(nets[63](ordinary)['q'], nets[40](ordinary)['q'])
    with pytest.raises(ArithmeticError):
        nets[63](np.array([maximum+1], np.int64))
    for width in (32, 64, True):
        with pytest.raises(ValueError): export(tmp_path/'invalid', round_bits=width)


def test_new_provenance_requires_matching_artifact(tmp_path):
    from tfs.tensor_recurrence import Graph
    from tfs.lower_reglu import lower
    from tfs.reglu_lens import write_provenance, program_digest
    g = Graph()
    x = g.state('x', np.array([1], np.int64))
    g.outputs = {'x':g.op('add', x, g.const(np.array([1], np.int64)))}
    prov = {}
    net = lower(g, None, provenance=prov)
    labels = [dict(component='clock', kind='compiled', base=n['name']) for n in g.nodes]
    with pytest.raises(AssertionError, match='provenance and requested program differ'):
        write_provenance(net, g, labels, prov, tmp_path/'bad', mode='inline', expected_digest='bad')
    result = write_provenance(net, g, labels, prov, tmp_path/'good', mode='inline',
                              expected_digest=program_digest(net.program))
    assert result['gates_labeled'] == result['gates']
    assert not result['matches_manifest']
