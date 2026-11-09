import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tfs import symbolic_skills as S


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    path = tmp_path_factory.mktemp('symbolic-native')/'optimizer'
    env = {**os.environ, 'TERN_DEVICE': 'cpu', 'TERN_NO_GPU': '1', 'TERN_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'TERN_GC_MAX_MB': '128'}
    subprocess.run([sys.executable, '-m', 'tern.compiler', 'examples/symbolic_skills.tern', '-o', str(path)],
                   cwd=S.ROOT, env=env, check=True, capture_output=True, timeout=60)
    return path


def write(tmp_path, graph):
    p = tmp_path/'input.json'
    p.write_text(json.dumps(graph))
    return p


def test_native_end_to_end_cse_dead_nodes_and_supervision(tmp_path, binary):
    r = S.build(write(tmp_path, S.demo()), tmp_path/'out', binary)
    assert (r['original_calls'], r['optimized_calls']) == (6, 3)
    assert r['optimized_execution']['outputs'] == [52]
    assert r['symbolic']['aliases'] == [['duplicate', 'a'], ['same_double', 'double']]
    assert r['symbolic']['dead'] == ['dead']
    doc = json.loads((tmp_path/'out/native_fixture.json').read_text())
    assert doc['answer'] == 52 and len(doc['calls']) == 3
    assert doc['verification']['compiled_weights'] is False
    for c in doc['calls']:
        lo, hi = c['span']; stop = lo+len(c['input_tokens'])
        assert doc['document']['mask'][lo:stop] == [1]*(stop-lo)
        assert doc['document']['mask'][stop:hi] == [0]*(hi-stop)


def test_identical_effects_stay_ordered_and_are_not_cse_or_dead(tmp_path, binary):
    r = S.build(write(tmp_path, S.demo(True)), tmp_path/'out', binary)
    assert (r['original_calls'], r['optimized_calls']) == (8, 5)
    assert r['original_execution']['events'] == r['optimized_execution']['events'] == [
        {'node': 'sent1', 'payload': 52}, {'node': 'sent2', 'payload': 52}]
    assert not (tmp_path/'out/native_fixture.json').exists()
    with pytest.raises(ValueError, match='not native actor'):
        S.token_example(S.demo(True), 'question')


@pytest.mark.parametrize('mutation', ['cycle', 'missing_output', 'duplicate_id', 'unknown_skill',
                                      'wrong_type', 'bool', 'missing_effect_order', 'extra_key'])
def test_invalid_graphs_fail_closed(tmp_path, binary, mutation):
    g = S.demo(True)
    if mutation == 'cycle': g['nodes'][0]['args'][0] = {'ref': 'answer'}
    if mutation == 'missing_output': g['outputs'] = ['missing']
    if mutation == 'duplicate_id': g['nodes'][1]['id'] = 'a'
    if mutation == 'unknown_skill': g['nodes'][0]['skill'] = 'network'
    if mutation == 'wrong_type': g['nodes'][0]['args'][0] = [1, 2]
    if mutation == 'bool': g['nodes'][0]['args'][0] = True
    if mutation == 'missing_effect_order': g['nodes'][-1]['after'] = []
    if mutation == 'extra_key': g['nodes'][0]['pure'] = True
    with pytest.raises(ValueError, match='Tern graph rejection'):
        S.build(write(tmp_path, g), tmp_path/'out', binary)
    assert not (tmp_path/'out').exists()


def test_dead_invalid_operations_are_rejected_before_export(tmp_path, binary):
    g = S.demo()
    g['nodes'][2] = S.node('dead', 'sort', 'sort', [[1000]])
    with pytest.raises(ValueError, match='sort operand domain'):
        S.build(write(tmp_path, g), tmp_path/'out', binary)
    assert not (tmp_path/'out').exists()


def test_sort_refs_multiple_outputs_and_explicit_dependencies(tmp_path, binary):
    g = dict(nodes=[S.node('s', 'sort', 'sort', [[3, 1, 2]]),
                    S.node('same', 'sort', 'sort', [[3, 1, 2]]),
                    S.node('n', 'sort', 'count', [S.F.ref('same'), 2]),
                    S.node('barrier', 'calc', 'add', [2, 3]),
                    S.node('end', 'calc', 'add', [S.F.ref('n'), 1], ['barrier'])],
             outputs=['same', 'end'])
    r = S.build(write(tmp_path, g), tmp_path/'out', binary)
    assert r['optimized_execution']['outputs'] == [[1, 2, 3], 2]
    assert 'barrier' in [n['id'] for n in r['symbolic']['graph']['nodes']]
    assert r['optimized_calls'] == 4


def test_twenty_closed_graph_mutations_preserve_meaning(tmp_path, binary):
    for value in range(20):
        g = S.demo()
        g['nodes'][0]['args'] = g['nodes'][1]['args'] = [value, 7]
        original = copy.deepcopy(g)
        optimized = S.optimize(write(tmp_path, g), binary)['graph']
        assert S.execute(original)['outputs'] == S.execute(optimized)['outputs'] == [4*(value+7)]
        assert len(optimized['nodes']) == 3


def test_duplicate_json_keys_rejected(tmp_path, binary):
    p=tmp_path/'input.json'
    p.write_text('{"nodes":[],"nodes":[],"outputs":["a"]}')
    with pytest.raises(ValueError, match='duplicate'):
        S.optimize(p,binary)


def test_error_values_cannot_enter_integer_effect_contract(tmp_path, binary):
    g=dict(nodes=[S.node('error','calc','div',[1,0]),
                  S.node('event','event','emit',[S.F.ref('error')])],outputs=['error'])
    with pytest.raises(ValueError,match='event payload'):
        S.build(write(tmp_path,g),tmp_path/'out',binary)


def test_benchmark_measures_equivalent_graphs_without_neural_claim(binary):
    from tfs.symbolic_bench import benchmark
    report=benchmark(binary,cases=2,repeats=1)
    assert len(report['cases'])==3
    assert report['compiled_weight_comparison']==report['language_model_speedup']=='unmeasured'
    demo=report['cases'][0]
    assert (demo['input_nodes'],demo['optimized_nodes'],demo['output'])==(6,3,[52])
    assert demo['optimized_direct_reference']['median_ns']>0
    assert all(row['observable_equivalence'] for row in report['cases'])
