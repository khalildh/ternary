"""Bounded graph witnesses and stateful integer skill contracts."""
import os
from pathlib import Path
import numpy as np
import pytest
from tfs import graphs as G, actor_mid_data as D, region
from tfs.actor_graph_curriculum import sample_graphs, requests, prompt, root_doc, state_features, OPS


def test_variable_graph_witnesses_and_splits():
    train,tests=sample_graphs(8,4)
    assert {r['length'] for r in train}=={1,2,3,4,6,8}
    train_shapes={r['shape'] for r in train}
    for rows in tests.values():
        assert not train_shapes.intersection(r['shape'] for r in rows)
    families=set()
    for r in train+[r for rows in tests.values() for r in rows]:
        values={};previous=r['start']
        for i,node in enumerate(r['graph'],1):
            # Reconstruct tuples from the in-memory graph record.
            n=G.Node(node['skill'],node['op'],node['args'])
            assert dict(r['steps'][i-1]['fs_before'])==values.get('_fs',{})
            result=G.oracle(n,values);assert result==node['value']
            values[i]=result;families.add(n.skill)
            assert requests(r)[i-1][2]==D.NUM+previous
            previous=G.value_of(result)[0]
        if r['length']>=4:
            assert any(s['op']=='write' for s in r['steps'])
            assert any(s['op']=='read' for s in r['steps'])
            assert any(s['skill']=='vm' for s in r['steps'])
        tokens,mask,sites=root_doc(r,'inline')
        assert tokens[:len(prompt(r))]==prompt(r)
        assert sum(mask)==8*r['length']+3 and not sites
    assert families=={'calc','sort','fs','vm'}


@pytest.fixture(scope='module')
def circuit(tmp_path_factory):
    path=Path(os.environ.get('TERN_MULTI_SKILL','build/actor-multi-probe'))
    if not path.exists():
        import subprocess,sys
        from ternary.paths import ROOT
        path=tmp_path_factory.mktemp('actor_multi_skill')
        subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_multi_skill_net.tern'),
                        str(path)],check=True,capture_output=True)
    net=region.NumericCircuit(path,94);net.fast=True;return net


def invoke(net,op,a,b,files=(),live=1):
    tail=[D.BOS,D.BOOK_RAW,D.NUM+a,OPS[op],D.NUM+b,D.EQ,D.PUBLISH]
    return net(live=live,token_mode=0,**state_features(files),**{f't{i}':v for i,v in enumerate(tail)})


def test_filesystem_mutation_is_permission_gated(circuit):
    for live in (0,1):
        out=invoke(circuit,('fs','write'),7,2,[(1,9)],live)
        assert int(out['valid'])==live
        assert int(out['next_fs_data2'])==7*live
        assert int(out['next_fs_present2'])==live
        assert int(out['next_fs_data1'])==9
    out=invoke(circuit,('fs','read'),2,0)
    assert int(out['valid'])==0
    out=invoke(circuit,('fs','read'),2,0,[(2,7)])
    assert int(out['sum'])==7 and int(out['valid'])==1
    out=invoke(circuit,('fs','delete'),2,0,[(2,7)])
    assert int(out['next_fs_present2'])==0 and int(out['next_fs_data2'])==0


@pytest.mark.parametrize('op,n,expected',[('sum',4,10),('sum',7,28),('fib',7,13),('fib',8,21)])
def test_vm_programs_and_fast_executor_parity(circuit,op,n,expected):
    fast=invoke(circuit,('vm',op),n,0)
    assert int(fast['valid'])==1 and int(fast['sum'])==expected
    circuit.fast=False
    try:reference=invoke(circuit,('vm',op),n,0)
    finally:circuit.fast=True
    for key in fast:assert np.array_equal(fast[key],reference[key]),key


@pytest.mark.parametrize('mode',['inline','token'])
def test_stateful_compiled_actor_parity(tmp_path,monkeypatch,mode):
    import json
    from tern import intref_hybrid as H
    from triadic.looped_ffn import integer_init
    from triadic.step_loops import integer_matmuls
    from tfs.actor_mid import Skill
    from tfs.region import Nets as Actors
    from tfs.compiled_clock import Clock, Nets, export
    from tfs.recurrent_actor import compile_graph, export_phase, Run, compare
    from tfs.tensor_recurrence import OPS as TENSOR_OPS, Graph
    from tfs.shared_actor import tied_parameters
    data=Path(os.environ.get('TERN_MULTI_DATA','build/actor-graph-curriculum-v2'))
    if not (data/'manifest.json').exists():
        from tfs.actor_graph_curriculum import build
        data=tmp_path/'data';build(data,per_length=8,test_count=4)
    cfg=H.Cfg(*np.load(data/'cfg.npy').tolist());params=tied_parameters(integer_init(cfg,0))
    actors=Actors(data/'actors',94);skill=Skill(data)
    nets=Nets(export(tmp_path/'clock',capacity=160,vocabulary=94));phase=export_phase(tmp_path/'phase',160,vocabulary=94)
    case=json.loads((data/'manifest.json').read_text())['test_tasks']['4'][0]
    tape=root_doc(case,mode,flat=True)[0]
    with integer_matmuls():
        monkeypatch.setitem(TENSOR_OPS,'matmul',np.matmul)
        graph=compile_graph(cfg,params,actors,skill,nets,phase,mode,toy_only=False,shared_layer=0)
        reference=Clock(cfg,params,actors,skill,nets,mode,registry=False,trace=True)
        reference.run(tape,len(tape))
        compiled=Run(graph,trace=True);compiled.run(tape,len(tape));compare(reference,compiled)
        assert compiled.regs['serial']==4 and compiled.regs['halt']
        assert [e['result'] for e in compiled.events]==[s['value'] for s in case['steps']]
        # A serialized generic network must not call any semantic host tool.
        graph.save(tmp_path/'graph')
        def forbidden(*a,**k):raise AssertionError('host skill policy called')
        monkeypatch.setattr(Skill,'__call__',forbidden)
        monkeypatch.setattr(Actors,'tick',forbidden)
        run=Run(Graph.load(tmp_path/'graph'));run.run(tape,len(tape))
        assert run.tokens==compiled.tokens
        for name in run.state:assert np.array_equal(run.state[name],compiled.state[name]),name
