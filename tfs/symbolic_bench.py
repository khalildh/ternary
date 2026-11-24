"""Small CPU benchmark of retained graph IR, not neural decompilation or GPU speed."""
import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

from . import symbolic_skills as S


def measure(fn, repeats, rounds=5, warmup=10):
    for _ in range(warmup): fn()
    samples=[]
    for _ in range(rounds):
        start=time.perf_counter_ns()
        for _ in range(repeats): fn()
        samples.append((time.perf_counter_ns()-start)/repeats)
    return dict(median_ns=statistics.median(samples), min_ns=min(samples), samples_ns=samples,
                rounds=rounds, repeats_per_round=repeats, warmup=warmup)


def benchmark(binary=None, cases=8, repeats=100):
    if not 1 <= cases <= 32 or not 1 <= repeats <= 1000:
        raise ValueError('benchmark bounds: 1..32 cases and 1..1000 repeats')
    graphs=[('redundancy_demo',S.demo())]
    for case in S.F.generate(cases,'train',seed=71):
        task=case['task']
        graphs.append((case['id'],dict(nodes=[S.node(n['id'],n['skill'],n['op'],n['args']) for n in task['nodes']],
                                     outputs=[task['result']])))
    results=[]
    ts=S.TL.Toolset.plan(300,['calc','sort'])
    with tempfile.TemporaryDirectory(prefix='tern-symbolic-bench-') as directory:
        for name,graph in graphs:
            p=Path(directory)/'input.json';p.write_text(json.dumps(graph))
            start=time.perf_counter_ns(); optimized=S.optimize(p,binary)['graph']; planning=time.perf_counter_ns()-start
            before,after=S.execute(graph),S.execute(optimized)
            assert before['outputs']==after['outputs'] and before['events']==after['events']
            question='Execute graph '+S.F.canonical(graph)
            document=S.token_example(optimized,question,toolset=ts)
            assert document['answer']==after['outputs'][0]
            results.append(dict(case=name,input_nodes=len(graph['nodes']),optimized_nodes=len(optimized['nodes']),
                graph_json_bytes=p.stat().st_size, output=after['outputs'],
                planning_wall_ns_including_subprocess=planning,
                original_direct_reference=measure(lambda:S.execute(graph),repeats),
                optimized_direct_reference=measure(lambda:S.execute(optimized),repeats),
                reference_token_fixture=measure(lambda:S.token_example(optimized,question,toolset=ts),min(repeats,5),rounds=3,warmup=1),
                serialized_fixture_tokens=len(document['document']['ids']),
                observable_equivalence=True))
    return dict(version=1,scope='retained explicit graph IR; Python reference operations; no weights decompiled',
                timer='perf_counter_ns; per whole-graph execution including Python dispatch',
                planning_amortization='planning measured separately; not included in repeated execution',
                fixture_timing_scope='includes byte-codec prompt/call/answer rendering, reference replay, hashes, masks; not model decoding',
                hardware_competition='results can vary with concurrent jobs; no controlled performance claim',
                gpu_execution=False, compiled_weight_comparison='unmeasured', language_model_speedup='unmeasured',
                cases=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path);p.add_argument('--optimizer',type=Path)
    p.add_argument('--cases',type=int,default=8);p.add_argument('--repeats',type=int,default=100)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError('benchmark output must be new')
    report=benchmark(a.optimizer,a.cases,a.repeats)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']),report=str(a.output),compiled_weight_comparison='unmeasured')))


if __name__=='__main__': main()
