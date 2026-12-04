"""CPU integer integration probe: one transition, explicit compiled actor state.

No training or learned-policy accuracy is claimed by this probe. Supplied traces
exercise control transitions; prompt-only runs check free-decoding equivalence.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from tern import intref_hybrid as H
from triadic.looped_ffn import integer_init
from triadic.step_loops import integer_matmuls
from . import actor_mid_data as D
from .actor_mid import Skill
from .actor_mid_eval import flat_teacher
from .region import Nets as Actors
from .compiled_clock import Clock, Nets, export
from .recurrent_actor import compile_graph, export_phase, Run, compare
from .tensor_recurrence import Graph, OPS


def tied_parameters(params, layer=0):
    """Independent unrolled reference: alias every layer to one parameter bank."""
    return {name: params[f'{layer}.'+name.split('.',1)[1]]
            if name.split('.')[0].isdigit() else value
            for name,value in params.items()}


def build(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    data=directory/'data'
    if not data.exists():D.build(data)
    cfg=H.Cfg(D.V,128,4,4,8,4,1,40)
    params=integer_init(cfg,0)
    actors=Actors(data/'actors',D.V);skill=Skill(data)
    clock=Nets(export(directory/'clock'))
    phase=export_phase(directory/'phase',clock.capacity)
    graphs={}
    for mode in ('inline','token','zero'):
        g=compile_graph(cfg,params,actors,skill,clock,phase,mode,shared_layer=0)
        g.save(directory/mode);graphs[mode]=Graph.load(directory/mode)
    baseline=compile_graph(cfg,params,actors,skill,clock,phase)
    return cfg,params,actors,skill,clock,graphs,baseline


def evaluate(directory):
    cfg,params,actors,skill,clock,graphs,baseline=build(directory)
    cases=[('leaf',2,3,0),('nested',4,7,0),('chain',2,3,0,4),
           ('siblings',4,7,1,2,9),('deep',4,7,0)]
    results=[]
    # Graph.OPS captures np.matmul at import; replace that reference as well as
    # the two reference-model shortcuts, so all paths enforce integer operands.
    original=OPS['matmul']
    try:
        with integer_matmuls() as counts:
            OPS['matmul']=np.matmul
            for mode,g in graphs.items():
                for supplied in (True,False):
                    for case in cases:
                        prompt=flat_teacher(case,mode) if supplied else D.prompt(case)
                        limit=len(prompt) if supplied else 80
                        a=Clock(cfg,tied_parameters(params),actors,skill,clock,mode,registry=False,trace=True)
                        b=Run(g,trace=True)
                        a.run(prompt,limit);b.run(prompt,limit);compare(a,b)
                        assert all(x.dtype.kind in 'biu' for x in b.state.values())
                        results.append(dict(mode=mode,family=case[0],supplied_trace=supplied,
                            tokens=b.at,skill_evaluations=b.skill_calls,valid_skill_events=len(b.events),
                            forbidden_attention=b.forbidden_nonzero,
                            state_sha256=hashlib.sha256(b''.join(k.encode()+b.state[k].tobytes()
                                for k in sorted(b.state))).hexdigest(),
                            exact=True))
            timing={}
            prompt=flat_teacher(cases[2],'inline')
            for name,g in [('four_banks',baseline),('shared',graphs['inline'])]:
                times=[]
                for _ in range(3):
                    start=perf_counter();r=Run(g);r.run(prompt,len(prompt));times.append(perf_counter()-start)
                timing[name]=dict(seconds=times,median_seconds=float(np.median(times)),
                    nodes=len(g.nodes),constant_bytes=sum(x.nbytes for x in g.constants.values()),
                    state_bytes=sum(x.nbytes for x in g.initial.values()),ticks=r.ticks)
            report=dict(arithmetic='CPU integer; integer initialization; no training',
                comparisons=results,integer_matmuls=counts['matmuls'],timing=timing,
                state_abi_unchanged=all(np.array_equal(v,graphs['inline'].initial[k])
                    for k,v in baseline.initial.items()))
    finally:OPS['matmul']=original
    Path(directory,'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(evaluate(a.out),indent=2))
