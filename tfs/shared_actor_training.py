"""Matched native CPU integer training and held-out actor-chain evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from tern import intref_hybrid as H, intref_hybrid_decode as HD
from tern.compiler import build
from triadic.looped_ffn import integer_init
from triadic.step_loops import integer_matmuls
from . import actor_mid_data as D
from .actor_mid import Skill
from .actor_mid_eval import score
from .region import Nets as Actors
from .compiled_clock import Clock, Nets, export
from .recurrent_actor import compile_graph, export_phase, Run, compare
from .tensor_recurrence import OPS
from ternary.paths import ROOT


def prepare(directory,seed=0):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    init=directory/f'init-s{seed}';init.mkdir(exist_ok=True)
    cfg=H.Cfg(85,128,4,4,8,4,16,40)
    for name,value in integer_init(cfg,seed).items():np.save(init/(name+'.npy'),value)
    source=ROOT/'examples/shared_actor_train.tern'
    build(source.read_text(),str(directory/'train'),str(source))
    return init


def evaluate(checkpoint,data,out,shared):
    checkpoint,data,out=Path(checkpoint),Path(data),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg,params=HD.load_params(checkpoint)
    if shared:
        for name,value in params.items():
            if name.split('.')[0].isdigit():
                assert np.array_equal(value,params['0.'+name.split('.',1)[1]]),name
    old=OPS['matmul']
    try:
        with integer_matmuls() as counts:
            OPS['matmul']=np.matmul
            score(checkpoint,data,out/'policy')
            # The full behavioral benchmark uses the established audited
            # decoder; independently check learned free runs in the compiled
            # state-to-state graph, preselecting two cases from EVERY family.
            actors=Actors(data/'actors',D.V);skill=Skill(data)
            clock=Nets(export(out/'clock'))
            phase=export_phase(out/'phase',clock.capacity)
            manifest=json.loads((data/'manifest.json').read_text())
            parity=[]
            for mode in ('inline','token'):
                graph=compile_graph(cfg,params,actors,skill,clock,phase,mode,
                                    shared_layer=0 if shared else None)
                for family,cases in manifest['test_tasks'].items():
                    for case in cases[:2]:
                        oracle=Clock(cfg,params,actors,skill,clock,mode,registry=False,trace=True)
                        compiled=Run(graph,trace=True)
                        prompt=D.prompt(case);oracle.run(prompt,160);compiled.run(prompt,160)
                        compare(oracle,compiled)
                        parity.append(dict(family=family,case=case,mode=mode,exact=True,
                            correct=compiled.public_answer()==D.teacher(case,mode)[3]
                                and bool(compiled.regs['halt']),tokens=compiled.at,
                            forbidden_attention=compiled.forbidden_nonzero))
                case=manifest['test_tasks']['chain'][0]
                oracle=Clock(cfg,params,actors,skill,clock,mode,registry=False,trace=True,
                    override=lambda owner,value:value+1 if owner==1 else None)
                compiled=Run(graph,trace=True);compiled.state['intervention_delta'][:]=1
                prompt=D.prompt(case);oracle.run(prompt,160);compiled.run(prompt,160)
                compare(oracle,compiled)
                _,a,b,book,tail=case
                parity.append(dict(family='chain',case=case,mode=mode,intervention_delta=1,
                    exact=True,correct=compiled.public_answer()==[D.encoded(a+b+1+tail,book)]
                        and bool(compiled.regs['halt']),tokens=compiled.at,
                    forbidden_attention=compiled.forbidden_nonzero))
            result=dict(shared=shared,checkpoint=str(checkpoint),compiled_parity=parity,
                integer_matmuls=counts['matmuls'],weight_sha256=hashlib.sha256(b''.join(
                    name.encode()+params[name].tobytes() for name in sorted(params))).hexdigest(),
                independent_parameters=sum(value.size for name,value in params.items()
                    if not name.endswith('.e') and (not shared or not name.split('.')[0].isdigit()
                    or name.startswith('0.'))))
    finally:OPS['matmul']=old
    (out/'integration.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--out',required=True);p.add_argument('--data',required=True)
    p.add_argument('--checkpoint');p.add_argument('--shared',type=int,choices=[0,1],required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=6000)
    a=p.parse_args()
    if a.action=='evaluate':
        if not a.checkpoint:p.error('--checkpoint is required for evaluation')
        evaluate(a.checkpoint,a.data,a.out,bool(a.shared));return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if not Path(a.data).exists():D.build(a.data)
    init=prepare(out,a.seed)
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'}
    subprocess.run([str(out/'train'),'shared-actor-train',a.data,str(init),str(out/'run'),
                    str(a.steps),str(a.shared),f'seed={a.seed}'],env=env,check=True)


if __name__=='__main__':main()
