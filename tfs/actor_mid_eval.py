"""Free-generation and causal CPU evaluation of the combined actor/skill toy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
from tern import intref_hybrid_decode as HD
from . import actor_mid_data as D
from .actor_mid import Clock,Skill,names
from .actor_mid_checks import check
from .region import Nets


def flat_teacher(case,mode):
    def visit(doc):
        children=iter(doc[2]);out=[]
        for t in doc[0]:
            out.append(t)
            if t==D.GO:
                child=next(children,None)
                if child is not None:out.extend(visit(child))
        return out
    return visit(D.teacher(case,mode))


def score(step,data,out):
    step,data,out=Path(step),Path(data),Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg,params=HD.load_params(step);skill=Skill(data);nets=Nets(data/'actors',D.V)
    manifest=json.loads((data/'manifest.json').read_text())
    def run(case,mode,override=None,trace=False):
        c=Clock(cfg,params,nets,skill,mode,override=override,trace=trace,capacity=192)
        start=time.perf_counter();c.run(D.prompt(case),limit=160)
        return c,time.perf_counter()-start
    structural=check(cfg,params,nets,skill)
    print('Structural checks passed',flush=True)
    rows=[];summary={};traces={}
    with (out/'episodes.jsonl').open('w') as f:
        for family,cases in manifest['test_tasks'].items():
            group=[]
            for i,case in enumerate(cases):
                row=dict(family=family,index=i,case=case,conditions={})
                for mode in ('inline','token'):
                    c,seconds=run(case,mode)
                    expected=D.teacher(case,mode)[3]
                    canonical=flat_teacher(case,mode)
                    good=c.public_answer()==expected and bool(c.state['halt'])
                    row['conditions'][mode]=dict(answer=c.public_answer(),expected=expected,correct=good,
                        exact_execution=c.tokens==canonical,halted=bool(c.state['halt']),
                        children=c.state['serial'],max_depth=max(r['depth'] for r in c.records),
                        positions=len(c.tokens),block_positions=len(c.tokens)*cfg.NL,
                        forced_skill_tokens=sum(r['skill_forced'] for r in c.records),
                        skill_calls=c.skill_calls,events=c.events,seconds=seconds,
                        forbidden_attention_nonzero=c.forbidden_nonzero,
                        token_sha256=hashlib.sha256(np.array(c.tokens,'<i8').tobytes()).hexdigest())
                    assert c.forbidden_nonzero==0
                    if family in ('nested','chain') and good and f'{family}_{mode}' not in traces:
                        traces[f'{family}_{mode}']=dict(case=case,events=c.events,
                            records=[dict(**r,name=names([r['token']])[0]) for r in c.records])
                rows.append(row);group.append(row);f.write(json.dumps(row)+'\n');f.flush()
            summary[family]={m:dict(total=len(group),correct=sum(r['conditions'][m]['correct'] for r in group),
                exact_execution=sum(r['conditions'][m]['exact_execution'] for r in group)) for m in ('inline','token')}
            print(f'{family}: {summary[family]}',flush=True)

    # Preselected first 32 held-out chains. Corrupt only actor1's numeric port;
    # the parent must propagate that changed *published* value into actor2.
    interventions=[]
    for case in manifest['test_tasks']['chain'][:32]:
        _,a,b,book,c=case;changed=a+b+1
        for mode in ('inline','token'):
            r,_=run(case,mode,override=lambda owner,value:changed if owner==1 else None)
            child2=[t for t,o in zip(r.tokens,r.owners) if o==2]
            interventions.append(dict(case=case,mode=mode,events=r.events,answer=r.public_answer(),
                expected=D.encoded(changed+c,book),
                changed_operand_reaches_second_child=child2[:6]==D.leaf(changed,c,book),
                follows_intervention=r.public_answer()==[D.encoded(changed+c,book)] and bool(r.state['halt'])))
    disabled=[]
    for family in ('nested','chain'):
        for case in manifest['test_tasks'][family][:32]:
            c,_=run(case,'zero')
            disabled.append(dict(family=family,case=case,answer=c.public_answer(),
                correct=c.public_answer()==D.teacher(case,'inline')[3] and bool(c.state['halt'])))
    print('Causal and disabled-port controls complete',flush=True)
    # Warm paired timings, same controller/auditing, construction excluded.
    # Teacher traces keep work identical even if a sampled policy makes errors.
    from .actor_mid_checks import scripted
    timing_cases=manifest['test_tasks']['nested'][:12]+manifest['test_tasks']['chain'][:12]
    for m in ('inline','token'):scripted(Clock(cfg,params,nets,skill,m),timing_cases[0])
    rng=np.random.default_rng(6401);timings=[];load_before=os.getloadavg()
    for repeat in range(2):
        for i in rng.permutation(len(timing_cases)):
            row=dict(repeat=repeat,case=int(i))
            for mode in rng.permutation(['inline','token']):
                c=Clock(cfg,params,nets,skill,str(mode))
                start=time.perf_counter();scripted(c,timing_cases[i]);row[str(mode)]=time.perf_counter()-start
                row[str(mode)+'_positions']=len(c.tokens)
            timings.append(row)
    timing={m:dict(seconds=sum(r[m] for r in timings),median_ms=float(np.median([r[m] for r in timings])*1000),
                   positions=sum(r[m+'_positions'] for r in timings)) for m in ('inline','token')}
    result=dict(device='cpu',gpu_used=False,checkpoint=step.name,inline_stage=skill.inline_stage,
        checkpoint_sha256=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted(step.glob('*.npy')))).hexdigest(),
        config=dict(vocabulary=cfg.V,width=cfg.D,layers=cfg.NL,heads=cfg.H,kvq=cfg.KVQ),
        structural=structural,summary=summary,interventions=interventions,disabled_port=disabled,
        timing=dict(modes=timing,pairs=len(timings),raw=timings,teacher_forced=True,
            load_average_before=load_before,load_average_after=os.getloadavg(),
            system=platform.platform(),logical_cpus=os.cpu_count(),
            note='Warm randomized order, seed6401; identical known execution paths; construction excluded equally.'),
        limitations=['CPU toy, bounded depth2, one serial active actor and one arithmetic skill.',
            'Fresh jointly trained small backbone; not the production checkpoint or GPU runner.',
            'Native training precomputes input-only skill shifts; live inference executes circuit after block2.',
            'Host clocks tokens, stores registers/KV, and applies fixed projection; circuit weights supply policy.',
            'Held-out chains test new full requests, not necessarily unseen constituent child questions.',
            'Timing uses Python/NumPy reference inference with diagnostics; not a kernel throughput claim.'])
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'traces.json').write_text(json.dumps(traces,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',type=Path);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();score(a.step,a.data,a.out)
