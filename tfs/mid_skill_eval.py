"""CPU evaluation of live mid-layer compiled skill versus token mediation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tern import intref_hybrid_decode as HD
from . import mid_skill_data as D
from .mid_skill import Runner, Skill, run


def structural(cfg,params,skill):
    prompt=D.question(5,9,1)
    runners={m:Runner(cfg,params,skill,m,trace=True) for m in ('inline','off','zero')}
    for t in prompt:
        for r in runners.values():r.feed(t)
    on,off,zero=(runners[m] for m in ('inline','off','zero'))
    assert np.array_equal(off.logits,zero.logits)
    assert np.array_equal(on.events[0]['before'],off.blocks[-3][2])
    assert np.array_equal(on.base.KT[:2],off.base.KT[:2])
    assert np.array_equal(on.base.KS[:2],off.base.KS[:2])
    assert not np.array_equal(on.blocks[-1][2],off.blocks[-1][2])
    assert not np.array_equal(on.logits,off.logits)
    snapshots=[]
    for secret in ([D.NUM+2],[D.NUM+27,D.PAD,D.NUM+9]):
        r=Runner(cfg,params,skill);r.isolate()
        for t in secret:r.feed(t,0)
        lg=np.stack([r.feed(t,1).copy() for t in prompt])
        ix=np.flatnonzero(np.array(r.owners)==1)
        snapshots.append((lg,{k:getattr(r.base,k)[:,ix].copy() for k in ('KT','KS','VT','VS')}))
    assert np.array_equal(snapshots[0][0],snapshots[1][0])
    assert all(np.array_equal(snapshots[0][1][k],snapshots[1][1][k]) for k in snapshots[0][1])
    return dict(after_block=2, prefix_key_value_unchanged=True, disabled_zero_bridge_exact=True,
                private_prefix_and_length_isolated=True,
                injection_channels_changed=int(np.count_nonzero(on.events[0]['before']!=on.events[0]['after'])),
                final_residual_channels_changed=int(np.count_nonzero(on.blocks[-1][2]!=off.blocks[-1][2])),
                logits_changed=int(np.count_nonzero(on.logits!=off.logits)),
                upper_cache_cells_changed={k:int(np.count_nonzero(getattr(on.base,k)[2:]!=getattr(off.base,k)[2:]))
                                           for k in ('KT','KS','VT','VS')})


def score(step,data):
    cfg,params=HD.load_params(step);skill=Skill(data);books=D.codebooks()
    _,heldout,ood=D.cases()
    control=structural(cfg,params,skill)
    rows=[]
    for split,qs in [('heldout',heldout),('ood_operands',ood)]:
        modes=['inline','token','off','wrong_inline','wrong_token','late']
        for case,(a,b,book) in enumerate(qs):
            expected=D.LABEL+int(books[book,a+b]);wrong=(a+b+1)%31
            result=dict(split=split,a=a,b=b,book=book,expected=expected,wrong_result=wrong,
                        wrong_expected=D.LABEL+int(books[book,wrong]),conditions={})
            for mode in modes:
                kwargs={}
                delivery=mode
                if mode.startswith('wrong_'):
                    delivery=mode.split('_',1)[1];kwargs['override']=wrong
                if mode=='late':delivery='inline';kwargs['cut']=3
                answer,seconds,r=run(cfg,params,skill,D.question(a,b,book),delivery,**kwargs)
                result['conditions'][mode]=dict(answer=list(answer),correct=answer==(expected,D.END),
                    label_correct=answer[0]==expected,end_correct=answer[1]==D.END,
                    follows_wrong_result=answer[0]==result['wrong_expected'],
                    positions=len(r.tokens),layer_positions=len(r.tokens)*cfg.NL,skill_calls=r.skill_calls,
                    seconds=seconds,token_sha256=hashlib.sha256(np.asarray(r.tokens,'<i8').tobytes()).hexdigest())
            rows.append(result)
            if (case+1)%50==0 or case+1==len(qs):
                print(f'{split}: {case+1}/{len(qs)} cases',flush=True)
    summary={}
    for split in ('heldout','ood_operands'):
        group=[r for r in rows if r['split']==split]
        summary[split]={m:dict(total=len(group),correct=sum(r['conditions'][m]['correct'] for r in group),
                             label_correct=sum(r['conditions'][m]['label_correct'] for r in group),
                             follows_wrong_result=sum(r['conditions'][m]['follows_wrong_result'] for r in group))
                        for m in modes}
    # Separate warm, paired, counterbalanced timing. Construction is excluded
    # equally; skill execution, result delivery, and both answer decisions count.
    rng=np.random.default_rng(6401)
    for mode in ('inline','token'):
        run(cfg,params,skill,D.question(2,6,0),mode)
    timings=[]
    for repeat in range(3):
        for index in rng.permutation(len(heldout)):
            a,b,book=heldout[index]
            record=dict(repeat=repeat,case=int(index))
            for mode in rng.permutation(['inline','token']):
                answer,seconds,r=run(cfg,params,skill,D.question(a,b,book),mode)
                record[str(mode)]=seconds
            timings.append(record)
    per_mode={m:dict(total_seconds=sum(r[m] for r in timings),
                     median_ms=float(np.median([r[m] for r in timings])*1000)) for m in ('inline','token')}
    ratio=per_mode['inline']['total_seconds']/per_mode['token']['total_seconds']
    return dict(device='cpu',gpu_used=False,checkpoint=str(Path(step).name),
                config=dict(width=cfg.D,layers=cfg.NL,heads=cfg.H,vocabulary=cfg.V,seq=cfg.T),
                structural=control,summary=summary,timing=dict(repeats=3,pairs=len(timings),
                    mode_order='randomized per pair, seed 6401',initialization='excluded equally',
                    modes=per_mode,inline_over_token=ratio,raw=timings),episodes=rows,
                compute=dict(inline_positions=7,token_positions=8,inline_layer_positions=28,
                             token_layer_positions=32,inline_attention_scores=448,token_attention_scores=576),
                limitations=['Bounded structured addition; input routing and skill invocation are supplied.',
                             'Both delivery modes share a jointly trained toy checkpoint.',
                             'Frozen circuit and projection; the backbone learns the result interface.',
                             'Training precomputes input-only skill shifts; inference executes the circuit between blocks.',
                             'Late injection is an untrained placement ablation, not a separately optimized model.',
                             'CPU reference inference; no GPU, actor scheduling, or production checkpoint integration.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',type=Path);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=score(a.step,a.data)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ('episodes','timing')},indent=2),flush=True)
    print(json.dumps({k:v for k,v in r['timing'].items() if k!='raw'},indent=2),flush=True)
