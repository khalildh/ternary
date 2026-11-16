"""Annotate bounded graph tapes using authoritative CPU reference force schedules.

Loss masks are weights, never origin labels. Outputs do not alter input data.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import numpy as np
from tfs.native import file_sha256
from tfs.tooleval_native import layouts
from ternary.paths import ROOT

KINDS=('bind','calc','big','sort','vm','echo')


def registry(ts):
    b,c,g,s,v,e=[ts.get(k).lay for k in KINDS]
    return {
        'bind':dict(open=[b.BIND],handoff=[b.GO],terminal=[b.ERR]),
        'calc':dict(open=[c.CALC],closer=[c.EQ],terminal=[c.DONE,c.ERR]),
        'big':dict(open=[g.CALL],closer=[g.EQ],terminal=[g.DONE,g.ERR]),
        'sort':dict(open=list(s.ops),closer=[s.GO],terminal=[s.DONE,s.ERR]),
        'vm':dict(open=[v.RUN],closer=[v.GO],nonterminal=[v.HALT],terminal=[v.DONE,v.ERR]),
        'echo':dict(open=[e.RES],terminal=[e.END,e.NONE]),
    }


def annotate(step,source,out):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('requires TERN_NO_GPU=1')
    step,source,out=map(Path,(step,source,out))
    if out.exists():raise ValueError('requires a fresh annotation output')
    ts=layouts(step);reg=registry(ts)
    tools=[t for t in ts.tools if t.kind in KINDS]
    assert set(t.kind for t in tools)==set(KINDS)
    opens={token:kind for kind,item in reg.items() for token in item['open']}
    special={t['id'] for t in json.loads((step/'tokenizer.json').read_text())['added_tokens'] if t.get('special')}
    ids=np.load(source/'legacy_ids.npy');loss=np.load(source/'legacy_mask.npy');documents=np.load(source/'documents.npy')
    assert ids.ndim==loss.ndim==1 and len(ids)==len(loss)
    role=np.full(len(ids),-1,np.int8);mode=np.full(len(ids),-1,np.int8)
    prompt_end=[];summaries=[];counts=Counter();transitions=Counter()
    for number,row in enumerate(documents):
        start,end=map(int,row[:2]);doc=ids[start:end]
        assert len(doc)>4 and doc[0]==0 and doc[1]==2,(number,'unsupported header')
        user_end=np.flatnonzero(doc==4)
        assert len(user_end),(number,'missing user END')
        boundary=int(user_end[0])+1
        assert boundary<len(doc) and doc[boundary]==3,(number,'missing ASSISTANT marker')
        pe=start+boundary+1;prompt_end.append(pe)
        assert np.all(loss[start:pe]==0),(number,'supervised prompt')
        specs=[t.spec() for t in tools];expected=None;active=None;destination=None
        local=Counter()
        for pos in range(start,end):
            token=int(ids[pos]);weight=int(loss[pos]);forced=expected is not None
            if pos<pe:
                assert not forced,(number,pos,'forced inside prompt')
                role[pos]=0 if pos==start else 3
                mode[pos]=0 if start+2<=pos<pe-2 else 1
            else:
                if forced:
                    assert token==expected and weight==0,(number,pos,'forced mismatch',expected,token,weight)
                    assert active is not None,(number,pos,'forced outside a tool')
                    role[pos]=1;mode[pos]=1;local['forced']+=1
                else:
                    role[pos]=0
                    if active is None:
                        if token in opens:
                            active=opens[token];destination=None;mode[pos]=1;local['calls']+=1
                        elif token==4:
                            mode[pos]=1
                            assert pos==end-1,(number,pos,'nonfinal assistant END')
                        else:
                            assert token not in special,(number,pos,'unsupported idle special',token)
                            mode[pos]=0;local['idle_prose']+=1
                    else:
                        mode[pos]=1
                        if active=='bind' and token in opens and opens[token]!='bind':
                            assert destination is None,(number,pos,'multiple bind destinations')
                            destination=opens[token]
                    if weight==0:local['zero_weight_model_actions']+=1
            expected=next((x for x in [s.feed(token) for s in specs] if x is not None),None)
            if pos>=pe and forced and expected is None:
                allowed=set(reg[active]['terminal'])
                if active=='bind' and destination:allowed.update(reg[destination]['terminal'])
                assert token in allowed,(number,pos,'nonterminal force handback',active,token)
                active=None;destination=None;local['completed_force_spans']+=1
            if pos>start and loss[pos-1]==0 and weight==1:
                transitions[int(ids[pos-1])]+=1
                # Boundary can precede a new opener, but must have been idle.
                assert pos==pe or int(ids[pos-1]) in {t for x in reg.values() for t in x['terminal']},(number,pos,'mid-tool mask transition')
        assert expected is None and active is None and int(doc[-1])==4,(number,'unfinished source document')
        summaries.append(dict(document=number,start=start,end=end,prompt_end=pe,prompt_length=pe-start,**local))
        counts.update(local)
    assert np.all(role>=0) and np.all(mode>=0),'uncovered source positions'
    out.mkdir(parents=True)
    for name,value in [('role',role),('mode',mode),('prompt_end',np.array(prompt_end,np.int64))]:np.save(out/(name+'.npy'),value)
    report=dict(status='passed',backend='authoritative Python reference circuits on CPU',TERN_NO_GPU='1',
        no_native_launch=True,no_model=True,source=str(source.resolve()),step=str(step.resolve()),
        role_contract={'0':'MODEL, including zero-weight rejected skeletons; initial BOS','1':'actual FORCED from six reference specs','3':'opaque user/prompt markers except initial BOS'},
        mode_contract={'0':'raw natural-language bytes (opaque user payload or idle ordinary assistant prose)','1':'exact legacy frame (chat markers, controls, active-tool arguments, all forced tokens)'},
        prompt_end_contract='absolute exclusive legacy index immediately after ASSISTANT3',
        original_loss_mask='unchanged; consumer must retain original legacy_mask.npy independently of role',
        registry=reg,documents=len(documents),legacy_positions=len(ids),counts=dict(counts),
        mask0_to_1_previous_token_counts=dict(transitions),unsupported_source_cases=[],cases=summaries,
        limitations='Six-circuit graph tapes only. No provider, actor, filesystem, arbitrary quoted-control prompt, malformed or unfinished tool support asserted. Reference-spec validation is not a compiled circuit replay.',
        input_sha256={p.name:file_sha256(p) for p in sorted(source.iterdir()) if p.is_file()},
        package_sha256={p:file_sha256(step/p) for p in ['tools.json','tokenizer.json']},
        source_sha256={p:file_sha256(ROOT/p) for p in ['scripts/stage1_annotate_mixed_graph.py','tfs/tooleval_native.py','tfs/tools.py',
            'tfs/bind.py','tfs/calc.py','tfs/bignum.py','tfs/sort.py','tfs/vm.py','tfs/echo.py']},
        output_sha256={p.name:file_sha256(p) for p in sorted(out.glob('*.npy'))})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return {k:report[k] for k in ['status','source','documents','legacy_positions','counts','output_sha256']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('step');p.add_argument('source');p.add_argument('out');a=p.parse_args()
    print(json.dumps(annotate(a.step,a.source,a.out),indent=2))
