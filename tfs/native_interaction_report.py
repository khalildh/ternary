"""Archive all factorial/rescue outcomes and score the frozen interaction tests."""
from pathlib import Path
import gzip
import json
import shutil
from collections import Counter
import numpy as np
from .native_agent_discovery import case_key,write
from .native_agent_study import token_name
from .native_interaction_study import Trace
from .reglu_export_runtime import sha


def interaction(values):return np.asarray(values[0],np.int64)-values[1]-values[2]+values[3]


def vector_summary(x):
    x=np.asarray(x,np.int64)
    return dict(nonzero=int(np.count_nonzero(x)),maximum_absolute=int(np.max(np.abs(x))),l1=int(np.abs(x).sum()))


def domain(row):
    g=row['captures'][str(row['query']['tick'])]['groups']
    maximum=max(abs(v) for v in g['attended']);m=g['qmax'][0]
    value=maximum*((127<<32)//max(1,m))+(1<<31)
    return dict(valid=value<(1<<40),round32_input_max=value,exclusive_bound=1<<40)


def usable(row):
    return not row['error'] and row['halted'] and not row['fault'] and not row['truncated'] and row['prefix_aligned'] and domain(row)['valid']


def fingerprint(row):
    # Logit SHA records are meaningful too: a copied token alone is insufficient.
    return row['final_state_sha256'],row['records'],row['skill_events'],row['decision_logits']


def summarize(root,out,protocol):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(Path(protocol).read_text());cases=protocol['diagnostic_cases']+protocol['fresh_cases']
    paths=sorted(p for folder in ('factorial','rescue','separate_rescue','confirmation') for p in (root/folder).glob('*/*.json'))
    if len(paths)!=218:raise ValueError(f'Expected 218 complete runs; found {len(paths)}')
    rows=[dict(path=str(p.relative_to(root)),result=json.loads(p.read_text())) for p in paths]
    if len({(tuple(x['result']['case']),x['path']) for x in rows})!=218:raise ValueError('duplicate run')
    lookup={x['path']:x['result'] for x in rows}
    summaries=[]
    for case in cases:
        key=case_key(case);f=[lookup[f'factorial/{key}/{c}.json'] for c in ('N','B','C','BC')];tick=str(f[0]['query']['tick'])
        cap=[r['captures'][tick]['groups'] for r in f]
        stages={k:vector_summary(interaction([x[k] for x in cap])) for k in cap[0]}
        effective=[np.array(x['qcodes'],np.int64)*x['qscale'][0] for x in cap]
        stages['quant_effective_numerator']=vector_summary(interaction(effective))
        I=int(interaction([x['book_margin'] for x in f]))
        entry=dict(case=case,fresh=case in protocol['fresh_cases'],stage_interactions=stages,score_interaction=I,
            conditions={c:dict(margin=x['book_margin'],header=token_name(next(r['token'] for r in x['records'] if r['at']==x['query']['at'])),
                answer=x['answer'],usable=usable(x),numbers_preserved=x['question_numbers_preserved'],skill_events_preserved=x['skill_events_preserved']) for c,x in zip(('N','B','C','BC'),f)},
            P1=all(usable(r) for r in f) and stages['attended']['nonzero']==0 and stages['quant']['nonzero']>0 and stages['projected']['nonzero']>0)
        if entry['fresh']:
            fixed=[f[0]]+[lookup[f'confirmation/{key}/{c}-qmax-rescue.json'] for c in ('B','C','BC')]
        elif case in protocol['diagnostic_cases'][:2]:
            fixed=[f[0]]+[lookup[f'{"rescue" if c=="BC" else "separate_rescue"}/{key}/{c}-qmax-rescue.json'] for c in ('B','C','BC')]
        else:fixed=None
        if fixed:
            J=int(interaction([r['book_margin'] for r in fixed]));informative=abs(I)>=1000
            fixed_caps=[r['captures'][tick]['groups'] for r in fixed]
            entry['fixed_max_quant_interaction']=vector_summary(interaction([c['quant'] for c in fixed_caps]))
            entry['fixed_max_projected_interaction']=vector_summary(interaction([c['projected'] for c in fixed_caps]))
            entry.update(fixed_max_score_interaction=J,retained_ratio=None if I==0 else J/I,
                P2_informative=informative,P2=informative and all(usable(r) for r in fixed) and I*J>0 and abs(J)>=.5*abs(I))
        rescues={}
        for group in ('qmax','qcodes','qscale','quant','projected','residual','norm','ffn_input','ffn_codes','block'):
            folder='confirmation' if entry['fresh'] and group in ('qmax','quant') else 'rescue'
            rescues[group]={}
            for direction in ('rescue','reproduce'):
                path=f'{folder}/{key}/BC-{group}-{direction}.json'
                if path not in lookup:continue
                row=lookup[path];target=f[0] if direction=='rescue' else f[3]
                rescues[group][direction]=dict(margin=row['book_margin'],answer=row['answer'],header=token_name(row['target_header_token']),
                    valid=usable(row),same_full_outcome=fingerprint(row)==fingerprint(target),
                    same_final_state=row['final_state_sha256']==target['final_state_sha256'],
                    residual_score_error=row['book_margin']-target['book_margin'])
        entry['joint_rescues']=rescues;summaries.append(entry)
    probe_rows=json.loads((root/'diagnostic-probes.json').read_text())+json.loads((root/'fresh-probes.json').read_text())
    for entry in summaries:
        rr=[r for r in probe_rows if r['case']==entry['case']]
        assert len(rr)==4 and all(r['original_output_hashes_exact'] and r['three_backend_exact'] for r in rr)
        tick=min(map(int,rr[0]['capture']));byblock=[]
        for d in range(4):
            cap=[x['capture'][str(tick+d)] for x in rr]
            inp=interaction([x['input_x'] for x in cap]);block=interaction([x['groups']['block'] for x in cap])
            norm=[np.asarray(x['probes']['input_norm'][:128],np.int64)*x['probes']['input_norm'][128] for x in cap]
            byblock.append(dict(block=d+1,input_x=vector_summary(inp),input_norm_effective=vector_summary(interaction(norm)),output=vector_summary(block)))
        key=case_key(entry['case']);fN=lookup[f'factorial/{key}/N.json'];fBC=lookup[f'factorial/{key}/BC.json']
        rN=lookup[f'rescue/{key}/BC-norm-reproduce.json'];rBC=lookup[f'rescue/{key}/BC-norm-rescue.json']
        I=int(interaction([r['book_margin'] for r in (fN,rN,rBC,fBC)]))
        entry.update(residual_ffn_cross=dict(blocks=byblock,score_interaction=I),
            P3=all(usable(r) for r in (fN,rN,rBC,fBC)) and byblock[0]['output']['nonzero']==0 and byblock[1]['input_x']['nonzero']==0 and byblock[1]['input_norm_effective']['nonzero']>0 and I!=0)
    controls=[];shams=[]
    for x in rows:
        r=x['result'];label=r['experiment']['label'];key=case_key(r['case'])
        if label.endswith('-sham'):
            shams.append(dict(path=x['path'],exact=fingerprint(r)==fingerprint(lookup[f'factorial/{key}/N.json'])))
        if '-quant-' in label and not label.endswith('-sham'):
            cond,_,direction=label.split('-');target=lookup[f'factorial/{key}/{"N" if direction=="rescue" else cond}.json']
            controls.append(dict(path=x['path'],exact=fingerprint(r)==fingerprint(target)))
    baseline=[]
    for c in cases:
        t=Trace(root/'traces'/case_key(c));baseline.append(dict(case=c,result=t.result,query=t.query,ticks=t.T,states_sha256=sha(t.path/'states.npy')))
    def gz(name,obj):
        data=json.dumps(obj,separators=(',',':')).encode();(out/name).write_bytes(gzip.compress(data,mtime=0));return dict(file=name,sha256=sha(out/name),uncompressed_bytes=len(data))
    archives=[gz('runs.json.gz',rows),gz('baselines.json.gz',baseline),gz('query_probes.json.gz',probe_rows)]
    fresh=[e for e in summaries if e['fresh']]
    result=dict(scope='Full d128/L4 recurrent toy, CPU native C; one checkpoint. Fresh cases are separate from discovery, not unseen in model training.',
        run_count=len(rows),by_folder=dict(Counter(x['path'].split('/')[0] for x in rows)),
        error_runs=[dict(path=x['path'],error=x['result']['error']) for x in rows if x['result']['error']],
        domain_violations=[dict(path=x['path'],**domain(x['result'])) for x in rows if not domain(x['result'])['valid']],
        baseline=dict(cases=len(baseline),ticks=sum(x['ticks'] for x in baseline),raw_scalars=sum(x['result']['raw_values_checked'] for x in baseline),all_correct=all(x['result']['correct'] for x in baseline)),
        predictions={k:dict(passed=sum(bool(e.get(k)) for e in fresh),total=len(fresh)) for k in ('P1','P2','P3')},
        cases=summaries,shams=shams,full_quantizer_controls=controls,
        probe_validation=dict(runs=len(probe_rows),ticks=4*len(probe_rows),raw_scalars=4*len(probe_rows)*171752,all_three_backend_exact=True),
        artifact=dict(manifest_sha256=sha(root/'native/manifest.json'),library_sha256=sha(root/'native/program.so'),source_sha256=json.loads((root/'native/manifest.json').read_text())['source_sha256']),archives=archives)
    write(out/'summary.json',result)
    for src,dest in [('boundaries.json','boundaries.json'),('native/manifest.json','native_manifest.json'),('native/build.json','native_build.json')]:shutil.copyfile(root/src,out/dest)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--protocol',required=True)
    a=p.parse_args();s=summarize(a.root,a.out,a.protocol);print(json.dumps({k:s[k] for k in ('run_count','baseline','predictions','probe_validation')},indent=2))
