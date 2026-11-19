"""Archive every native-code discovery outcome and summarize frozen predictions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from .native_agent_discovery import Trace,case_key,write,D
from .reglu_export_runtime import sha


def prefix(result,at):
    return [(r['token'],r['owner'],r['state']) for r in result['records'] if r['at']<at]


def book_margin(result,at):
    d=next((d for d in result['decision_logits'] if d['at']==at),None)
    return None if d is None or d['forced'] else d['logits'][D.BOOK_B]-d['logits'][D.BOOK_A]


def valid(row):return not row['error'] and row['halted'] and not row['fault'] and not row['truncated']


def question_numbers(row):
    return [(r['at'],r['owner'],r['token']) for r in row['records'] if r['owner']==0 and r['state']['request'] and D.NUM<=r['token']<D.LABEL]


def summarize(root,exported,out):
    root,exported,out=map(Path,(root,exported,out));out.mkdir(parents=True,exist_ok=True)
    all_jobs=json.loads((root/'jobs.json').read_text())+json.loads((root/'confirmation-jobs.json').read_text())
    for name in ('book-question-jobs.json','book-head-jobs.json','book-routing-jobs.json'):
        all_jobs+=json.loads((root/name).read_text())
    missing=[j['out'] for j in all_jobs if not Path(j['out']).exists()]
    if missing:raise ValueError(f'{len(missing)} unfinished experiments')
    rows=[]
    for job in all_jobs:
        row=json.loads(Path(job['out']).read_text())
        if row['job']!=job:raise ValueError('job identity mismatch')
        rows.append(dict(path=str(Path(job['out']).relative_to(root)),result=row))
    # Deterministic gzip; complete records, logits and failures are retained.
    payload=''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows).encode()
    (out/'runs.jsonl.gz').write_bytes(gzip.compress(payload,mtime=0))
    traces=[Trace(p.parent) for p in sorted((root/'traces').glob('*/trace.json'))]
    baselines=[dict(case=t.case,ticks=t.T,manifest_sha256=t.meta['manifest_sha256'],
          states_sha256=sha(t.path/'states.npy'),predicates_sha256=sha(t.path/'predicates.npy'),result=t.result) for t in traces]
    (out/'baselines.json.gz').write_bytes(gzip.compress(json.dumps(baselines,separators=(',',':')).encode(),mtime=0))
    write(out/'baseline_index.json',[{k:v for k,v in b.items() if k!='result'} | dict(
        correct=b['result']['correct'],raw_scalars_checked=b['result']['raw_values_checked'],
        raw_output_sha256=b['result']['raw_output_sha256']) for b in baselines])
    screen=[x['result'] for x in rows if x['path'].startswith('screen/')]
    def outcome(x):
        if x['error']:return 'error'
        if x['fault']:return 'fault'
        if x['truncated']:return 'truncated'
        return 'completed_answer_change' if x['effect']['answer_changed'] else 'completed_same_answer'
    units=json.loads((root/'units.json').read_text());flat=[u for v in units.values() for u in v]
    index=[]
    by_path={x['path']:x['result'] for x in rows}
    for family,group in units.items():
        for u in group:
            entry=dict(family=family,**u)
            if not u['different_predicates']:entry['outcome']='exact_boolean_noop'
            else:
                row=by_path[f"screen/{family}/{u['component']}-{u['phase']}.json"]
                entry.update(outcome=outcome(row),answer=row['answer'],error=row['error'],effect=row['effect'],margin_effect=row['margin_effect'])
            index.append(entry)
    write(out/'screen_index.json',index)
    selections=json.loads((root/'confirmation-selections.json').read_text());h1=[];h2=[];controls=[]
    for s in selections:
        own=Trace(root/'traces'/case_key(s['case'])).result;stem=s['family']+'-'+s['direction'];q=s['query']
        c=json.loads((root/'confirmation'/f'{stem}-early-control.json').read_text())
        controls.append(dict(case=s['case'],valid=valid(c),state_identical=c['effect']['state_identical'],behavior_unchanged=c['effect']['behavior_unchanged']))
        if q is None:continue
        row=json.loads((root/'confirmation'/f'{stem}-transfer.json').read_text())
        target=next((r for r in row['records'] if r['at']==q['at']),None)
        d=dict(case=s['case'],query=q,valid=valid(row),target_token=target['token'] if target else None,
               donor_book_selected=bool(target and target['token']==D.BOOK_A+(1-s['case'][3])),
               question_numbers_preserved=question_numbers(own)==question_numbers(row),
               skill_events_preserved=own['skill_events']==row['skill_events'],skill_event_count=len(own['skill_events']),
               has_numeric_skill_evidence=bool(own['skill_events']),answer=row['answer'],error=row['error'])
        d['pass']=all(d[k] for k in ('valid','donor_book_selected','question_numbers_preserved','skill_events_preserved'));h1.append(d)
        if s['family'] not in ('delegate','chain','siblings'):continue
        clean=book_margin(own,q['at']);effects={};eligible=True
        for name in ('book0','book3','self3'):
            row=json.loads((root/'confirmation'/f'{stem}-{name}.json').read_text());m=book_margin(row,q['at'])
            aligned=prefix(own,q['at'])==prefix(row,q['at']);ok=valid(row) and aligned and m is not None
            eligible=eligible and ok
            effects[name]=dict(valid=valid(row),prefix_aligned=aligned,margin=m,delta=None if m is None else m-clean,
                               answer=row['answer'],error=row['error'])
        effect=lambda name:abs(effects[name]['delta'])
        passed=eligible and effect('self3')>10*effect('book3') and effect('book0')>10*effect('book3')
        h2.append(dict(case=s['case'],query=q,clean_margin=clean,effects=effects,valid=eligible,passed=passed))
    controls_full=[x['result'] for x in rows if x['path'].startswith('controls/')]
    build=json.loads((exported/'build.json').read_text());manifest=json.loads((exported/'manifest.json').read_text())
    summary=dict(scope='One full trained d128/L4 recurrent toy, exported native C, CPU; not production M5c.',
        screen=dict(total_units=len(flat),components=len(set(u['component'] for u in flat)),phases=6,families=2,
                    exact_boolean_noops=sum(u['different_predicates']==0 for u in flat),executed=len(screen),outcomes=dict(Counter(map(outcome,screen))),
                    errors=dict(Counter(x['error'] for x in screen if x['error'])),
                    same_answer_same_behavior=sum(valid(x) and x['effect']['behavior_unchanged'] for x in screen)),
        baseline=dict(cases=len(traces),ticks=sum(t.T for t in traces),raw_scalars_checked=sum(t.result['raw_values_checked'] for t in traces),
                      all_correct=all(t.result['correct'] for t in traces)),
        self_replay=[dict(case=x['case'],valid=valid(x),state_identical=x['effect']['state_identical'],behavior_unchanged=x['effect']['behavior_unchanged'],changed_branch_decisions=x['changed_branch_decisions']) for x in controls_full],
        experiment_counts=dict(primary=len(screen),self_replay=len(controls_full),localization=sum(x['path'].startswith('localization/') for x in rows),confirmation=sum(x['path'].startswith('confirmation/') for x in rows),total=len(rows)),
        H1=dict(passed=sum(x['pass'] for x in h1),total=len(h1),cases=h1),H2=dict(passed=sum(x['passed'] for x in h2),total=len(h2),cases=h2),
        early_controls=controls,
        artifact=dict(manifest_sha256=sha(exported/'manifest.json'),library_sha256=build['library_sha256'],source_sha256=manifest['source_sha256'],branches=manifest['gates'],provenance=manifest['native_survey']['provenance']),
        archive=dict(file='runs.jsonl.gz',sha256=sha(out/'runs.jsonl.gz'),uncompressed_sha256=hashlib.sha256(payload).hexdigest()))
    for name in ('units.json','confirmation-selections.json','cache_validation.json','convergence_validation.json',
                 'book-query-attention.json','paired-query-observation.json','head-source-windows.json','book-routing-windows.json','screen_auxiliary_cases.json'):
        if (root/name).exists():shutil.copyfile(root/name,out/name)
    shutil.copyfile(exported/'manifest.json',out/'instrumentation_manifest.json')
    shutil.copyfile(exported/'build.json',out/'native_build.json')
    write(out/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--exported',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();s=summarize(a.root,a.exported,a.out)
    print(json.dumps({k:s[k] for k in ('screen','baseline','experiment_counts')},indent=2))
    print('H1',s['H1']['passed'],s['H1']['total'],'H2',s['H2']['passed'],s['H2']['total'])


if __name__=='__main__':main()
