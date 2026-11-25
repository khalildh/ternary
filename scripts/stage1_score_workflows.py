"""Score natural-prompt workflow runs by operations, arguments, order and results.

Consumes traces from tryte_hnet_{baseline_workflow,workflow}.tern. The driver's
wholetraceexact against the prompt-boundary sentinel is deliberately ignored.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from tfs.native import file_sha256
from tfs.session2 import layouts,verify_bundle
from tfs.skill_bind_adapter import verify as verify_binding
from tfs.actor_registry import CAPABILITY_ORDER,OPERATIONS


def number(tokens,lay):
    digits=getattr(lay,'dval',{})
    if not tokens or any(int(t) not in digits for t in tokens):return None
    return int(''.join(str(digits[int(t)]) for t in tokens))


def arguments(kind,request,lite,pieces):
    if not request:return None
    lay=lite.get(kind).lay;body=list(map(int,request[1:-1]))
    if kind=='fs':
        op={lay.WRITE:'write',lay.READ:'read',lay.LIST:'list',lay.DELETE:'delete'}.get(request[0])
        if request[-1]!=lay.END or op is None:return None
        def text(tokens):
            try:return b''.join(pieces(int(t)) for t in tokens).decode('utf8')
            except (UnicodeDecodeError,IndexError):return None
        if op=='list':return {} if not body else None
        if op=='write':
            if lay.TEXT not in body:return None
            sep=body.index(lay.TEXT);path=text(body[:sep]);value=text(body[sep+1:])
            return None if path is None or value is None else dict(path=path,text=value)
        path=text(body)
        return None if path is None else dict(path=path)
    if kind=='calc':
        ops=[i for i,t in enumerate(body) if t in lay.ops]
        if len(ops)!=1 or request[-1]!=lay.EQ:return None
        i=ops[0];a,b=number(body[:i],lay),number(body[i+1:],lay)
        return None if a is None or b is None else dict(a=a,b=b)
    if kind=='sort':
        if request[-1]!=lay.GO:return None
        parts=[[]]
        for token in body:
            if token==lay.SEP:parts.append([])
            else:parts[-1].append(token)
        values=[number(part,lay) for part in parts]
        return None if any(x is None for x in values) else dict(items=values)
    return None


def extract_actions(trace,ledger,lite,pieces):
    count=int(ledger[1]);records=ledger[3:3+6*count].reshape(-1,6)
    starts=np.flatnonzero(np.diff(np.r_[0,trace[:,16]])>0) if len(trace) else np.array([],int)
    result=[]
    for index,record in enumerate(records):
        ticket,actor,epoch,cap,op,status=map(int,record)
        kind=CAPABILITY_ORDER[cap] if 0<=cap<len(CAPABILITY_ORDER) else 'unknown'
        operation=next((n for n,i in OPERATIONS.get(kind,{}).items() if i==op),None)
        item=dict(ticket=ticket,actor=actor,epoch=epoch,capability=kind,operation=operation,status=status,
                  arguments=None,results=[],binding=False,terminal_observed=False)
        if index>=len(starts):result.append(item);continue
        start=int(starts[index]);end=int(starts[index+1]) if index+1<len(starts) else len(trace)
        rows=trace[start:end];item['binding']=bool(rows[0,18]==1)
        if kind=='echo':
            # copy_latest has no argument body. Only a consumed successful END
            # proves a completed copy; NONE, failure, and truncated echoes stay
            # visible to comparison as extra/unsuccessful calls.
            lay=lite.get('echo').lay
            if operation=='copy_latest' and rows[0,0]==lay.RES and rows[0,1]==0:
                terminal=np.flatnonzero((rows[:,0]==lay.END)&(rows[:,1]==1)&
                                        (rows[:,7]==cap)&(rows[:,8]==1))
                if len(terminal):
                    stop=int(terminal[0])
                    if stop>0 and np.all(rows[1:stop+1,1]==1):
                        item['arguments']={};item['terminal_observed']=True
                        item['results']=rows[1:stop+1,0].astype(int).tolist()
            result.append(item);continue
        if kind not in ('fs','calc','sort'):result.append(item);continue
        lay=lite.get(kind).lay;close=lay.END if kind=='fs' else lay.EQ if kind=='calc' else lay.GO
        at=0;source=0
        if item['binding']:
            go=np.flatnonzero((rows[:,0]==lite.get('bind').lay.GO)&(rows[:,1]==1))
            if not len(go):result.append(item);continue
            at=int(go[0])+1;source=1
        if at>=len(rows):result.append(item);continue
        finishes=np.flatnonzero((rows[at:,0]==close)&(rows[at:,1]==source))
        if not len(finishes):result.append(item);continue
        close_at=at+int(finishes[0]);req=rows[at:close_at+1]
        if not np.all(req[:,1]==source):result.append(item);continue
        item['arguments']=arguments(kind,req[:,0].tolist(),lite,pieces)
        terminal=np.flatnonzero((rows[close_at+1:,7]==cap)&(rows[close_at+1:,8]>0))
        if len(terminal):
            stop=close_at+1+int(terminal[0]);item['terminal_observed']=True
            item['results']=[int(r[0]) for r in rows[close_at+1:stop+1] if r[1]==1]
        result.append(item)
    return result


def successful_copy_companion(action):
    return (action['capability']=='echo' and action['operation']=='copy_latest' and
            action['status']==2 and action['terminal_observed'] and action['arguments']=={})


def compare(expected,actual):
    # Keep raw actions for ticket success, auditing, and external budget checks.
    # An explicitly requested echo remains part of the requested operation list.
    raw=actual
    if not any(e['capability']=='echo' and e['operation']=='copy_latest' for e in expected):
        actual=[a for a in actual if not successful_copy_companion(a)]
    pairs=list(zip(expected,actual));same_count=len(expected)==len(actual)
    wanted=[(x['capability'],x['operation']) for x in expected]
    got=[(x['capability'],x['operation']) for x in actual]
    scores=dict(operation_multiset=sorted(wanted)==sorted(got,key=lambda x:(str(x[0]),str(x[1]))),
                operation_order=wanted==got,call_count=same_count,
                arguments=same_count and all(a['arguments']==e['arguments'] for e,a in pairs),
                results=same_count and all(a['results']==e['results'] and a['terminal_observed'] for e,a in pairs),
                binding_requirements=same_count and all(not e['binding'] or a['binding'] for e,a in pairs),
                successful_tickets=all(a['status']==2 for a in raw) and same_count)
    scores['workflow']=all(scores.values())
    return scores


def write_scores(run,result):
    target=Path(run)/'structured_scores.json'
    if target.exists():
        previous=target.read_bytes()
        if json.loads(previous).get('version')==1:
            backup=target.with_name('structured_scores.v1.json')
            if backup.exists() and backup.read_bytes()!=previous:
                raise ValueError('existing v1 score backup differs; refusing to overwrite it')
            if not backup.exists():backup.write_bytes(previous)
    target.write_text(json.dumps(result,indent=2)+'\n')


def score(data,run):
    data,run=map(Path,(data,run));manifest=json.loads((data/'manifest.json').read_text())
    if file_sha256(data/'cases.json')!=manifest['cases_sha256']:raise ValueError('heldout cases changed')
    for name,digest in manifest['data_hashes'].items():
        if file_sha256(data/name)!=digest:raise ValueError('heldout input changed: '+name)
    cases=json.loads((data/'cases.json').read_text());package=Path(manifest['package'])
    metadata=json.loads((Path(manifest['source_checkpoint'])/'tools.json').read_text());lite=layouts(metadata)
    codec=package/'fs/codec';spans=np.load(codec/'token_piece_offsets.npy');payload=np.load(codec/'token_piece_bytes.npy')
    def pieces(token):
        offset,length=map(int,spans[token]);return bytes(payload[offset:offset+length])
    summary=np.load(run/'cases.npy');configuration=(run/'configuration.txt').read_text().splitlines()
    if len(configuration)!=10:raise ValueError('workflow CLI contract differs')
    supplied_data=Path(configuration[1])
    if file_sha256(supplied_data/'manifest.json')!=file_sha256(data/'manifest.json'):
        raise ValueError('run used a different heldout corpus')
    verify_bundle(Path(configuration[4])/'session',manifest['session_manifest_sha256'])
    verify_binding(configuration[9],manifest['binding_manifest_sha256'],manifest['session_manifest_sha256'])
    limit=int(configuration[6]);ledger_limit=int(np.load(package/'calls/config.npy')[2]);rows=[]
    for local,row in enumerate(summary):
        index,events,status=int(row[0]),int(row[2]),int(row[5]);case=cases[index]
        trace=np.load(run/f'trace_{local}.npy')[:events];ledger=np.load(run/f'ledger_{local}.npy')
        actual=extract_actions(trace,ledger,lite,pieces);parts=compare(case['program'],actual)
        stop=bool(status==1 and events and trace[-1,0]==4 and trace[-1,1]==0 and trace[-1,18]==0 and trace[-1,19]<0)
        budgets=dict(charged_calls=int(ledger[1]),call_limit=ledger_limit,events=events,event_limit=limit,
                     event_budget_hit=status==0,cache_limit_hit=status==4,within_call_limit=int(ledger[1])<=ledger_limit,
                     within_event_limit=events<=limit)
        parts.update(stop=stop,budget=budgets['within_call_limit'] and budgets['within_event_limit'] and
                     not budgets['event_budget_hit'] and not budgets['cache_limit_hit'])
        parts['workflow']=all(v for k,v in parts.items() if k!='workflow')
        failure_category={0:'event_budget',1:'completed',2:'malformed_frame',3:'protocol_blocked',4:'cache_budget'}.get(status,'unknown')
        rows.append(dict(index=index,id=case['id'],status=status,failure_category=failure_category,scores=parts,budgets=budgets,actual_actions=actual,
                         trace_sha256=file_sha256(run/f'trace_{local}.npy'),ledger_sha256=file_sha256(run/f'ledger_{local}.npy')))
    keys=list(rows[0]['scores']) if rows else []
    result=dict(version=2,cases=len(rows),successes={key:sum(int(r['scores'][key]) for r in rows) for key in keys},
                status_counts={name:sum(r['failure_category']==name for r in rows) for name in ['completed','protocol_blocked','malformed_frame','event_budget','cache_budget','unknown']},
                corpus_manifest_sha256=file_sha256(data/'manifest.json'),configuration=configuration,
                comparison_scope='requested operations exclude unrequested successful terminal-observed echo.copy_latest companions; raw actions, ticket statuses and budgets retain every call',
                exact_english_or_sentinel_match_used=False,policy_scope='model-selected runs only if input traces came from unmodified whole-workflow drivers',
                rows=rows)
    write_scores(run,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data');p.add_argument('run');a=p.parse_args()
    print(json.dumps(score(a.data,a.run),indent=2))
