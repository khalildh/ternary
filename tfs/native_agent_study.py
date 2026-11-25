"""Ask causal questions about the agent by changing its exported C branches.

Reports answers, actor conversations, skill delivery, faults and first behavioral
divergence. Experiments run native code; provenance is not loaded here. Boolean
replay is tick/context aligned and never copies donor arithmetic/activations.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import actor_mid_data as D
from .exported_reglu import ExportedNetwork
from .native_agent_runtime import CodeProgram
from .recurrent_actor import Run
from .reglu_export_runtime import Program, sha


def token_name(t):
    if D.NUM<=t<D.LABEL:return str(t-D.NUM)
    if D.LABEL<=t<D.V:return f'label{t-D.LABEL}'
    names='BOS ASK GO PUBLISH RET RESULT DONE ERROR QUOTE QEND PAD UNKNOWN BOOK_A BOOK_B BOOK_RAW + = DELEGATE NEST SIBLINGS CHAIN THEN DEEP'.split()
    return names[t] if 0<=t<len(names) else f'invalid:{t}'


class CodeNetwork(ExportedNetwork):
    def __init__(self,directory,*,reference=None,experiment=None,donor=None):
        super().__init__(directory)
        self.program=CodeProgram(directory)
        self.reference=reference
        self.experiment=experiment or {}
        self.donor=donor
        self.decisions=[];self.contexts=[];self.profiles=defaultdict(lambda:dict(evaluations=0,positive=0,changed=0))
        self.raw_values_checked=0;self.output_hash=hashlib.sha256();self.tick=0

    def scalar(self,flat,name):return int(flat[self.layout[name]['start']])

    def step(self,flat):
        # Use the same observable execution context for recipient and donor.
        context=tuple(self.scalar(flat,k) for k in ('phase','at','ctx_owner','ctx_address'))
        phase=context[0];self.tick+=1
        exp=self.experiment
        active=bool(exp) and (exp.get('phase') is None or phase==exp['phase']) and (
            exp.get('tick') is None or self.tick==exp['tick'])
        if active and exp['mode']=='replay':
            i=self.tick-1
            if self.donor is None or i>=len(self.donor.contexts) or context!=self.donor.contexts[i]:
                raise ValueError('donor execution context does not align')
            self.program.configure(exp['component'],mode='replay',donor=self.donor.decisions[i],sites=exp.get('sites'))
        elif active:
            self.program.configure(exp['component'],mode=exp['mode'],sites=exp.get('sites'))
        else:self.program.configure()
        try:
            output=self.program.step(flat)
        finally:
            # Include evaluated branches even when later arithmetic faults.
            for component,counts in self.program.profile().items():
                row=self.profiles[f'{component}@phase{phase}']
                for key,value in counts.items():row[key]+=value
        self.decisions.append(bytes(self.program.decisions));self.contexts.append(context)
        result=np.frombuffer(output,dtype=np.int64).copy()
        self.output_hash.update(result.astype('<i8').tobytes())
        if self.reference is not None:
            expected=np.frombuffer(self.reference.step(flat),dtype=np.int64)
            np.testing.assert_array_equal(result,expected,err_msg=f'instrumentation changed tick {self.tick}')
            self.raw_values_checked+=len(result)
        return result


def run_case(directory,case,*,reference=None,experiment=None,donor=None):
    net=CodeNetwork(directory,reference=reference,experiment=experiment,donor=donor)
    run=Run(net);error=None;start=time.perf_counter()
    try:run.run(D.prompt(case),net.meta['capacity'])
    except (ArithmeticError,ValueError) as exc:error=str(exc)
    answer=run.public_answer();expected=D.teacher(case,'inline')[3]
    actors=[]
    for owner in sorted(set(run.owners)):
        transcript=[token_name(t) for t,o in zip(run.tokens,run.owners) if o==owner]
        actors.append(dict(owner=owner,transcript=transcript,
                           published=[token_name(t) for t in run.public_answer(owner)]))
    halted=bool(run.regs['halt']);fault=int(run.state['fault'][0])
    result=dict(case=list(case),experiment=experiment or dict(mode='natural'),
        answer=[token_name(t) for t in answer],expected=[token_name(t) for t in expected],
        correct=not error and halted and not fault and answer==expected,
        halted=halted,fault=fault,error=error,truncated=not error and not halted and not fault,
        ticks=run.ticks,seconds=time.perf_counter()-start,actors=actors,
        actor_count=len(actors),delegation_requests=sum(t==D.ASK for t in run.tokens),
        skill_events=run.events,records=run.records,
        branch_profile=dict(net.profiles),changed_branch_decisions=sum(v['changed'] for v in net.profiles.values()),
        raw_values_checked=net.raw_values_checked,raw_output_sha256=net.output_hash.hexdigest(),
        final_state_sha256=hashlib.sha256(b''.join(v.tobytes() for v in run.state.values())).hexdigest())
    return result,net


def compare(clean,changed):
    first=None
    for a,b in zip(clean['records'],changed['records']):
        if any(a[k]!=b[k] for k in ('token','owner','forced','state')):
            first=dict(position=a['at'],clean_token=token_name(a['token']),
                       changed_token=token_name(b['token']),clean_owner=a['owner'],changed_owner=b['owner'],
                       control_changes={k:[a['state'][k],b['state'][k]] for k in a['state'] if a['state'][k]!=b['state'][k]},
                       forced_change=None if a['forced']==b['forced'] else [a['forced'],b['forced']])
            break
    if first is None and len(clean['records'])!=len(changed['records']):
        first=dict(prefix_records=min(len(clean['records']),len(changed['records'])),length_changed=True)
    return dict(answer_changed=clean['answer']!=changed['answer'],
        actor_count_delta=changed['actor_count']-clean['actor_count'],
        delegation_request_delta=changed['delegation_requests']-clean['delegation_requests'],
        skill_event_delta=len(changed['skill_events'])-len(clean['skill_events']),
        skill_values_changed=clean['skill_events']!=changed['skill_events'],
        behavior_unchanged=clean['actors']==changed['actors'] and clean['skill_events']==changed['skill_events']
            and clean['halted']==changed['halted'] and clean['fault']==changed['fault'] and not changed['error'],
        state_identical=clean['final_state_sha256']==changed['final_state_sha256'],
        first_behavioral_divergence=first)


CASES=(('leaf',2,3,0),('leaf',2,3,1),('delegate',4,7,1),('nested',5,3,0),
       ('chain',2,3,0,4),('siblings',1,9,1,3,5))


def finding(row):
    """Bounded claims from observable outcomes, not automatic semantic discovery."""
    effect=row.get('effect')
    if not effect:return 'Natural execution, checked against the original native program.'
    if row['error']=='donor execution context does not align':
        return 'The experiment stopped because donor context did not align; there is no completed causal comparison.'
    if row['error'] or row['fault'] or row['truncated']:
        return 'Completion failed under the intervention; this does not isolate an answer mechanism.'
    if not row['changed_branch_decisions']:
        return 'No predicate decision actually changed; this is not evidence of dispensability.'
    if effect['state_identical']:
        return 'Predicate decisions changed, but the complete final state was identical on this task.'
    if effect['behavior_unchanged']:
        return 'Internal state changed while the observed conversation, skills and answer stayed the same.'
    if effect['answer_changed'] and not effect['skill_values_changed']:
        return 'The answer changed despite identical skill events: the altered code affects use of the available result.'
    if effect['answer_changed']:
        return 'The answer and execution changed; inspect the first divergence and actor transcripts to localize the effect.'
    return 'The execution changed but the final answer was preserved.'


def write_report(out,summary,results):
    out=Path(out)
    lines=['# Native code interventions: agent findings','',
        f"Natural execution matched the original native program on {summary['baseline_runs']} runs, "
        f"{summary['baseline_ticks']:,} ticks and {summary['baseline_raw_values_checked']:,} raw scalar comparisons.",'',
        'These experiments change C predicates, not donor activation values. Every outcome, including failures and nulls, is retained in [runs.jsonl](runs.jsonl).','',
        '| Run | Task | Code intervention | Answer | Correct | Completion | Changed decisions |',
        '|---:|---|---|---|---|---|---:|']
    for row in results:
        e=row['experiment']
        label='natural' if e['mode']=='natural' else f"{e['mode']} {e['component']} / phase {e['phase']}"
        if e.get('tick') is not None:label+=f" / tick {e['tick']}"
        completion='error' if row['error'] else 'fault' if row['fault'] else 'halted' if row['halted'] else 'budget exhausted'
        lines.append(f"| {row['id']} | {', '.join(map(str,row['case']))} | {label} | {' '.join(row['answer']) or '(none)'} | {row['correct']} | {completion} | {row['changed_branch_decisions']:,} |")
    lines+=['','## What each intervention establishes','']
    for row in results:
        if 'effect' not in row:continue
        lines.append(f"- **Run {row['id']}:** {finding(row)}")
        first=row['effect']['first_behavioral_divergence']
        if first and 'clean_token' in first:
            lines[-1]+=f" First behavioral divergence: position {first['position']}, {first['clean_token']} → {first['changed_token']} (owner {first['clean_owner']} → {first['changed_owner']})."
            if first.get('control_changes'):lines[-1]+=f" Control changes: `{json.dumps(first['control_changes'],sort_keys=True)}`."
    lines+=['','## Limits','',*('- '+limit for limit in summary['limits']),'']
    (out/'report.md').write_text('\n'.join(lines))


def standalone_check(directory,expected):
    """Reproduce one complete audited run with only five exported package files."""
    from array import array
    directory=Path(directory);program=CodeProgram(directory)
    initial=program.fresh();layout=program.manifest['layout']
    prompt=D.prompt(expected['case'])
    initial[layout['p']['start']:layout['p']['start']+len(prompt)]=array('q',prompt)
    initial[layout['prompt_length']['start']]=len(prompt)
    initial[layout['budget']['start']]=program.manifest['meta']['capacity']
    if sys.byteorder!='little':initial.byteswap()
    experiment=expected['experiment']
    if experiment['mode'] not in ('natural','close'):
        raise ValueError('isolated check requires a natural or close run')
    with tempfile.TemporaryDirectory(prefix='native-agent-isolated-') as temp:
        root=Path(temp)
        files=['program.py','program.so','manifest.json','build.json','code_tools.py']
        for name in files:shutil.copyfile(directory/name,root/name)
        (root/'input.bin').write_bytes(initial.tobytes())
        (root/'experiment.json').write_text(json.dumps(experiment))
        (root/'check.py').write_text(ISOLATED_CHECK)
        result=subprocess.run([sys.executable,'-I','-S',str(root/'check.py')],cwd=root,
                              check=True,text=True,capture_output=True)
        report=json.loads(result.stdout)
    assert report['raw_output_sha256']==expected['raw_output_sha256']
    assert report['ticks']==expected['ticks']
    assert report['changed_branch_decisions']==expected['changed_branch_decisions']
    return dict(**report,case=expected['case'],experiment=experiment,exact=True,
        files=files,site_packages=False,repository_imports=False,archive_present=False,
        manifest_sha256=sha(directory/'manifest.json'),library_sha256=sha(directory/'program.so'))


ISOLATED_CHECK = '''from pathlib import Path
import sys,json,hashlib
from array import array
root=Path(__file__).parent
sys.path.insert(0,str(root))
from code_tools import CodeProgram
p=CodeProgram(root);m=p.manifest
state=array('q');state.frombytes((root/'input.bin').read_bytes())
if sys.byteorder!='little':state.byteswap()
experiment=json.loads((root/'experiment.json').read_text())
h=hashlib.sha256();changed=0
for tick in range(1,m['meta']['capacity']*m['meta']['ticks_per_token']+2):
    active=experiment['mode']=='close' and state[m['layout']['phase']['start']]==experiment['phase'] and (experiment.get('tick') is None or tick==experiment['tick'])
    if active:p.configure(experiment['component'],mode='close',sites=experiment.get('sites'))
    else:p.configure()
    out=p.step(state)
    raw=array('q',out)
    if sys.byteorder!='little':raw.byteswap()
    h.update(raw.tobytes())
    changed+=sum(v['changed'] for v in p.profile().values())
    if out[m['observers']['stopped']['start']]:break
    state=p.feedback(out)
else:raise AssertionError('no stopped handshake')
print(json.dumps(dict(ticks=tick,raw_output_sha256=h.hexdigest(),changed_branch_decisions=changed)))
'''


def evaluate(directory,original,out):
    out.mkdir(parents=True,exist_ok=False)
    reference=Program(original)
    results=[];baselines=[];nets=[]
    def save(row):
        results.append(row)
        with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps({k:row[k] for k in ('case','experiment','answer','correct','changed_branch_decisions','error')}),flush=True)
    for case in CASES:
        row,net=run_case(directory,case,reference=reference)
        if row['error']:raise AssertionError(row['error'])
        row['id']=len(results);save(row);baselines.append(row);nets.append(net)
    # Predeclared small causal panel: one mechanism, one phase-specific negative
    # control, a learned computation, and actor control. No post-hoc site search.
    for case,clean in zip(CASES,baselines):
        for component,phase in (('skill.projection',2),('skill.projection',1),('ffn.codes',2),('actor.control',0)):
            exp=dict(mode='close',component=component,phase=phase)
            row,_=run_case(directory,case,experiment=exp)
            row.update(id=len(results),baseline=clean['id'],effect=compare(clean,row));save(row)
    # A code-only counterfactual: borrow boolean decisions from a different
    # operand pair, never its numerical values. Intervene at individual ticks,
    # so subsequent divergence cannot silently misalign donor execution.
    donor_case=('leaf',7,4,0)
    donor_row,donor=run_case(directory,donor_case,reference=reference)
    donor_row['id']=len(results);save(donor_row)
    own=nets[0];selected=[s['id'] for s in own.program.sites if s['component']=='ffn.codes']
    candidates=[]
    for tick,(ctx,dc) in enumerate(zip(own.contexts,donor.contexts),1):
        if ctx==dc and ctx[0]==2 and any(own.decisions[tick-1][i]!=donor.decisions[tick-1][i] for i in selected):
            candidates.append(tick)
    for tick in candidates:
        exp=dict(mode='replay',component='ffn.codes',phase=2,tick=tick,donor_case=list(donor_case))
        row,_=run_case(directory,CASES[0],experiment=exp,donor=donor)
        row.update(id=len(results),baseline=baselines[0]['id'],effect=compare(baselines[0],row));save(row)
    summary=dict(format='native-agent-study-v1',gpu_used=False,
        exported_manifest_sha256=sha(Path(directory)/'manifest.json'),
        original_manifest_sha256=sha(Path(original)/'manifest.json'),
        native_library_sha256=sha(Path(directory)/'program.so'),
        baseline_runs=len(baselines)+1,baseline_raw_values_checked=sum(r['raw_values_checked'] for r in results),
        baseline_ticks=sum(r['ticks'] for r in results if r['raw_values_checked']),
        experiments=sum(bool(r.get('effect')) for r in results),replay_candidate_ticks=candidates,
        changed_answers=sum(r.get('effect',{}).get('answer_changed',False) for r in results),
        completed_answer_changes=sum(r.get('effect',{}).get('answer_changed',False) and r['halted'] and not r['error'] and not r['fault'] for r in results),
        incomplete_experiments=sum(bool(r.get('effect')) and (not r['halted'] or bool(r['error']) or bool(r['fault'])) for r in results),
        limits=['Targeted pilot, one checkpoint, six recipient cases, one donor; not a hypothesis-free discovery screen.',
                'Branch closure and donor predicates can be off-distribution; a fault is not a recovered semantic rule.',
                'All selected source branches execute each tick. Positive counts are not sufficient evidence of behavioral influence.',
                'Replay changes predicate truth only, retaining recipient arithmetic including possibly negative g.',
                'Source-provenance labels are used during preparation; no provenance archive or graph executor is used during these runs.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_report(out,summary,results)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exported',type=Path,required=True);p.add_argument('--original',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(evaluate(a.exported,a.original,a.out),indent=2))
