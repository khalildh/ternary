"""Final frozen-gate and independent-language checks for a selected candidate."""
import argparse
import json
from pathlib import Path
from scripts.webgpu_train.launch_tuning import score
from scripts.webgpu_train.campaign_judge import decide

def run(campaign,candidate,audit,output,sha_audit=None):
    campaign,candidate,audit,output=map(Path,(campaign,candidate,audit,output));output.mkdir(parents=True,exist_ok=False)
    gate=json.loads((campaign/'heldout/groups.json').read_text());audit_groups=json.loads((audit/'groups.json').read_text())
    results={}
    evaluations=[('heldout',campaign/'heldout',gate['groups']),('language_audit',audit,audit_groups)]
    if sha_audit is not None:
        sha_audit=Path(sha_audit)
        evaluations.append(('sha_audit',sha_audit,json.loads((sha_audit/'groups.json').read_text())))
    for label,state in [('base',campaign/'package'),('candidate',candidate)]:
        results[label]={}
        for kind,data,groups in evaluations:
            def report(stage,**values):
                message=dict(model=label,kind=kind,stage=stage,**values)
                (output/'progress.json').write_text(json.dumps(message));print(json.dumps(message),flush=True)
            results[label][kind]=score(campaign,state,data,groups,output/label/kind,report)
            (output/'partial.json').write_text(json.dumps(results,indent=2))
    values={k:{f:dict(loss_sum_q16=round(v['loss']*65536*v['tokens']),tokens=v['tokens'])
               for f,v in results[k]['heldout'].items()} for k in results}
    results['gate']=decide(values['base'],values['candidate'],gate)
    # Paired block bootstrap: resample the same 32-window blocks for both models.
    import numpy as np
    for kind in ['language_audit']+(['sha_audit'] if sha_audit is not None else []):
        a=results['base'][kind];b=results['candidate'][kind];names=sorted(a)
        before=np.array([a[n]['loss']*a[n]['tokens'] for n in names]);after=np.array([b[n]['loss']*b[n]['tokens'] for n in names]);count=np.array([a[n]['tokens'] for n in names])
        assert all(a[n]['tokens']==b[n]['tokens'] for n in names)
        rng=np.random.default_rng(20261203);samples=rng.integers(0,len(names),(10000,len(names)))
        delta=(after[samples].sum(axis=1)-before[samples].sum(axis=1))/count[samples].sum(axis=1)
        results[kind+'_summary']=dict(tokens=int(count.sum()),windows=sum(a[n]['rows'] for n in names),
            base_loss=float(before.sum()/count.sum()),candidate_loss=float(after.sum()/count.sum()),
            delta_nats=float((after.sum()-before.sum())/count.sum()),relative_change_percent=float(100*(after.sum()/before.sum()-1)),
            paired_block_bootstrap_95_percent_delta_nats=np.quantile(delta,[.025,.975]).tolist(),blocks=len(names))
        print(json.dumps({kind:results[kind+'_summary']}),flush=True)
    (output/'result.json').write_text(json.dumps(results,indent=2));print(json.dumps(results['gate']))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(n) for n in ['campaign','candidate','audit','output']];p.add_argument('--sha-audit');a=p.parse_args();run(a.campaign,a.candidate,a.audit,a.output,a.sha_audit)
