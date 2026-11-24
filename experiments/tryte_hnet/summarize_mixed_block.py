"""Independently validate a closed mixed block and archive compact evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from experiments.tryte_hnet.run_byte_block import corpus_arrays,add_unigram,window
from experiments.tryte_hnet.mixed_metrics import workflow_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('plan',type=Path)
    p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.run=a.run.resolve()
    plan=json.loads(a.plan.read_text());s=json.loads((a.run/'summary.json').read_text())
    assert s['plan_sha256']==hashlib.sha256(a.plan.read_bytes()).hexdigest()
    assert s['status'] in ('completed_requested_updates','closed_at_lease_boundary')
    rows=np.load(a.run/'training_rows.npy');np.testing.assert_array_equal(rows[:,16],np.arange(plan['offset'],s['next_iteration']))
    corpus={replay:corpus_arrays(plan[key]) for replay,key in [(0,'mixed'),(1,'language')]}
    counts=np.load(plan['unigram_initial']).copy()
    language_counts=np.load(plan.get('language_unigram_initial',plan['unigram_initial'])).copy()
    for row in rows:
        iteration=int(row[16]);replay=int(iteration%2==0);c=corpus[replay]
        selected=iteration//2;chosen=selected%len(c['documents'])
        begin,end=window(c,chosen)
        np.testing.assert_array_equal(row[[0,1,2,17]],[chosen,begin,end,replay])
        lo=int(c['legacy_offsets'][begin])+5;hi=int(c['legacy_offsets'][end]);y=c['labels'][lo:hi]
        assert row[9]==np.count_nonzero(y>=0)
        assert row[4]==np.count_nonzero((y>=0)&(c['byte_flags'][lo:hi]!=0))
        add_unigram(counts,c,begin,end)
        if replay:add_unigram(language_counts,c,begin,end)
    final=Path(s['final_outer'])
    np.testing.assert_array_equal(counts,np.load(final/'unigram_counts.npy'))
    np.testing.assert_array_equal(language_counts,np.load(final/'language_unigram_counts.npy'))
    np.testing.assert_array_equal(np.load(final/'architecture.npy'),[2,1,0,1,128,s['next_iteration'],1])
    for panel in ['language','skills']:
        before=np.load(a.run/(panel+'-before')/'documents.npy');after=np.load(a.run/(panel+'-after')/'documents.npy')
        np.testing.assert_array_equal(before[:,1:5],after[:,1:5])
    if 'original' in s:
        original=np.load(a.run/'original-language/documents.npy')
        np.testing.assert_array_equal(original[:,1:3],np.load(a.run/'language-after/documents.npy')[:,1:3])
        np.testing.assert_array_equal(original[:,4],np.load(a.run/'language-after/documents.npy')[:,4])
    for side in ['before','after']:
        if s['workflow_'+side]['status']=='completed':
            assert workflow_metrics(Path(plan['mixed_valid']),a.run/('workflow-'+side))==s['workflow_'+side]
            case=np.load(a.run/('workflow-'+side)/'cases.npy')[0]
            data=Path(plan['mixed_valid']);doc=np.load(data/'documents.npy')[int(case[0])]
            prompt_end=np.load(data/'prompt_end.npy')[int(case[0])]
            assert case[1]==prompt_end-doc[0] and case[11]==prompt_end
    params=['embedding','enc','wq','wk','down','up','residual','dec','head']
    changed={}
    for name in params:
        values=np.load(final/(name+'.npy'));assert np.isfinite(values).all()
        changed[name]=int(np.count_nonzero(values!=np.load(Path(plan['initial'])/(name+'.npy'))))
    guards={};memory={}
    for path in a.run.glob('*-guard/execution.json'):
        g=json.loads(path.read_text());assert not g['leftover_owned_pids']
        guards[path.parent.name]=g
        text=(path.parent/'stderr.log').read_text();memory[path.parent.name]={}
        for key,label in [('max_rss_bytes','maximum resident set size'),('peak_footprint_bytes','peak memory footprint')]:
            match=re.search(r'(\d+)\s+'+label,text)
            if match:memory[path.parent.name][key]=int(match.group(1))
    report={k:v for k,v in s.items() if k!='stages'}
    report.update(exact_window_schedule_and_supervised_counts=True,exact_cumulative_unigrams=True,
        exact_before_after_reference_spans=True,prompt_only_generation_boundaries_verified=True,
        finite_changed_outer_arrays=changed,training_compute_seconds=float(rows[:,7].sum()),
        checkpoint_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(final.glob('*.npy'))},
        guards=guards,os_time_memory=memory)
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['status','next_iteration','applied_updates','supervised_bytes','source_counts','before','after','skills_before','skills_after','wall_seconds']},indent=2))


if __name__=='__main__':main()
