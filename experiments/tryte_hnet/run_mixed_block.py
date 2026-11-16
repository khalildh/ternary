"""One leased mixed skill/language block; actual model-selected workflow probes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from native_qualification_guard import run
sys.path.insert(0,str(ROOT))
from experiments.tryte_hnet.mixed_metrics import workflow_metrics


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corpus_arrays(path):
    return {key:np.load(Path(path)/(key+'.npy'),mmap_mode='r') for key in ['labels','byte_flags','legacy_offsets','documents']}


def add_unigram(counts,corpus,begin,end):
    offsets=corpus['legacy_offsets'];labels=corpus['labels'][int(offsets[begin])+5:int(offsets[end])]
    counts+=np.bincount(labels[labels>=0],minlength=729)


def window(corpus,index):
    doc=corpus['documents'][index];end=int(doc[1]);begin=int(doc[0])
    while corpus['legacy_offsets'][end]-doc[2]>2049:end-=1
    return begin,end


def unigram_score(counts,corpus):
    loss=0.;total=0
    for index in range(32,40):
        b,e=window(corpus,index);lo=int(corpus['legacy_offsets'][b])+5;hi=int(corpus['legacy_offsets'][e])
        labels=corpus['labels'][lo:hi];keep=(labels>=0)&(corpus['byte_flags'][lo:hi]!=0)
        loss-=float(np.log2(counts[labels[keep]]/counts.sum()).sum());total+=int(keep.sum())
    return dict(bytes=total,bpb=loss/total)


def main():
    started=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan',type=Path);p.add_argument('out',type=Path);p.add_argument('--lease',required=True)
    p.add_argument('--seconds',type=int,default=600)
    a=p.parse_args()
    if not 60<=a.seconds<=1800:raise ValueError('bounded lease duration required')
    plan=json.loads(a.plan.read_text())
    assert plan['phase']=='mixed' and plan['replay_period']==2
    for path,digest in plan['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('pinned input changed:'+path)
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'TERN_DEVICE':'gpu','TERN_NO_GPU':'0','TERN_THREADS':'4','TERN_GC_MAX_MB':'256',
         'TERN_GC_STATS':'1','TERN_METAL_HEAP_WINDOW_MB':'16','TERN_LINE_BUFFERED':'1',
         'OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4','TERN_TRYTE_VERIFY_RETRY':'1',
         'TERN_TRYTE_REPLAY_PERIOD':str(plan['replay_period'])}
    current=Path(plan['initial']);iteration=plan['offset'];rows=[]
    report=dict(plan_sha256=sha(a.plan),lease=a.lease,stages=[],final_outer=str(current),next_iteration=iteration,
                environment={k:v for k,v in env.items() if k.startswith('TERN_')},status='running')
    def save():(a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    def stage(name,argv,cap,required=True):
        remaining=int(a.seconds-(time.monotonic()-started))
        if remaining<1:raise RuntimeError('GPU lease expired')
        save()
        code=run(['/usr/bin/time','-l',*map(str,argv)],a.out/(name+'-guard'),seconds=min(cap,remaining),
                 rss_mib=4096,environment=env,lease=a.lease)
        report['stages'].append(dict(name=name,returncode=code,command=list(map(str,argv))))
        save()
        if code and required:raise RuntimeError(name+' failed; retained previous durable checkpoint')
        return code
    base=Path(plan['base']);language=Path(plan['language']);valid=Path(plan['language_valid']);package=Path(plan['package'])
    language_arrays=corpus_arrays(language);mixed_arrays=corpus_arrays(plan['mixed']);valid_arrays=corpus_arrays(valid)
    if plan.get('unigram_initial'):
        counts=np.load(plan['unigram_initial']).astype(np.int64)
    else:
        if plan['phase']!='language' or plan['offset']!=128:raise ValueError('continued mixed unigram requires pinned prior counts')
        counts=np.ones(729,np.int64)
        for index in range(128):add_unigram(counts,language_arrays,*window(language_arrays,index))
    report['unigram_before']=unigram_score(counts,valid_arrays)
    language_counts=np.load(plan.get('language_unigram_initial',plan['unigram_initial'])).astype(np.int64)
    report['language_only_unigram_before']=unigram_score(language_counts,valid_arrays)
    try:
        if plan['transition_gate']:
            controls=Path(plan['mixed'])/'controls.npy'
            transition=[]
            for name,calls,tape,reference in [('binding','calls4','binding_tape.npy','binding_v2_actual.npy'),
                                              ('filesystem','calls8','fs_session_tape.npy','fs_session_safe_actual.npy')]:
                out=a.out/(name+'.npy')
                stage(name,[ROOT/'build/tryte_mixed_runtime_probe',package/'session',package/calls,package/'binding_v2',
                    package/tape,out,controls,base/'tokenizer.json'],75)
                actual=np.load(out);expected=np.load(package/reference);modes=np.load(str(out)+'.modes.npy');source=np.load(package/tape)
                stable=[0,1,2,3,4,18,19,20,21,22,23]
                np.testing.assert_array_equal(actual[:,stable],expected[:,stable])
                forced=actual[:,4]!=0
                np.testing.assert_array_equal(actual[forced,5],expected[forced,5])
                fresh=(modes[:,5]==0)&~np.isin(source[:,3],[1,2,3])
                np.testing.assert_array_equal(actual[fresh],expected[fresh])
                np.testing.assert_array_equal(np.load(str(out)+'.ledger.npy'),np.load(str(package/reference)+'.ledger.npy'))
                assert modes[:,3].sum()>0 and modes[:,2].sum()>0 and modes[:,5].sum()==1
                assert modes[0,7]==0,'BOS must not be successful stop'
                transition.append(dict(name=name,positions=len(source),raw_prose_events=int(modes[:,5].sum()),
                    raw_bytes=int(modes[:,6].sum()),exact_semantic_state=True,exact_fresh_native_events=True,
                    exact_ledger=True,output_sha256=sha(out),mode_sha256=sha(str(out)+'.modes.npy')))
            report['transition_gate']=transition;save()
        def score(name,checkpoint):
            out=a.out/name
            stage(name,[ROOT/'build/tryte_hnet_aligned_score',base,valid,out,checkpoint,8,2048,1,32],40)
            metrics=np.load(out/'documents.npy')
            return dict(bytes=int(metrics[:,4].sum()),bpb=float(metrics[:,5].sum()/metrics[:,4].sum()/np.log(2)),
                        chunks=int(metrics[:,8].sum()),seconds=float(metrics[:,7].sum()),path=str(out))
        def skills(name,checkpoint):
            out=a.out/name
            stage(name,[ROOT/'build/tryte_hnet_aligned_score',base,plan['mixed_valid'],out,checkpoint,8,2048,1,32],40)
            m=np.load(out/'documents.npy')
            return dict(supervised_symbols=int(m[:,9].sum()),correct_symbols=int(m[:,10].sum()),
                teacher_forced_frames=int(m[:,11].sum()),teacher_forced_exact_frames=int(m[:,12].sum()),
                nats_per_supervised_symbol=float((m[:,5].sum()+m[:,6].sum())/m[:,9].sum()),path=str(out))
        def workflow(name,checkpoint):
            out=a.out/name
            code=stage(name,[ROOT/'build/tryte_hnet_mixed_workflow_end4',base,plan['mixed_valid'],out,checkpoint,
                package,1,plan['workflow_budget'],1,plan['workflow_offset'],package/'binding_v2'],45,required=False)
            if code:return dict(status='incomplete_guard',returncode=code,path=str(out),quality_score=None)
            return workflow_metrics(Path(plan['mixed_valid']),out)
        report['before']=score('language-before',current)
        report['skills_before']=skills('skills-before',current)
        report['workflow_before']=workflow('workflow-before',current);save()
        target=iteration+plan['updates']
        while iteration<target:
            # Reserve enough time for a complete next block and final scoring.
            # A guard failure still retains the previous closed checkpoint.
            if a.seconds-(time.monotonic()-started)<200:break
            count=min(32,target-iteration);out=a.out/f'outer-{iteration+count:05}'
            data=language if plan['phase']=='language' else Path(plan['mixed'])
            replay='-' if plan['phase']=='language' else language
            stage(out.name,[ROOT/'build/tryte_hnet_aligned_adapt',base,data,out,current,count,2048,.03,1,
                iteration,plan['mode'],128,replay],60)
            block=np.load(out/'documents.npy');rows.append(block);iteration+=count;current=out
            for r in block:
                source=language_arrays if plan['phase']=='language' or r[17] else mixed_arrays
                add_unigram(counts,source,int(r[1]),int(r[2]))
                if r[17]:add_unigram(language_counts,source,int(r[1]),int(r[2]))
            np.save(out/'unigram_counts.npy',counts)
            np.save(out/'language_unigram_counts.npy',language_counts)
            report.update(final_outer=str(current),next_iteration=iteration,
                scheduled_windows=iteration-plan['offset'],applied_updates=int(sum(np.count_nonzero(r[:,9]) for r in rows)),
                supervised_bytes=int(sum(r[:,4].sum() for r in rows)),supervised_symbols=int(sum(r[:,9].sum() for r in rows)))
            save()
        report['after']=score('language-after',current)
        report['skills_after']=skills('skills-after',current)
        report['workflow_after']=workflow('workflow-after',current)
        report['unigram_after']=unigram_score(counts,valid_arrays)
        report['language_only_unigram_after']=unigram_score(language_counts,valid_arrays)
        np.save(a.out/'unigram_counts.npy',counts)
        if a.seconds-(time.monotonic()-started)>35:
            out=a.out/'original-language'
            stage('original-language',[ROOT/'build/tryte_hnet_baseline_offset',base,valid,out,8,2048,1,32],35)
            baseline=np.load(out/'documents.npy');report['original']=dict(bytes=int(baseline[:,4].sum()),
                bpb=float(baseline[:,5].sum()/baseline[:,4].sum()/np.log(2)),seconds=float(baseline[:,7].sum()))
            assert report['original']['bytes']==report['after']['bytes']==report['before']['bytes']
        report['status']='completed_requested_updates' if iteration==target else 'closed_at_lease_boundary'
        np.testing.assert_array_equal(np.load(a.out/'language-before/documents.npy')[:,1:5],
                                      np.load(a.out/'language-after/documents.npy')[:,1:5])
        np.testing.assert_array_equal(np.load(a.out/'skills-before/documents.npy')[:,1:5],
                                      np.load(a.out/'skills-after/documents.npy')[:,1:5])
        report['source_counts']={name:dict(scheduled_windows=int(sum(np.count_nonzero(r[:,17]==replay) for r in rows)),
            applied_updates=int(sum(np.count_nonzero((r[:,17]==replay)&(r[:,9]>0)) for r in rows)),
            supervised_bytes=int(sum(r[r[:,17]==replay,4].sum() for r in rows)),
            supervised_symbols=int(sum(r[r[:,17]==replay,9].sum() for r in rows)))
            for name,replay in [('skills',0),('language',1)]}
    except BaseException as error:
        report['status']='failed';report['error']=str(error);raise
    finally:
        if rows:np.save(a.out/'training_rows.npy',np.concatenate(rows))
        report['wall_seconds']=time.monotonic()-started;save()
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
