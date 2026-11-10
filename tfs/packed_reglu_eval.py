"""Paired CPU speed, exactness, and isolated-process RAM for packed ReGLU."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import numpy as np
from ternary.paths import ROOT
from .flat_reglu import Network
from .packed_reglu import PackedNetwork,program_digest,kernel as packed_kernel
from .reglu_cpu import kernel as reference_kernel
from .recurrent_actor import Run
from .lower_arithmetic import compare_runs
from .recurrent_actor_eval import state_hash
from .actor_mid_eval import flat_teacher
from . import actor_mid_data as D

DEFAULT_WEIGHTS=ROOT/'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights; _ensure_weights(DEFAULT_WEIGHTS)   # fetched from Hugging Face when missing


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def rss():return int(subprocess.check_output(['ps','-o','rss=','-p',str(os.getpid())],text=True).strip())*1024

def peak_rss():return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)


def memory(reference,packed,mode,kind,out):
    baseline=rss();before_peak=peak_rss()
    if kind=='packed':
        packed_kernel();network=PackedNetwork.load(packed/(mode+'.npz'))
        arrays=sum(a.nbytes for a in network.packed.values())
    else:
        reference_kernel();network=Network.load(reference/mode)
        arrays=sum(a.nbytes for a in network.program.values())
    loaded=rss();load_peak=peak_rss();seconds=[];case=('chain',2,3,0,4)
    for _ in range(2):
        run=Run(network);start=time.perf_counter();run.run(D.prompt(case),80);seconds.append(time.perf_counter()-start)
        assert run.public_answer()==D.teacher(case,mode)[3] and run.regs['halt']
    report=dict(mode=mode,kind=kind,pid=os.getpid(),baseline_rss_bytes=baseline,baseline_peak_bytes=before_peak,
        loaded_rss_bytes=loaded,load_peak_rss_bytes=load_peak,after_run_rss_bytes=rss(),peak_rss_bytes=peak_rss(),
        program_array_bytes=arrays,case=case,answer=run.public_answer(),tokens=run.at,microticks=run.ticks,
        diagnostic_seconds=seconds,method='Fresh process per format/mode; same imports and two complete conversations; RSS via ps, high-water mark via getrusage. Times are not the paired benchmark.')
    out.write_text(json.dumps(report,indent=2)+'\n');return report


def pair(a,b,case,packed_first=False):
    runs=[Run(a),Run(b)];seconds=[0.,0.]
    for i in ([1,0] if packed_first else [0,1]):
        start=time.perf_counter();runs[i].run(D.prompt(case),a.meta['capacity']);seconds[i]=time.perf_counter()-start
    compare_runs(*runs)
    return runs[1],seconds


def evaluate(reference,packed,out):
    if os.environ.get('TERN_DEVICE')!='cpu':raise ValueError('Set TERN_DEVICE=cpu')
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((packed/'manifest.json').read_text())
    # No reference or packed model is resident in the parent during RAM probes.
    memory_results={}
    for mode in ('inline','token'):
        memory_results[mode]={}
        for kind in ('reference','packed'):
            path=out/f'memory-{mode}-{kind}.json'
            subprocess.run([sys.executable,'-m','tfs.packed_reglu_eval','--reference',str(reference),
                '--packed',str(packed),'--out',str(path),'--memory-only',kind,'--mode',mode],check=True)
            memory_results[mode][kind]=json.loads(path.read_text())
            print('Memory probe complete',mode,kind,flush=True)
    source={};revised={}
    reference_kernel();packed_kernel()
    for mode in ('inline','token'):
        if sha(packed/(mode+'.npz'))!=manifest['artifacts'][mode]['sha256']:raise ValueError('Packed archive hash mismatch')
        source[mode]=Network.load(reference/mode);revised[mode]=PackedNetwork.load(packed/(mode+'.npz'))
        if program_digest(source[mode])!=manifest['artifacts'][mode]['program_sha256']:raise ValueError('Reference differs from packed weights')
        pair(source[mode],revised[mode],('chain',2,3,0,4))
    _,tasks=D.cases()
    indices={family:[0,len(cases)-1] for family,cases in tasks.items()}
    jobs=[(family,index,tasks[family][index],mode) for family,ii in indices.items() for index in ii for mode in ('inline','token')]
    rng=np.random.default_rng(8403);initial_order={int(j):bool(i%2) for i,j in enumerate(rng.permutation(len(jobs)))}
    rows=[];load_before=os.getloadavg();started=time.time()
    # Counterbalance each distinct case/mode pair: each executor runs first once.
    with (out/'pairs.jsonl').open('w') as log:
        for repeat in range(2):
            for j in rng.permutation(len(jobs)):
                family,index,case,mode=jobs[j];first=initial_order[int(j)]^(repeat==1)
                run,seconds=pair(source[mode],revised[mode],case,first)
                row=dict(repeat=repeat,family=family,index=index,case=case,mode=mode,
                    order=['packed','reference'] if first else ['reference','packed'],
                    reference_seconds=seconds[0],packed_seconds=seconds[1],parity=True,
                    correct=run.public_answer()==D.teacher(case,mode)[3] and bool(run.regs['halt']),
                    exact_execution=run.tokens==flat_teacher(case,mode),answer=run.public_answer(),
                    positions=run.at,microticks=run.ticks,forbidden_attention_nonzero=run.forbidden_nonzero,
                    final_state_sha256=state_hash(run.state))
                rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
                if len(rows)%4==0:print(f'{len(rows)}/{2*len(jobs)} timed pairs exact',flush=True)
    summary={}
    for mode in ('inline','token'):
        group=[r for r in rows if r['mode']==mode]
        summary[mode]={kind:dict(total_seconds=sum(r[kind+'_seconds'] for r in group),
            median_ms=float(np.median([r[kind+'_seconds'] for r in group])*1000)) for kind in ('reference','packed')}
        ref=summary[mode]['reference']['total_seconds'];new=summary[mode]['packed']['total_seconds']
        summary[mode].update(pairs=len(group),speedup=ref/new,packed_over_reference=new/ref,
            latency_reduction_percent=100*(1-new/ref),
            peak_rss_reduction_percent=100*(1-memory_results[mode]['packed']['peak_rss_bytes']/memory_results[mode]['reference']['peak_rss_bytes']))
    report=dict(device='cpu',gpu_used=False,training_updates=0,paired_runs=len(rows),distinct_case_mode_pairs=len(jobs),
        distinct_cases=len(jobs)//2,available_case_mode_pairs=2*sum(map(len,tasks.values())),selected_indices=indices,
        case_catalog_sha256=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest(),
        checkpoint_sha256=manifest['checkpoint_sha256'],source_commit=manifest['source_commit'],artifacts=manifest['artifacts'],
        summary=summary,memory=memory_results,timing=dict(seed=8403,repeats=2,started_unix=started,
            load_before=load_before,load_after=os.getloadavg(),system=platform.platform(),
            threads={k:os.environ.get(k) for k in ('TERN_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
            method='Single-process warm paired free generation, seven families, both modes, randomized case order and counterbalanced executor order. Load/validation/compilation/Run construction excluded. Equal diagnostics. No concurrent test or corpus workers.'),
        limitations=['Bounded four-block d128 toy, one addition skill, CPU only.',
            'ZIP archive expands once into packed arrays; coefficients/indices remain packed during execution.',
            'Int64 activations and physical scalar gate execution remain; workspace is not compressed.',
            'RAM includes interpreter, validation/load allocations and working buffers; it is measured in separate fresh processes.',
            'Wall times include system noise; this is a 56-run benchmark over 28 distinct case/mode pairs, not the full 968-pair corpus.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--packed',type=Path,default=DEFAULT_WEIGHTS)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--memory-only',choices=['reference','packed'])
    p.add_argument('--mode',choices=['inline','token'],default='inline')
    a=p.parse_args()
    if a.memory_only:memory(a.reference,a.packed,a.mode,a.memory_only,a.out)
    else:evaluate(a.reference,a.packed,a.out)
