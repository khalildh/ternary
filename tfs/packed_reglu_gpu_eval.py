"""Paired full-conversation CPU/Metal comparison for the same packed weights."""
import argparse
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
from .packed_reglu import PackedNetwork
from .packed_reglu_gpu import MetalPackedNetwork
from .recurrent_actor import Run
from .lower_arithmetic import compare_runs
from .recurrent_actor_eval import state_hash
from .actor_mid_eval import flat_teacher
from . import actor_mid_data as D

WEIGHTS=ROOT/'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights; _ensure_weights(WEIGHTS)   # fetched from Hugging Face when missing


def peak():return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
def rss():return int(subprocess.check_output(['ps','-o','rss=','-p',str(os.getpid())],text=True).strip())*1024


def memory(weights,kind,out):
    before=rss();network=(PackedNetwork if kind=='cpu' else MetalPackedNetwork).load(weights/'inline.npz')
    loaded=rss();case=('chain',2,3,0,4)
    for _ in range(2):
        run=Run(network);run.run(D.prompt(case),80)
        assert run.public_answer()==D.teacher(case,'inline')[3] and run.regs['halt']
    report=dict(kind=kind,baseline_rss_bytes=before,loaded_rss_bytes=loaded,after_run_rss_bytes=rss(),
        peak_rss_bytes=peak(),microticks=run.ticks,answer=run.public_answer(),
        packed_array_bytes=sum(a.nbytes for a in network.packed.values()),
        metal=network.info() if kind=='gpu' else None,
        method='Fresh process per backend, same imports, one inline network and two full conversations; ps RSS and getrusage high-water mark.')
    out.write_text(json.dumps(report,indent=2)+'\n')
    if kind=='gpu':network.close()


def pair(cpu,gpu,case,gpu_first):
    runs=[Run(cpu),Run(gpu)];seconds=[0.,0.];before=gpu.info()['submissions']
    for i in ([1,0] if gpu_first else [0,1]):
        t=time.perf_counter();runs[i].run(D.prompt(case),cpu.meta['capacity']);seconds[i]=time.perf_counter()-t
    compare_runs(*runs)
    submitted=gpu.info()['submissions']-before
    assert submitted==runs[1].ticks
    return runs[1],seconds,submitted


def evaluate(weights,out):
    if os.environ.get('TERN_NO_GPU')=='1':raise RuntimeError('Unset TERN_NO_GPU for the GPU comparison')
    out.mkdir(parents=True,exist_ok=True);manifest=json.loads((weights/'manifest.json').read_text())
    memory_results={}
    for kind in ('cpu','gpu'):
        path=out/f'memory-{kind}.json'
        subprocess.run([sys.executable,'-m','tfs.packed_reglu_gpu_eval','--weights',str(weights),
                        '--out',str(path),'--memory-only',kind],check=True)
        memory_results[kind]=json.loads(path.read_text());print('Memory probe complete',kind,flush=True)
    cpu={};gpu={};load={}
    for mode in ('inline','token'):
        path=weights/(mode+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['artifacts'][mode]['sha256']:raise ValueError('Archive hash mismatch')
        t=time.perf_counter();cpu[mode]=PackedNetwork.load(path);cpu_load=time.perf_counter()-t
        t=time.perf_counter();gpu[mode]=MetalPackedNetwork(cpu[mode].packed);gpu_setup=time.perf_counter()-t
        load[mode]=dict(cpu_load_seconds=cpu_load,gpu_setup_after_packed_load_seconds=gpu_setup,metal=gpu[mode].info())
        pair(cpu[mode],gpu[mode],('chain',2,3,0,4),False)
    _,catalog=D.cases();selected={family:len(cases)-1 for family,cases in catalog.items()}
    jobs=[(family,index,catalog[family][index],mode) for family,index in selected.items() for mode in ('inline','token')]
    rng=np.random.default_rng(943);order={int(j):bool(i%2) for i,j in enumerate(rng.permutation(len(jobs)))}
    rows=[];load_before=os.getloadavg();started=time.time()
    with (out/'pairs.jsonl').open('w') as log:
        for repeat in range(2):
            for j in rng.permutation(len(jobs)):
                family,index,case,mode=jobs[j];first=order[int(j)]^(repeat==1)
                run,seconds,submitted=pair(cpu[mode],gpu[mode],case,first)
                row=dict(repeat=repeat,family=family,index=index,case=case,mode=mode,
                    order=['gpu','cpu'] if first else ['cpu','gpu'],cpu_seconds=seconds[0],gpu_seconds=seconds[1],
                    parity=True,correct=run.public_answer()==D.teacher(case,mode)[3] and bool(run.regs['halt']),
                    exact_teacher=run.tokens==flat_teacher(case,mode),answer=run.public_answer(),positions=run.at,
                    microticks=run.ticks,metal_command_buffers=submitted,forbidden_attention_nonzero=run.forbidden_nonzero,
                    final_state_sha256=state_hash(run.state))
                rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
                print(f'{len(rows)}/{2*len(jobs)} paired conversations exact',flush=True)
    summary={}
    for mode in ('inline','token'):
        group=[r for r in rows if r['mode']==mode]
        c=sum(r['cpu_seconds'] for r in group);g=sum(r['gpu_seconds'] for r in group)
        summary[mode]=dict(pairs=len(group),cpu_total_seconds=c,gpu_total_seconds=g,gpu_over_cpu=g/c,
            cpu_over_gpu=c/g,cpu_median_seconds=float(np.median([r['cpu_seconds'] for r in group])),
            gpu_median_seconds=float(np.median([r['gpu_seconds'] for r in group])),
            correct_runs=sum(r['correct'] for r in group),metal=gpu[mode].info())
    report=dict(source_commit='c75cc26e2fdbaef3e0c32d20e9a8b50616ddecdf',checkpoint_sha256=manifest['checkpoint_sha256'],
        artifacts=manifest['artifacts'],paired_runs=len(rows),distinct_case_mode_pairs=len(jobs),distinct_cases=len(selected),
        available_case_mode_pairs=2*sum(map(len,catalog.values())),selected_indices=selected,summary=summary,memory=memory_results,
        load=load,timing=dict(seed=943,repeats=2,started_unix=started,load_before=load_before,load_after=os.getloadavg(),
        system=platform.platform(),python=platform.python_version(),numpy=np.__version__,
        method='Warm full conversations; sequential paired execution; randomized case order and counterbalanced backend order. Load, schedule creation, shader compilation and Run construction excluded. GPU calls wait for completion and include encoding, submission and input/output copies.',
        environment_note='Shared workstation with other model evaluation/CPU jobs observed active; no exclusive device or idle-machine claim.'),
        limitations=['Bounded four-block width-128 recurrent toy with one addition skill; no production model or all-skills result.',
            '28 paired runs over 14 distinct case/mode pairs; not the full 968-pair corpus.',
            'GPU loader retains host packed arrays and copies them to persistent Metal buffers; activations and constants remain int64.',
            'CPU validates and builds a static dependency schedule; Metal performs all numerical gate operations. No CPU fallback.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
    for network in gpu.values():network.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--memory-only',choices=['cpu','gpu'])
    args=p.parse_args()
    if args.memory_only:memory(args.weights,args.memory_only,args.out)
    else:evaluate(args.weights,args.out)
