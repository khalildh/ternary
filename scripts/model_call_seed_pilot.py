"""Preregistered two-update signed CALL seed pilot; never promotes a candidate."""
import argparse,fcntl,importlib.util,json,os,shutil,sys
from pathlib import Path
import numpy as np
from ternary.paths import ROOT,MAIN
from tfs.native_capability import file_hash
from tfs import native_abi2 as ABI
sys.path.insert(0,str(ROOT/'scripts'))
from run_stage1_mixed_pilot_guard import run_child
STAGE=MAIN/'build/stage1';SEED=STAGE/'model_call_learning_v1';RAW=MAIN/'runs/stage1-local-native-20261108-v3/step_00896'
WORK=MAIN/'.claude/worktrees/codex-stage1-individual-problems'
REASON=MAIN/'.claude/worktrees/codex-stage1-reason-curriculum'
PACKAGE=STAGE/'local_native_prepared_v2/step_00224';SERVICE=STAGE/'native_abi2_provider_v1'

def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare(out):
    out.mkdir(parents=True,exist_ok=False);data=SEED/'dataset';m=read(data/'manifest.json')
    assert file_hash(data/'manifest.json')=='9f2d2d9c49e23829b8c2e5d216f711abf6c3fe4c58ed9a08411d48cd7c64e92a'
    assert read(SEED/'native_reader.json')['code']==0
    rows=[];shards=m['pools']['native']['shards']
    for i,s in enumerate(shards):
        for j,line in enumerate((data/s['path']/'records.jsonl').read_text().splitlines()):
            record=json.loads(line);rows.append(dict(id=record['id'],shard=i,row=j,N=s['N']))
    rows.sort(key=lambda r:r['id']);assert [r['id'] for r in rows]==[f'train-{i:03d}' for i in range(32)]
    order=np.array([[r['shard'],r['row']] for r in rows],np.int64);np.save(out/'order.npy',order)
    groups=[];positions=0
    for i,r in enumerate(rows):
        positions+=r['N']
        if positions>=2048:groups.append(dict(update=len(groups)+1,cursor=i+1,positions=positions));positions=0
    assert len(groups)==2 and positions==0 and sum(r['N'] for r in rows)==4140
    prior=read(STAGE/'individual_mixed_pilot_v1/manifest.json');evaluate=prior['evaluate'];env=prior['env']
    binary=STAGE/'individual_mixed_pilot_v1/individual_problem_train';candidate=MAIN/'runs/stage1-signed-call-seed-pilot-v1'
    assert not candidate.exists()
    protected={}
    def pin(p):protected[str(p)]=file_hash(p)
    for p in (data/'manifest.json',out/'order.npy',binary,Path(evaluate['binary']),Path(evaluate['baseline_language']),Path(evaluate['tool_plan']),SEED/'baseline.json',SEED/'plan.json',SEED/'open_loop',SEED/'teacher'):
        pin(p)
    for suite in ('retention_v3','assistant_validation_v1'):
        for name in ('manifest.json','windows.npy','target_mask.npy'):
            p=STAGE/suite/name
            if p.exists():pin(p)
    for item in read(evaluate['tool_plan'])['assets'].values():
        assert file_hash(item['path'])==item['sha256'];pin(Path(item['path']))
    pin(STAGE/'corrected_8k_pilot_v2/tool_runner.py')
    inventory=STAGE/'full_curriculum_native_job_v2/selected_step_inventory.json';pin(inventory)
    for name,entry in read(inventory).items():assert file_hash(RAW/name)==entry['sha256'],name
    for name in ('individual_problem_train.tern','individual_problem_data.tern','hybrid_int_model.tern'):
        pin(WORK/'examples'/name)
    for name in ('scripts/model_call_provider_episode.py','scripts/model_call_learning.py','examples/actor_model_provider_open_loop.tern'):
        pin(ROOT/name)
    baseline_plan=read(SEED/'plan.json');new=out/'open_loop';new.mkdir();newrows=[]
    for row in baseline_plan['rows']:
        if row['split']!='heldout':continue
        target=new/'heldout'/row['id'];case=target/'case';case.mkdir(parents=True)
        for name in ('prompt.npy','nonce.npy','limits.npy'):
            src=Path(row['path'])/'case'/name;pin(src);shutil.copy2(src,case/name)
        newrow={**row,'path':str(target)};write(target/'task.json',newrow);newrows.append(newrow)
    evalplan={**baseline_plan,'rows':newrows,'candidate':str(candidate/'step_2'),'purpose':'frozen one-shot seed evaluation; no tuning on these prompts'}
    write(new/'plan.json',evalplan);(new/'plan.sha256').write_text(file_hash(new/'plan.json')+'\n');pin(new/'plan.json')
    shutil.copy2(SEED/'open_loop',new/'open_loop')
    cmd=[str(binary),'individual-train',str(RAW),str(data),str(out/'order.npy'),str(candidate),
         'manifest_sha256='+file_hash(data/'manifest.json'),'order_sha256='+file_hash(out/'order.npy'),
         'updates=2','ckpt_every=2','update_positions=2048','lr=67109','seed=20261108','etrit=1','attn=recompute','attn_chunk=32','layer_recompute=1']
    plan=dict(format='signed-call-seed-two-update-v1',candidate=str(candidate/'step_2'),output=str(candidate),command=cmd,rows=rows,groups=groups,records=32,input_positions=4140,supervised_targets=822,threshold=2048,lr=67109,seed=20261108,optimizer='carry RAW896 unchanged settings',source=str(RAW),source_inventory=str(inventory),protected_pins=protected,evaluate=evaluate,env=env,
         remote_gate=dict(cases=4,required_successes=4,no_injected_calls=True,no_fallback=True,operation_operands_reply_bound=True),existing_gates=evaluate,automatic_continuation=False,promote=False,scope='initial two-update learning test, not 4k-per-skill training',
         failure_followup='Preserve seed and frozen scores. Produce new diverse TRAIN/development traces from disjoint commutative operand pairs with new phrasings. Do not change frozen prompts, their scoring, or the old retention/native gates.')
    write(out/'preregister.json',plan);(out/'PREREGISTERED.sha256').write_text(file_hash(out/'preregister.json')+'\n')
    print(json.dumps(dict(candidate=plan['candidate'],groups=groups,preregister_sha256=file_hash(out/'preregister.json'))))

def verify(out):
    assert file_hash(out/'preregister.json')==(out/'PREREGISTERED.sha256').read_text().strip()
    p=read(out/'preregister.json')
    for name,digest in p['protected_pins'].items():assert file_hash(name)==digest,name
    return p

def lease():
    f=(STAGE/'exclusive_model.lock').open('a+b');fcntl.flock(f,fcntl.LOCK_EX);return f

def train(out,p):
    assert not Path(p['output']).exists()
    with lease():
        r=run_child(p['command'],cwd=WORK,env={**os.environ,**p['env']},log=out/'train.log',seconds=600,cap_kib=12*1024*1024,require_metal=True)
        write(out/'training_guard.json',r);assert r['code']==0 and r['stop'] is None
    dest=Path(p['candidate']);records=[json.loads(l) for l in (dest.parent/'records.jsonl').read_text().splitlines()]
    assert len(records)==32
    for actual,wanted in zip(records,p['rows']):
        for k in ('shard','row','N'):assert actual[k]==wanted[k]
    metrics=[json.loads(l) for l in (dest.parent/'metrics.jsonl').read_text().splitlines()]
    assert [m['positions'] for m in metrics]==[g['positions'] for g in p['groups']]
    assert sum(m['records'] for m in metrics)==32 and sum(m['targets'] for m in metrics)==822
    for name,entry in read(p['source_inventory']).items():assert file_hash(RAW/name)==entry['sha256']
    files={f.name:file_hash(f) for f in dest.iterdir() if f.is_file()}
    write(out/'checkpoint.json',dict(path=str(dest),files=files))
    descriptor=ABI.build_descriptor(dest,PACKAGE,SERVICE,binary=SERVICE/'native_skill_rpc')
    write(out/'candidate_descriptor.json',descriptor)
    base=read(SEED/'heldout/heldout-000/descriptor.json')
    assert descriptor['abi_sha256']==base['abi_sha256'] and descriptor['tokenizer_sha256']==base['tokenizer_sha256']
    assert all(descriptor['pins'][k]==base['pins'][k] for k in base['pins'] if k!='checkpoint_sha256')
    means=[m['loss_q16']/65536/m['targets'] for m in metrics]
    write(out/'training.json',dict(passed=True,candidate=str(dest),metrics=metrics,mean_target_losses=means,records=32,input_positions=4140,targets=822,updates=2,source_unchanged=True,descriptor_id=descriptor['descriptor_id'],checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],guard_sha256=file_hash(out/'training_guard.json'),promoted=False))
    print(json.dumps(dict(candidate=str(dest),mean_target_losses=means,seconds=r['seconds'],descriptor_id=descriptor['descriptor_id'])),flush=True)

def candidate_report(out,p):
    # Preserve the shared scorer's original artifact while correcting its fixed label.
    scored=out/'open_loop/baseline.json';r=read(scored);descriptor=read(out/'candidate_descriptor.json')
    for row in r['rows']:
        actual=read(out/'open_loop/heldout'/row['id']/'execution.json')
        assert actual['model_sha256']==descriptor['pins']['checkpoint_sha256'] and actual['descriptor_id']==descriptor['descriptor_id']
    r.update(mode='open_loop_candidate',candidate=p['candidate'],descriptor_id=descriptor['descriptor_id'],checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],scorer_output_sha256=file_hash(scored),scorer_label_correction='The shared scorer mode label is fixed to RAW896. Actual episode checkpoint pins identify this candidate; original scorer output is preserved.')
    write(out/'candidate_open_loop.json',r)
    return r

def frozen_gates(out,p):
    checkpoint=Path(p['candidate']);receipt=read(out/'checkpoint.json')
    for name,pin in receipt['files'].items():assert file_hash(checkpoint/name)==pin
    dest=out/'gates';dest.mkdir();scores={}
    sys.path[:0]=[str(REASON),str(MAIN/'.claude/worktrees/codex-stage1-full-curriculum/scripts')]
    retention=module(REASON/'scripts/stage1_language_retention.py','seed_retention')
    assistant=module(REASON/'scripts/stage1_assistant_validation.py','seed_assistant')
    with lease():
        for name,suite_name,scorer in [('retention','retention_v3',retention.score),('assistant','assistant_validation_v1',assistant.score)]:
            folder=dest/name;folder.mkdir();suite=STAGE/suite_name
            cmd=[p['evaluate']['binary'],'retention-eval',str(checkpoint),str(suite/'windows.npy'),str(folder/'losses.npy'),'2']
            if name=='assistant':cmd.append(str(suite/'target_mask.npy'))
            r=run_child(cmd,cwd=REASON,env={**os.environ,**p['env'],'TERN_GC_MAX_MB':'256'},log=folder/'run.log',seconds=180,cap_kib=2*1024*1024)
            write(folder/'guard.json',r);assert r['code']==0 and r['stop'] is None
            assert 'gpu: Apple' in (folder/'run.log').read_text()
            scores[name]=scorer(suite/'manifest.json',folder/'losses.npy',folder/'scored.json')
            print(json.dumps(dict(suite=name,score=scores[name].get('weighted_ce',scores[name].get('assistant_ce')))),flush=True)
        write(dest/'language.json',scores)
        runner=module(STAGE/'corrected_8k_pilot_v2/tool_runner.py','seed_native_pair')
        plan=read(p['evaluate']['tool_plan']);plan['checkpoints']={'start':plan['checkpoints']['start'],'seed2':str(checkpoint)}
        plan['checkpoint_metadata_sha256']={'start':plan['checkpoint_metadata_sha256']['start'],'seed2':receipt['files']}
        tools=dest/'tools';tools.mkdir();write(tools/'plan.json',plan);runner.verify(plan);runner.historical_start(plan,tools)
        for i,row in enumerate(plan['selected']):
            runner.run_case(plan,tools,'seed2',row,25)
            if (i+1)%5==0:print('Completed frozen native cases',i+1,flush=True)
        runner.score(plan,tools)
    metrics=read(tools/'paired_100.json')['checkpoints']['seed2']['metrics'];baseline=read(p['evaluate']['baseline_language'])['results']
    delta=dict(retention=scores['retention']['weighted_ce']-baseline['start_retention']['score']['weighted_ce'],assistant=scores['assistant']['assistant_ce']-baseline['start_assistant']['score']['assistant_ce'])
    g=dict(retention=delta['retention']<=.03,assistant=delta['assistant']<=.03,answers=metrics['answers']>=58,calls=metrics['exact_call_sequences']>=67,both=metrics['both']>=49)
    write(dest/'gate.json',dict(gates=g,language_deltas=delta,tools=metrics,all_pass=all(g.values()),promoted=False))
    print(json.dumps(dict(gates=g,deltas=delta,tools=metrics)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','train','open_loop','gates'));parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    if a.action=='prepare':prepare(a.out)
    else:
        plan=verify(a.out)
        if a.action=='train':train(a.out,plan)
        elif a.action=='gates':frozen_gates(a.out,plan)
        else:
            from scripts.model_call_learning import run,report_baseline
            run(a.out/'open_loop','open_loop',STAGE/'model_call_provider_v3/provider',Path(plan['candidate']),PACKAGE,SERVICE)
            report_baseline(a.out/'open_loop',PACKAGE)
            candidate_report(a.out,plan)
