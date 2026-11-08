"""Small source-independent pilot plan; never create a model/data input view.

Selected learner source remains null until the root chooses it. Complete source
inventories, hardlinks, initialization, compilation and training need later jobs.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct

DATA='0404973938ff1d58d05c02fb07927d086c560b8fa975b291d9c4ef7c7fdf9e5b'
RECEIPT='9341c0fa5c45173ecd5169992cc3cdd655da849314a9a4ce2772b75d84ce995d'
IDS=['skill_N20_whole_0','skill_N25_whole_0','skill_N32_whole_0','skill_N40_whole_0',
     'language_N256_end_0','language_N512_end_0']
ORDER=[1,4,0,5,2,1,4,3]


def sha(path):
    assert path.stat().st_size<=2**21,'only bounded plan/sidecar metadata hashes'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(path,value):
    path.write_bytes(json.dumps(value,sort_keys=True,separators=(',',':')).encode());return sha(path)


def stage(collection,out,selected_step=None,selected_run=None):
    assert not out.exists()
    assert (collection/'CONTENT.sha256').read_text().strip()==DATA and sha(collection/'receipt.json')==RECEIPT
    index=json.loads((collection/'index.json').read_text())
    audit=json.loads((collection/'receipt.json').read_text())
    assert index['receipt_sha256']==RECEIPT and index['full_source_inventory'] and index['uncovered_policy_targets']==0
    assert len(index['buckets'])==237 and audit['source_documents']==4552 and audit['selected_windows']==15677
    byid={r['id']:r for r in index['buckets']}
    entries=[];locations=[];records={};source_files={}
    for id in IDS:
        original=byid[id];assert original['K']==0 and original['state_encoding']=='implicit_zero'
        entries.append({k:original[k] for k in ['id','class','state_encoding','N','K','S','pin']})
        locations.append(dict(id=id,path='data/'+id))
        directory=collection/original['path']
        manifest=json.loads((directory/'sft_manifest.json').read_text())
        for name,pin in audit['fixed_capture_profile'].items():
            if name.endswith('_sha256') or name=='latent_think_id':assert manifest[name]==pin
        records[id]=[json.loads(line) for line in (directory/'sft_metadata.jsonl').read_text().splitlines()]
        assert len(records[id])==original['S']
        source_files[id]=dict(path=str(directory),pin=original['pin'],manifest_sha256=sha(directory/'sft_manifest.json'),
            metadata_sha256=sha(directory/'sft_metadata.jsonl'),decoder_profile=manifest['decoder_profile'])
    cursors=[0]*len(IDS);visits=[];targets={'language_sft':0,'skill_sft':0};counts={'language_sft':0,'skill_sft':0}
    for i in range(16):
        b=ORDER[i%len(ORDER)];entry=entries[b];row=cursors[b];record=records[entry['id']][row]
        kept=sum(record['mask']);assert kept>0
        counts[entry['class']]+=1;targets[entry['class']]+=kept
        visits.append(dict(step=i+1,bucket=b,id=entry['id'],row=row,N=entry['N'],K=0,**{'class':entry['class']},
            document_sha256=record['document_sha256'],policy_targets=kept))
        cursors[b]=(row+1)%entry['S']
    out.mkdir(parents=True)
    logical=dict(version=3,kind='exact-phase-mixed-schedule',training_profile='integer-hybrid-joint-mixed-buckets-v1',
        gradient_counter_profile='phase_stride65_global_v1',dataset_canonical_sha256=DATA,buckets=entries,order=ORDER)
    logical_pin=canonical(out/'logical.json',logical)
    mapping_pin=canonical(out/'mapping.json',dict(version=1,kind='exact-phase-physical-mapping',
        logical_schedule_sha256=logical_pin,buckets=locations))
    profile_pin=canonical(out/'profile.json',audit['fixed_capture_profile'])
    selected=None
    if selected_step is not None:
        assert selected_run is not None and selected_step.parent==selected_run and selected_step.name=='step_00896'
        def values(path):
            b=path.read_bytes();assert len(b)<2048 and b[:8]==b'\x93NUMPY\x01\x00'
            n=struct.unpack('<H',b[8:10])[0];h=ast.literal_eval(b[10:10+n].decode());assert h['descr']=='<i8'
            return list(struct.unpack('<'+'q'*((len(b)-10-n)//8),b[10+n:]))
        assert values(selected_run/'cfg.npy')==[179334,768,12,8,80,4,4,512,45,768,768,246]
        assert values(selected_step/'E.ct.npy')==[0,0] and values(selected_step/'E.tst.npy')[0]==314629
        assert values(selected_step/'grp.ct.npy')[1]==314629
        selected=dict(step=str(selected_step),run=str(selected_run),provisional_research_source=True,promoted=False,
            base_clock=314629,E_U_clock=314629,E_SRM_clock=0,ordinary_data_rng_continuation=False,
            headers={str(p.relative_to(selected_run)):dict(size=p.stat().st_size,sha256=sha(p)) for p in
                [selected_run/'cfg.npy',selected_run/'rope.npy',selected_run/'qlevels.npy',
                 selected_step/'E.ct.npy',selected_step/'E.tst.npy',selected_step/'grp.ct.npy',selected_step/'E.tset.txt']})
    plan=dict(version=1,kind='unbound-local-fresh-mixed-pilot-plan',selected_source=selected,selection_owner='root',
        source_selection_pending=selected is None,steps=16,checkpoint_every=100,save_final=True,
        dataset_content_sha256=DATA,producer_receipt_sha256=RECEIPT,data_sources=source_files,
        logical_sha256=logical_pin,mapping_sha256=mapping_pin,profile_sha256=profile_pin,
        capture_baseline_distinct_from_learner=True,ordinary_only=True,actor_phase_admission=False,
        numeric=dict(from_opt=1,etrit=1,base_seed=20261108,latent_seed=0,fresh_layer=6,fresh_kmax=2,
            latent_scale_q32=1<<24,latent_gain_q16=1<<16,initial_G=0,initial_class_counts=[0,0,0],
            initial_latent_U=0,lr_proposal=67109,lr_selected=False,LoRA=False,attn='recompute',attn_chunk=128,layer_recompute=1),
        expected_final=dict(G=16,schedule_position=0,bucket_cursors=cursors,class_visits=[counts['language_sft'],counts['skill_sft'],0],
            latent_U=0,latent_all8files_byte_identical=True,base_SRM='carried offset +16 for each active SRM family',
            E_U='carried offset +16',E_SRM='carried offset unchanged'),
        policy_targets_by_class=targets,visits=visits,
        materialization='later explicit leased job: immutable source STEP/RUN members +fresh delta into new local input view; no source writes or donor',
        authority='local trusted research only; no source BOUND/native_binding/current serving authority copied',
        stages=['root selects immutable STEP/RUN and lr','leased base/member inventory +new input/data hardlinks',
                'native fresh initializer on prelatent base inventory','overlay fresh delta and pin FINAL combined input inventory',
                'separate compiler then guarded16update GPU pilot','small counter/Lat byte checks then leased full state/quality evaluation'])
    plan_pin=canonical(out/'pilot.json',plan)
    print(json.dumps(dict(plan_sha256=plan_pin,logical_sha256=logical_pin,mapping_sha256=mapping_pin,profile_sha256=profile_pin,
        class_visits=plan['expected_final']['class_visits'],class_targets=targets,selected_source=selected)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('collection',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--selected-step',type=Path);p.add_argument('--selected-run',type=Path)
    a=p.parse_args();stage(a.collection.resolve(),a.out.resolve(),
        a.selected_step.resolve() if a.selected_step else None,a.selected_run.resolve() if a.selected_run else None)
