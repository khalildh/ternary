"""Metadata staging and independent audit for complete ordinary source coverage.

Python never emits training arrays. Native Tern alone derives source roles,
accepts windows and emits frozen321 buckets. A receipt remains gate evidence,
not admission authority. Full audits require an explicit resource lease.
"""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from . import ordinary_k0 as R


def recipes(source_id,length):
    """Pinned target-preserving routes; not every-token redundant sliding windows."""
    if source_id=='skill':
        return [(length-1,'whole-document-v1')] if length<=513 else [(512,'grid-and-end-v1')]
    if source_id!='language':raise ValueError('unknown complete source')
    result=[(length-1,'whole-document-v1')] if length<257 else []
    return result+[(n,'grid-and-end-v1') for n in (256,512) if length>=n+1]


def layout(sources,*,cells=131072,reserve=16):
    """Partition metadata only. Window acceptance from actual masks stays in Tern."""
    groups=collections.defaultdict(list)
    for source_id,plan in sources.items():
        for desc in plan['documents']:
            for n,recipe in recipes(source_id,desc['length']):
                # Count from length metadata, without reading any source mask.
                length=desc['length']
                count=1 if recipe=='whole-document-v1' else (length-1)//n+int((length-1)%n!=0)
                groups[(source_id,n,recipe)].append((desc,count))
    shards=[]
    for (source_id,n,recipe),docs in sorted(groups.items()):
        capacity=cells//n
        if capacity<1:raise ValueError('shard cell budget too small')
        pending=[];used=0;part=0
        def finish():
            nonlocal pending,used,part
            if not pending:return
            source=sources[source_id]
            plan={**source,'version':2,'kind':'ordinary-k0-complete-source-shard','N':n,
                  'window_recipe':recipe,'limit_records':used,'documents':pending}
            name=f'{source_id}_N{n}_{"whole" if recipe=="whole-document-v1" else "end"}_{part}'
            shards.append(dict(id=name,source_id=source_id,plan=plan))
            pending=[];used=0;part+=1
        for desc,count in docs:
            first=0
            while first<count:
                take=min(count-first,capacity-used)
                pending.append({**desc,'first_window':first,'window_count':take})
                first+=take;used+=take
                if used==capacity:finish()
        finish()
    if len(shards)+reserve>256:raise ValueError('complete data exceeds existing256 bucket budget/reserve')
    return shards


def stage(skills,assistant,profile,decoder,out):
    """Full metadata only; no raw token/mask scan or hash, compiler or model."""
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    sources={}
    for name,recipe,root,count in [('skill','native-skill-v1',skills,3000),('language','assistant-replay-v1',assistant,1552)]:
        R.prepare(recipe,root,profile,decoder,out/(name+'.source'),n=256,records=1,documents=4096)
        plan=R.read(out/(name+'.source/plan.json'))
        if len(plan['documents'])!=count:raise ValueError('complete original TRAIN count differs')
        sources[name]=plan
    shards=layout(sources)
    entries=[]
    for item in shards:
        root=out/(item['id']+'.stage');root.mkdir()
        (root/'plan.json').write_text(json.dumps(item['plan'],sort_keys=True,separators=(',',':'))+'\n')
        (root/'excluded.txt').write_bytes((out/(item['source_id']+'.source/excluded.txt')).read_bytes())
        entries.append(dict(id=item['id'],source_id=item['source_id'],stage=root.name,path=item['id'],
                            plan_sha256=R.sha(root/'plan.json')))
    plan=dict(version=1,kind='complete-ordinary-k0-source-collection',window_grid='stride-N-plus-distinct-end-v1',
              sources={name:dict(stage=name+'.source',plan_sha256=R.sha(out/(name+'.source/plan.json'))) for name in sources},
              shards=entries,reserved_actor_buckets=16,cell_budget=131072,
              fixed_capture_profile=profile,learner_inventory='bound separately by later job, not selected by this converter')
    (out/'collection.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
    return R.sha(out/'collection.json')


def audit_collection(stage,out,*,expected_collection_sha256,parent_validator=R.validate_parent_source,witness_path=None):
    """Independently check completeness, every source position, and every bucket.

    Hashes whole source inventories before and after. The optional validator is
    for synthetic fixtures only; the production CLI always uses the frozen gate.
    """
    stage,out=Path(stage),Path(out)
    if R.sha(stage/'collection.json')!=expected_collection_sha256:raise ValueError('collection pin differs')
    spec=R.read(stage/'collection.json')
    R._keys(spec,{'version','kind','window_grid','sources','shards','reserved_actor_buckets','cell_budget','fixed_capture_profile','learner_inventory'})
    if spec['version']!=1 or spec['kind']!='complete-ordinary-k0-source-collection' or spec['window_grid']!='stride-N-plus-distinct-end-v1':raise ValueError('collection schema')
    if set(spec['sources'])!={'skill','language'} or spec['reserved_actor_buckets']<16 or len(spec['shards'])+spec['reserved_actor_buckets']>256 or not 1<=spec['cell_budget']<=131072:raise ValueError('source/bucket reserve differs')
    plans={};parents={};expected=set();emitted=set();families={};doc_lookup={};global_hashes=set()
    def stats(source_id,family):
        key=source_id+':'+family
        if key not in families:families[key]=dict(documents=0,source_policy_targets=0,unique_policy_targets_covered=0,
            duplicated_policy_targets=0,masked_targets=0,unique_masked_targets_covered=0,duplicated_masked_targets=0,selected_windows=0,
            all_masked_windows=0,uncovered_policy_targets=0,unrepresentable_all_masked_documents=0,by_N={})
        return families[key]
    for source_id,entry in spec['sources'].items():
        root=stage/entry['stage']
        if R.sha(root/'plan.json')!=entry['plan_sha256']:raise ValueError('full source plan differs')
        plan=R.read(root/'plan.json');plans[source_id]=plan;parents[source_id]=parent_validator(plan)
        if len(plan['documents'])!=parents[source_id]['original_train_document_count']:raise ValueError('full source omitted TRAIN documents')
        if plan['profile']!=spec['fixed_capture_profile']:raise ValueError('capture profile differs')
        annotations={r['document_sha256']:r['family'] for r in parents[source_id]['document_annotations']}
        source=plan['source'];questions=body=None
        if source_id=='skill':
            questions=np.load(source['questions_path'],mmap_mode='r');body=np.load(source['body_path'],mmap_mode='r')
        for desc in plan['documents']:
            ids,mask,origins,digest=R.source_document(plan,desc,questions,body)
            if digest in global_hashes:raise ValueError('duplicate whole document across source inventories')
            global_hashes.add(digest);doc_lookup[(source_id,digest)]=desc
            coverage=np.zeros(len(ids),np.uint16);g=stats(source_id,annotations[digest]);g['documents']+=1
            g['source_policy_targets']+=int(mask.sum());g['unrepresentable_all_masked_documents']+=int(not mask.any())
            for n,recipe in recipes(source_id,len(ids)):
                profile=g['by_N'].setdefault(str(n),dict(windows=0,all_masked=0,supervised_targets=0,masked_targets=0,
                    nominal_grid_tail_tokens=0,tail_policy_targets_preserved=0,end_aligned_windows=0,context_truncated_windows=0,
                    unique_policy_targets_covered=0,duplicated_policy_targets=0,unique_masked_targets_covered=0,duplicated_masked_targets=0))
                local=np.zeros(len(ids),np.uint16)
                if recipe=='grid-and-end-v1':
                    tail=(len(ids)-1)%n;profile['nominal_grid_tail_tokens']+=tail
                    if tail:profile['tail_policy_targets_preserved']+=int(mask[len(ids)-tail:].sum())
                positions=R.window_starts(len(ids),n,recipe)
                for ordinal,start in enumerate(positions):
                    key=(source_id,digest,n,recipe,ordinal)
                    if key in expected:raise ValueError('duplicate intended source window')
                    expected.add(key);m=mask[start+1:start+n+1]
                    if not m.any():g['all_masked_windows']+=1;profile['all_masked']+=1;continue
                    emitted.add(key);coverage[start+1:start+n+1]+=1;local[start+1:start+n+1]+=1
                    sup=int(m.sum());g['selected_windows']+=1;g['masked_targets']+=n-sup
                    profile['windows']+=1;profile['supervised_targets']+=sup;profile['masked_targets']+=n-sup
                    profile['context_truncated_windows']+=int(start>0)
                    profile['end_aligned_windows']+=int(recipe=='grid-and-end-v1' and start%n!=0)
                policy=mask==1
                profile['unique_policy_targets_covered']+=int(np.count_nonzero(policy & (local>0)))
                profile['duplicated_policy_targets']+=int((np.maximum(local.astype(np.int32)-1,0)*policy).sum())
                profile['unique_masked_targets_covered']+=int(np.count_nonzero((~policy) & (local>0)))
                profile['duplicated_masked_targets']+=int((np.maximum(local.astype(np.int32)-1,0)*(~policy)).sum())
            policy=mask==1
            g['unique_policy_targets_covered']+=int(np.count_nonzero(policy & (coverage>0)))
            g['uncovered_policy_targets']+=int(np.count_nonzero(policy & (coverage==0)))
            g['duplicated_policy_targets']+=int((np.maximum(coverage.astype(np.int32)-1,0)*policy).sum())
            g['unique_masked_targets_covered']+=int(np.count_nonzero((~policy) & (coverage>0)))
            g['duplicated_masked_targets']+=int((np.maximum(coverage.astype(np.int32)-1,0)*(~policy)).sum())
    if any(g['uncovered_policy_targets'] for g in families.values()):raise ValueError('source policy targets were dropped')
    for g in families.values():
        if sum(p['supervised_targets'] for p in g['by_N'].values())!=g['unique_policy_targets_covered']+g['duplicated_policy_targets']:
            raise ValueError('policy coverage/duplication accounting differs')
        if g['masked_targets']!=g['unique_masked_targets_covered']+g['duplicated_masked_targets']:
            raise ValueError('masked coverage/duplication accounting differs')
    if witness_path is not None:
        witness_path=Path(witness_path)
        if witness_path.exists():raise FileExistsError(witness_path)
        witness_path.write_text('')
    seen=set();actual_emitted=0;buckets=[];parts=[];names=set()
    for entry in spec['shards']:
        name=entry['id'];source_id=entry['source_id']
        if name in names or source_id not in plans:raise ValueError('duplicate/unknown collection shard')
        names.add(name);root=stage/entry['stage'];bucket=out/entry['path'];plan=R.read(root/'plan.json');base=plans[source_id]
        if R.sha(root/'plan.json')!=entry['plan_sha256']:raise ValueError('shard plan pin differs')
        if plan['version']!=2 or plan['kind']!='ordinary-k0-complete-source-shard':raise ValueError('complete shard schema')
        if plan['limit_records']*plan['N']>spec['cell_budget']:raise ValueError('collection shard cell budget differs')
        for key in ('source','profile','decoder_profile','class','D','V','exclusions_sha256'):
            if plan[key]!=base[key]:raise ValueError('shard source/profile identity differs')
        for desc in plan['documents']:
            digest=desc['document_sha256'];original=doc_lookup.get((source_id,digest))
            if original is None or {k:desc[k] for k in R.DOC_KEYS}!=original:raise ValueError('not an original complete TRAIN document')
            for ordinal in range(desc['first_window'],desc['first_window']+desc['window_count']):
                key=(source_id,digest,plan['N'],plan['window_recipe'],ordinal)
                if key not in expected or key in seen:raise ValueError('extra/duplicate declared window')
                seen.add(key)
        evidence=R.audit(root,bucket,expected_plan_sha256=entry['plan_sha256'],
            expected_source_sha256=base['source']['manifest_sha256'],full_source_inventory=False)
        actual_emitted+=evidence['windows']
        window_hash=hashlib.sha256()
        for row in evidence['window_inventory']:
            raw=(json.dumps(dict(bucket=name,source_id=source_id,N=plan['N'],**row),sort_keys=True,separators=(',',':'))+'\n').encode()
            window_hash.update(raw)
            if witness_path is not None:
                with witness_path.open('ab') as stream:stream.write(raw)
        parts.append(dict(id=name,scope='source-inventory-shared-by-collection',windows=evidence['windows'],
            supervised_targets=evidence['supervised_targets'],masked_targets=evidence['masked_targets'],
            full_source_inventory_receipt=source_id,output_inventory=evidence['output_inventory'],
            source_window_inventory_sha256=window_hash.hexdigest()))
        if evidence['output_bucket_pin'] is not None:
            buckets.append(dict(id=name,**{'class':base['class']},N=plan['N'],K=0,S=evidence['windows'],
                state_encoding='implicit_zero',path=entry['path'],pin=evidence['output_bucket_pin']))
    if seen!=expected or actual_emitted!=len(emitted):raise ValueError('collection omitted or invented windows')
    after={source_id:parent_validator(plan) for source_id,plan in plans.items()}
    if after!=parents:raise ValueError('source inventory changed during full audit')
    return dict(version=1,kind='complete-ordinary-k0-producer-audit',collection_plan_sha256=expected_collection_sha256,
        sources=parents,source_documents=len(global_hashes),intended_windows=len(expected),selected_windows=actual_emitted,
        all_masked_windows=len(expected)-len(emitted),families=families,buckets=buckets,shard_witnesses=parts,
        reserved_actor_buckets=spec['reserved_actor_buckets'],full_source_inventory=True,trusted_admission=False,
        fixed_capture_profile=spec['fixed_capture_profile'],learner_inventory=spec['learner_inventory'],
        verifier_source_sha256=R.sha(Path(__file__)),reference_source_sha256=R.sha(Path(R.__file__)),
        source_window_inventory=None if witness_path is None else dict(file=witness_path.name,sha256=R.sha(witness_path),rows=actual_emitted),
        dependency_source_inventory={name:R.sha(Path(__file__).parents[1]/name) for name in
            ('examples/build_ordinary_k0.tern','examples/ordinary_k0_format.tern','examples/ordinary_k0_windows.tern',
             'examples/assistant_replay_mask.tern','tfs/skill_data_contract.py','phase0/sft_data.py','ternary/tokens.py',
             'tests/fixtures/phase_mixed_bucket_v1_golden.json')},
        limits=['external gate must independently authenticate source, verifier and receipt',
                'end alignment and multiple language N profiles intentionally duplicate reported source positions',
                'no actor/general-plaintext/model/training or promotion claim'])
