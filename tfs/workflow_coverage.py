"""Offline current-package inventory; availability never implies policy accuracy."""
import argparse
import json
from pathlib import Path
import numpy as np
from .actor_registry import CAPABILITY_ORDER, OPERATIONS
from .native import file_sha256
from .session2 import layouts,verify_bundle
from .skill_bind_adapter import verify as verify_binding
from .skill_control import CAPABILITY,local_config
from ternary.paths import ROOT

COMPANIONS={'ask_copy':'copy companion','msg_copy':'copy companion','ask_mask':'mask companion',
 'msg_mask':'mask companion','fetch3_mask':'mask companion','find_mask':'mask companion','fetch2':'transport continuation'}
GRAPH={'calc','big','sort','vm.execute','echo','bind'}
LOCAL_ORACLES={
 'fs':('canonical UTF8 filesystem reference','scripts/stage1_fs_conformance.py','tfs/native_cases.py'),
 'calc':('independent integer arithmetic','tfs/task_fuzz.py','tfs/native_cases.py'),
 'json':('independent pushdown grammar plus JSON rendering','tfs/jsonmask.py','tfs/native_cases.py'),
 'spell':('Python string operations','tfs/spell.py','tfs/native_cases.py'),
 'big':('Python arbitrary-precision integer arithmetic','tfs/bignum.py','tfs/native_cases.py'),
 'sort':('Python list operations','tfs/task_fuzz.py','tfs/native_cases.py'),
 'vm.execute':('independent program numeric oracle plus trace spec','tfs/vm.py','tfs/native_cases.py'),
 'echo':('prior result span identity','tfs/echo.py','tfs/native_cases.py'),
 'sha':('stdlib hashlib.sha256 independent digest','tfs/sha_tool.py','tfs/native_cases.py'),
 'dictionary.lookup':('immutable checkpoint key/definition table','tfs/dictionary.py','tfs/native_cases.py'),
 'find':('independent compact-page fixture facts and positional spec','tfs/find.py','tfs/web_curriculum.py'),
 'web.fetch':('generated HTTP/site fixtures; not live network truth','tfs/fetch3.py','tfs/web_curriculum.py'),
 'dns.resolve':('generated DNS wire fixture plus ref_resolve','tfs/dns.py','tfs/web_curriculum.py'),
 'ask':('offline subquestion reference; learned child response unproved','tfs/ask.py','tfs/actor_ask_curriculum.py'),
 'msg':('offline simulated peer reference','tfs/msg.py','tfs/actor_ask_curriculum.py'),
 'bind':('reference expansion plus independent destination oracle','tfs/bind.py','tfs/graphs.py'),
}
GAPS={
 'fs':['Five-call model-selected corpus/oracle scoring still required; byte expansion consumes private history.',
       'FS output references are invalidated by binding_v2; no FS-to-numeric bind support.'],
 'json':['Six-circuit annotation lacks mask-region MODEL-END completion; extend labels and grammar scoring.',
         'No forced result exists: evaluate JSON semantics, grammar masks and five completed regions.'],
 'sha':['Current history1024 cannot fit five hashes; SHA and echo observer require extended artifacts.',
        'One empty SHA call costs852 native events; current512-event driver cannot complete even one.'],
 'find':['Enabled invocation can return NONE, but meaningful hits require compact fetch3 page history.',
         'Current Session2 has no enabled fetch/DNS ingress or page-provider lifecycle.'],
 'dictionary.lookup':['150 immutable entries; split heldout entities by definition identity, not aliases.'],
 'web.fetch':['Native lifecycle disabled; allow/start lists empty; need pinned fixture/provider transport and page ingress.'],
 'dns.resolve':['Native lifecycle disabled; need bounded DNS provider ingress/correlation and semantic wire oracle.'],
 'ask':['Native lifecycle disabled; fresh child model/cache, completion/copy and shared budgets not wired to workflow driver.'],
 'msg':['Native lifecycle disabled; peer dispatch/mailbox/copy/mask and exact shared ticket lifecycle missing from workflow driver.'],
 'bind':['Expansion is an adapter, not a separately charged call; destination ticket owns the operation.',
         'Destinations calc/spell/big/sort/vm only; unsupported result sources fail closed.'],
}


def validate_inventory(report,metadata,session):
    rows=report['components'];names=[r['component'] for r in rows]
    if names!=[r['kind'] for r in metadata['tools']] or names!=session['components']:
        raise ValueError('component identities/order changed or dropped')
    if len(names)!=len(set(names)):raise ValueError('duplicate component')
    for i,row in enumerate(rows):
        src=metadata['tools'][i]
        if row['token_range']!=[src['lo'],src['lo']+src['S']]:raise ValueError('token range differs')
        if row['native_enabled']!=bool(session['available'][session['component_caps'][i]]):
            raise ValueError('loaded component falsely advertised as enabled')
        if row['role'] in COMPANIONS.values() and row['independent_operations']:
            raise ValueError('companion mislabeled as independent operation')
    if any(c['measured_five_call_accuracy'] is not None for c in report['capabilities']):
        raise ValueError('inventory cannot invent model success measurements')


def sha_history_requirement(lengths):
    if not lengths or any(type(n) is not int or not 0<=n<=1000 for n in lengths):
        raise ValueError('bounded SHA message lengths required')
    # BOS plus per-call CALL/message/GO and 816 rows per padding block +34.
    return 1+sum(n+2+816*(1+(n+8)//64)+34 for n in lengths)


def build(package,step):
    package,step=map(Path,(package,step));sid=file_sha256(package/'session/manifest.json')
    session=verify_bundle(package/'session',sid)
    binding=verify_binding(package/'binding_v2',file_sha256(package/'binding_v2/manifest.json'),sid)
    metadata=json.loads((step/'tools.json').read_text());assert file_sha256(step/'tools.json')==session['source_tools_sha256']
    base=json.loads((package/'base/manifest.json').read_text());assert file_sha256(package/'base/manifest.json')==session['source_native_manifest_sha256']
    lite=layouts(metadata);tokenizer=json.loads((step/'tokenizer.json').read_text());ids={x['id'] for x in tokenizer['added_tokens']}
    emb=np.load(step/'E.npy',mmap_mode='r');assert emb.shape[0]==metadata['V']
    route=np.load(package/'session/router/route.npy',mmap_mode='r')
    features=route[route[14]:route[14]+route[7]*route[5]].reshape(route[7],route[5])
    components=[];capabilities=[]
    for i,entry in enumerate(metadata['tools']):
        kind=entry['kind'];cap=CAPABILITY_ORDER[session['component_caps'][i]]
        relative='canonical_fs/fs.npy' if kind=='fs' else f'components/{kind}.npy'
        artifact=package/'session'/relative;a=np.load(artifact,mmap_mode='r')
        role=COMPANIONS.get(kind,'binding adapter' if kind=='bind' else 'callable grammar region' if kind=='json' else 'callable copy companion' if kind=='echo' else 'callable skill')
        declared=base['circuits'][i];assert declared['kind']==kind
        components.append(dict(component=kind,capability=cap,role=role,artifact_loaded=True,native_enabled=bool(session['available'][session['component_caps'][i]]),
            extension_enabled=kind=='bind',independent_operations=[] if kind in COMPANIONS else list(OPERATIONS[cap]),
            token_range=[entry['lo'],entry['lo']+entry['S']],tokenizer_rows_present=all(t in ids for t in range(entry['lo'],entry['lo']+entry['S'])),
            checkpoint_embedding_rows_present=entry['lo']+entry['S']<=emb.shape[0],private_capacity=int(a[8]),
            original_artifact_sha256=declared['sha256'],runtime_artifact=str(artifact),runtime_artifact_sha256=session['artifacts'][relative]))
    for cap in CAPABILITY_ORDER:
        members=[r for r in components if r['capability']==cap]
        enabled=bool(session['available'][CAPABILITY_ORDER.index(cap)]);extension=cap=='bind'
        openers=[[int(t),int(features[t,1])] for t in np.flatnonzero(features[:,0]==CAPABILITY_ORDER.index(cap))]
        if extension:openers=[[lite.get('bind').lay.BIND,0]]
        oracle=LOCAL_ORACLES.get(cap)
        gaps=list(GAPS.get(cap,[]))
        if cap not in GRAPH:gaps.append('Current six-circuit graph C executor/annotations do not cover this capability.')
        if not enabled and not extension:gaps.append('No enabled invocation in this Session2 package.')
        if cap not in ('bind','echo'):gaps.append('No >=95% heldout five-call model-selected evidence supplied to this inventory.')
        capabilities.append(dict(capability=cap,operations=list(OPERATIONS[cap]),components=[r['component'] for r in members],
            native_enabled=enabled,extension_enabled=extension,loaded_only=bool(members) and not enabled and not extension,
            installed_invocation=enabled or extension,model_openers=openers,
            oracle=None if oracle is None else dict(meaning=oracle[0],reference=oracle[1],data_helper=oracle[2]),
            current_graph_c_executor=cap in GRAPH,current_graph_training_annotations=cap in GRAPH,
            workflow_scorer_extracts=cap in ('fs','calc','sort','echo'),five_call_blockers=gaps,measured_five_call_accuracy=None))
    source_files=sorted(set(['tfs/workflow_coverage.py','tfs/session2.py','tfs/skill_control.py','tfs/actor_registry.py',
        'tfs/native.py','tfs/native_cases.py','tfs/native_trace.py','tfs/full_skill_curriculum.py','tfs/full_curriculum_index.py',
        'space/web/toolnets.py','tfs/actor_stage1.py','tfs/actor_provider_map.py','tfs/actor_external.py','tfs/actor_signed_provider.py',
        'tfs/fetch2_rt.py','tfs/fetch3_rt.py','tfs/dns_rt.py','tfs/ask_rt.py','tfs/act_rt.py','examples/latent_runtime.tern',
        'examples/latent_train.tern',*(x for v in LOCAL_ORACLES.values() for x in v[1:])]))
    result=dict(version=1,kind='current24-callable-workflow-coverage',package=str(package),checkpoint=str(step),
        acceptance_target=dict(heldout_exact_per_tool=0.95,requested_chain_calls=5,retain_shorter_and_language=True,measured=False),
        manifests={p:file_sha256(package/p) for p in ['session/manifest.json','binding_v2/manifest.json','base/manifest.json','calls/manifest.json']},
        checkpoint_pins={p:file_sha256(step/p) for p in ['tools.json','tokenizer.json','act.json','actor_v2.json']},
        checkpoint_embedding_shape=list(emb.shape),components=components,capabilities=capabilities,
        extra_surfaces=dict(actor=dict(token_metadata_present=(step/'act.json').exists(),session2_masked=True,workflow_dispatch_installed=False,
             existing_hooks=['tfs/act_rt.py','tfs/actor_stage1.py','examples/actor_stage1_native.tern','examples/actor_model_provider_chat_loop_v3.tern'],
             gap='Bind.new_context is private context construction, not model-controlled spawn/recv/mailbox dispatch.'),
          reason_more=dict(think_id=178363,embedding_row_present=True,latent_checkpoint_present=(step/'latent').exists(),workflow_installed=False,
             existing_hooks=['examples/latent_runtime.tern','examples/latent_train.tern','tfs/reason_curriculum.py','tfs/act_rt.py'],
             gap='Numeric recurrence parameters and no-token interception/training must be bound; five latent steps are not five external calls.')),
        provider_hooks=dict(legacy=['tfs/fetch3_rt.py:Pager/enable','tfs/fetch2_rt.py:Pipe/Pager','tfs/dns_rt.py:Pager/DnsPipe','tfs/ask_rt.py'],
             native=['tfs/actor_provider_map.py','tfs/actor_external.py','tfs/actor_signed_provider.py','examples/actor_call_provider_v3.tern'],
             integration='Bind immutable allow/start/provider fixtures; exact ticket/actor/epoch ingress; clock compact-page history into fetch3 and FIND observers. Do not equate declared provider descriptors with installed Session2 lifecycle.'),
        sha_extension=dict(source_proved_position_range=16384,current_private_capacity=next(x['private_capacity'] for x in components if x['component']=='sha'),minimum_five_empty_history=sha_history_requirement([0]*5),
             five_55byte_history=sha_history_requirement([55]*5),proposed_capacity=8192,
             method='New artifact export or validated cache-offset repack; adjust header capacity/cache size AND every head cache offset. Preserve graph/feature/position weights, extend observing echo, reseal package. No in-place header edit.',
             model_context='Use actual document/event lengths; do not blanket pad LM to8192.'),
        training_reuse=dict(local_factory='tfs/native_cases.py:Factory',source_isolated_oracle='tfs/native_trace.py',
             old_full_curriculum='tfs/full_skill_curriculum.py hard-pins older package; explicitly rebind to current24.',
             other_sources=['tfs/web_curriculum.py','tfs/actor_ask_curriculum.py','tfs/reason_curriculum.py'],
             caveat='Reference-generated teachers and existing adapters do not establish compiled integration or model-selected five-call accuracy.'),
        source_sha256={p:file_sha256(ROOT/p) for p in source_files})
    validate_inventory(result,metadata,session);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package');p.add_argument('step');p.add_argument('output');a=p.parse_args()
    result=build(a.package,a.step);target=Path(a.output)
    if target.exists():raise ValueError('fresh audit output required')
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(target),components=len(result['components']),native_capabilities=sum(c['native_enabled'] for c in result['capabilities']),extension_capabilities=sum(c['extension_enabled'] for c in result['capabilities']))))
