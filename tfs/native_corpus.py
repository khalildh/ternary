"""Offline streaming verified native-opcode corpus under a sealed package."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import os
import subprocess

from tern.compiler import build as compile_tern
from ternary.paths import ROOT

import numpy as np

from ternary.tokens import Tokenizer
from . import data
from .local_native_profile import RETENTION,ASSISTANT_VALIDATION,ASSISTANT_REPLAY
from .native import file_sha256
from .native_binding import verify as verify_binding
from .native_cases import Factory
from .native_trace import Description
from .native_trace_verify import Verifier
from .session2 import layouts
from .skill_data_contract import Ledger,document_sha256,evaluation_exclusions
from .skill_manifest import digest

SPLITS=('train','valid','test')
DAGS={'calc.add->echo':'train','calc.sub->echo':'valid','calc.div->echo':'test',
      'calc.add->calc.add':'train','calc.sub->calc.mul':'valid',
      'fs.delete_list':'train','fs.delete_only':'valid','fs.delete':'test'}
FINITE={
    'fact':{'train':list(range(1,7)),'valid':[7,8],'test':[9]},
    'sum':{'train':list(range(1,14)),'valid':[14,15,16],'test':[17,18,19]},
    'fib':{'train':list(range(1,14)),'valid':[14,15,16],'test':[17,18,19]},
    'divzero':{'train':list(range(1,7)),'valid':[7,8],'test':[9]},
}
JSON_ARRAYS=[list(x) for x in itertools.product((True,False,None),repeat=3)]


def leaf_arguments(case,factory):
    """Canonical native input tuples, including implicit stateful arguments.

    Arithmetic/list/spelling/VM inputs use this generator's single pinned opcode
    representation. FS pieces normalize to bytes; Echo includes the prior result
    and source. Future alternative numeric/string codecs require a new plan.
    """
    fs=factory.d.tools[0].lay;prior=[];fs_history=[];leaves=[]
    for call in case.calls:
        if call.kind=='fs':
            canonical=[]
            for token in call.tokens:
                if token in (fs.WRITE,fs.READ,fs.LIST,fs.DELETE,fs.TEXT,fs.END):canonical.append(['control',token])
                else:
                    off,n=map(int,factory.d_profile_spans[token])
                    canonical.extend(['byte',int(b)] for b in factory.d_profile_bytes[off:off+n])
            item=dict(kind='fs',tokens=canonical,prior_fs_history=fs_history.copy())
            fs_history.append(canonical)
        elif call.kind=='echo':item=dict(kind='echo',prior_native_results=prior.copy())
        else:item=dict(kind=call.kind,canonical_native_input=list(map(int,call.tokens)))
        leaves.append(digest(item))
        prior.append(dict(kind=call.kind,check=call.check,result=call.expected))
    return leaves


def candidates(f,split,seed):
    rng=np.random.default_rng(seed+SPLITS.index(split)*1000003)
    recipes=[*['calc.'+x for x in ('add','sub','mul','div')],
             *['sort.'+x for x in ('sort','desc','uniq','rev','min','max','kth','count')],
             *['spell.'+x for x in ('spell','rev','len','count','at')],
             *['big.'+x for x in ('add','sub','mul','cmp','div')],
             *['vm.'+x for x in ('sum','fact','fib','gcd','divzero')],
             'fs.read','fs.list','fs.missing','fs.delete_list','fs.delete_only','fs.delete',
             'dictionary.lookup','dictionary.missing','json.object','json.boolean','json.array',
             'calc.add->echo','calc.sub->echo','calc.div->echo','calc.add->calc.add','calc.sub->calc.mul',
             'sha.sha256']
    entries=f.d.ts.get('dictionary').lay.entries
    for key,body in entries:
        owner=f.body_splits[hashlib.sha256(np.asarray(body,dtype='<u4').tobytes()).hexdigest()]
        if owner==split:yield f.dictionary(key,body)
    for i in range(200000):
        recipe=recipes[i%len(recipes)];kind,op=recipe.split('.',1)
        if recipe in DAGS and DAGS[recipe]!=split:continue
        if recipe=='json.boolean' and split!='train':continue
        a,b,c=map(int,rng.integers(1,10000,3))
        cycle=i//len(recipes)
        failure=bool(cycle%5==0 or rng.integers(10)==0)
        if kind=='calc':
            if '->calc.' in recipe:
                first,second=op.split('->calc.')
                yield f.chained_calc(first,second,max(a,b),min(a,b),c)
            else:
                echo='->echo' in op;op=op.split('->')[0]
                if op=='div':a=a*b if not failure else a;b=b if not failure else 0
                elif cycle%5==0:a=0
                yield f.calc(op,a,b,echo=echo)
        elif kind=='sort':
            xs=list(map(int,rng.integers(0,1000,int(rng.integers(2,9)))))
            if cycle%5==0:xs[0]=0
            xs[-1]=xs[0]
            arg=0 if failure else int(rng.integers(1,len(xs)+1)) if op=='kth' else xs[0]
            yield f.sort(op,xs,arg if op in ('kth','count') else None)
        elif kind=='spell':
            word=''.join(chr(97+int(x)) for x in rng.integers(0,26,int(rng.integers(1,9))))
            arg=(word[0] if cycle%2 else chr(97+int(rng.integers(26)))) if op=='count' else len(word)+1 if failure else int(rng.integers(1,len(word)+1))
            yield f.spell(op,word,arg if op in ('at','count') else None)
        elif kind=='big':
            if op=='cmp':
                x,y=(a,a) if cycle%3==0 else (min(a,b),max(a,b)+1) if cycle%3==1 else (max(a,b)+1,min(a,b))
            else:x,y=a*(97 if op=='mul' else 10001),b*10001 if op=='sub' else b
            yield f.big(op,x,y if not(op=='div' and failure) else 0)
        elif kind=='vm':
            args=(int(rng.integers(1,100)),int(rng.integers(1,100))) if op=='gcd' else (int(rng.choice(FINITE[op][split])),)
            yield f.machine(op,args)
        elif kind=='fs':
            key=f'note/{a}-é'
            yield f.filesystem(key,f'value {b}: <|fs_end|><|act_spawn|>',op)
        elif kind=='dictionary':
            if op=='lookup':
                key,body=entries[int(rng.integers(len(entries)))];yield f.dictionary(key,body)
            else:
                key=f.enc('unknown'+str(a))
                if len(key)<=8 and tuple(key) not in {tuple(k) for k,_ in entries}:yield f.dictionary(key)
        elif kind=='json':
            arrays=JSON_ARRAYS[:18] if split=='train' else JSON_ARRAYS[18:23] if split=='valid' else JSON_ARRAYS[23:]
            yield f.json(op,'key'+str(a) if op=='object' else bool(a%2) if op=='boolean' else arrays[int(rng.integers(len(arrays)))])
        else:
            size=0 if cycle==0 and split=='train' else 55 if cycle==0 else int(rng.integers(1,13))
            yield f.sha(rng.integers(0,256,size,dtype=np.uint8).tobytes())


def legacy_exclusions(root,factory):
    root=Path(root);families=set();leaves=set();questions=set();pins={};identities=set()
    paths=[root/'eval_cases_heldout/cases.json',root/'verified_250k/valid.jsonl',root/'verified_250k/test.jsonl']
    for path in paths:
        pins[str(path.relative_to(root))]=file_sha256(path)
        with path.open() as stream:
            rows=json.load(stream) if path.suffix=='.json' else (json.loads(line) for line in stream)
            for row in rows:
                families.add(row['family']);questions.add(row['question']);identities.add(row['id'])
                calls=row.get('calls',[])
                if not calls:
                    from .task_fuzz import evaluate,resolve
                    outputs=evaluate(row['task'])
                    for node in row['task']['nodes']:
                        calls.append(dict(skill=node['skill'],op=node['op'],arguments=resolve(node['args'],outputs)))
                for call in calls:
                    if 'input_tokens' in call:tokens=call['input_tokens']
                    elif call['skill']=='calc':
                        args=call['arguments'];tokens=factory.calc(call['op'],args[0],args[1]).calls[0].tokens
                    else:
                        args=call['arguments'];tokens=factory.sort(call['op'],args[0],args[1] if len(args)>1 else None).calls[0].tokens
                    leaves.add(digest(dict(kind=call['skill'],canonical_native_input=tokens)))
    return dict(files=pins,families=sorted(families),leaves=sorted(leaves),questions=sorted(questions),task_ids=sorted(identities))


def legacy_family(case):
    from .task_fuzz import family
    a=case.arguments
    if case.family.startswith('calc.') and 'echo' not in case.family:
        if 'op1' in a:
            nodes=[dict(id='n0',skill='calc',op=a['op1'],args=[a['a'],a['b']]),
                   dict(id='n1',skill='calc',op=a['op2'],args=[{'ref':'n0'},a['c']])]
        else:nodes=[dict(id='n0',skill='calc',op=a['op'],args=[a['a'],a['b']])]
    elif case.family.startswith('sort.'):
        nodes=[dict(id='n0',skill='sort',op=a['op'],args=[a['items']]+([] if a['arg'] is None else [a['arg']]))]
    else:return '-'
    return family(dict(nodes=nodes))


def build(package,seal,catalog,evaluations,replay,out,*,legacy,counts=(500,100,100),seed=108,
          extension_parent=None):
    package,out,replay=map(Path,(package,out,replay))
    if out.exists():raise FileExistsError(out)
    if (package/'BOUND.sha256').read_text().strip()!=seal:raise ValueError('requested canonical package seal differs')
    receipt=verify_binding(package)
    if receipt['kind']!='self-contained-local-native-v3-checkpoint':raise ValueError('unsupported training package kind')
    metadata=json.loads((package/'tools.json').read_text());binding=metadata['native_runtime']
    operator=json.loads((package/'operator_profile.json').read_text())
    bundle=package/binding['bundle_dir'];calls=package/binding['call_profile_dir']
    pins,excluded=evaluation_exclusions(evaluations)
    if pins!={'retention_v3':RETENTION,'assistant_validation_v1':ASSISTANT_VALIDATION} or len(excluded)!=245:
        raise ValueError('required sealed evaluation suites differ')
    if file_sha256(replay/'manifest.json')!=ASSISTANT_REPLAY:raise ValueError('assistant replay/exclusion manifest differs')
    replaymeta=json.loads((replay/'manifest.json').read_text())
    if file_sha256(replay/'excluded_hashes.txt')!=replaymeta['excluded_hashes_sha256']:
        raise ValueError('original validation exclusions differ')
    forbidden=excluded|frozenset((replay/'excluded_hashes.txt').read_text().split())
    phrases=np.load(replay/'phrases.npy');lengths=np.load(replay/'lengths.npy')
    d=Description(layouts(metadata),json.loads(Path(catalog).read_text()),available=np.load(bundle/'available.npy'),
                  blocked_ranges=np.load(bundle/'blocked_ranges.npy'),fs_profile=bundle/'canonical_fs')
    if d.catalog['sha256']!=operator['registry_sha256']:raise ValueError('registry/operator profile differs')
    f=Factory(d,Tokenizer(package/'tokenizer.json'))
    think=f.tokenizer.tok.token_to_id('<|act_think|>')
    if think!=178363:raise ValueError('frozen added THINK token identity differs')
    extension = None
    active_splits=SPLITS
    active_dags=DAGS
    parent_questions=[]
    previous_args=set()
    if extension_parent is not None:
        from . import native_quality_recipes as quality
        extension=quality.parent_exclusions(extension_parent)
        counts=(sum(quality.TARGETS.values()),)
        active_splits=("train",)
        active_dags={**DAGS,**quality.DAGS}
        forbidden=forbidden|frozenset(extension["documents"])
        parent_questions=extension["heldout_question_tokens"]
        previous_args=set(extension["arguments"])
    old=legacy_exclusions(legacy,f)
    if extension is not None:
        old["leaves"]=sorted(set(old["leaves"])|set(extension["leaves"]))
    forbidden_questions=set(old['questions']);forbidden_families=set(old['families']);forbidden_leaves=set(old['leaves'])
    # All exact old questions are an additional native phrase-exclusion stream.
    phrase_rows=[list(p[:int(n)]) for p,n in zip(phrases,lengths)]
    phrase_rows.extend(f.tokenizer.encode(q) for q in old['questions'])
    phrase_rows.extend(parent_questions)
    lengths=np.array([len(p) for p in phrase_rows],np.int64)
    phrases=np.zeros((len(lengths),int(lengths.max())),np.int64)
    for i,p in enumerate(phrase_rows):phrases[i,:len(p)]=p
    f.d_profile_spans=np.load(d.fs_profile/'codec/token_piece_offsets.npy')
    f.d_profile_bytes=np.load(d.fs_profile/'codec/token_piece_bytes.npy')
    bodies=sorted({hashlib.sha256(np.asarray(body,dtype='<u4').tobytes()).hexdigest()
                   for _,body in d.ts.get('dictionary').lay.entries})
    entity_splits={body:'train' if i<70 else 'valid' if i<85 else 'test' for i,body in enumerate(bodies)}
    f.body_splits=entity_splits
    if len(bodies)!=100:raise ValueError('frozen dictionary body population differs')
    plan=dict(version=1,kind='verified-local-native-opcode-data',seed=seed,requested_documents=dict(zip(active_splits,counts)),
              package_binding_sha256=seal,profile_sha256=operator['profile_sha256'],tokenizer_sha256=operator['tokenizer_sha256'],
              runtime_manifest_sha256=binding['bundle_manifest_sha256'],call_manifest_sha256=binding['call_manifest_sha256'],
              evaluation_manifests=pins,assistant_replay_manifest_sha256=ASSISTANT_REPLAY,
              original_validation_exclusions_sha256=replaymeta['excluded_hashes_sha256'],
              phrase_tables={'phrases.npy':file_sha256(replay/'phrases.npy'),'lengths.npy':file_sha256(replay/'lengths.npy')},
              dag_split=active_dags,canonical_body_splits=entity_splits,leaf_tuple_codec='native-input-v1/fs-byte-history-v2/echo-prior-results-v1',
              legacy_regression_exclusions=old,
              latent_think_id=think,added_think_permitted=False,model_or_latent_state_produced=False,
              origin_layout='verified_records/index.npy raw-document spans; question opaque/prompt, body columns token/source_role/outer/actual_admissible',
              producer_sources={name:file_sha256(ROOT/name) for name in ('examples/build_native_task_corpus.tern',
                  'tfs/native_corpus.py','tfs/native_cases.py','tfs/native_trace.py','tfs/native_trace_verify.py','tfs/native_verify.py',
                  'tfs/skill_data_contract.py','ternary/tokens.py')},
              source_order=list(active_splits),source='offline protocol definitions + serialized int64 graph verification',
              sha_document_fraction_cap=.02,
              finite_argument_splits=FINITE,json_array_partitions={'train':JSON_ARRAYS[:18],'valid':JSON_ARRAYS[18:23],'test':JSON_ARRAYS[23:]},
              finite_holdout_limits={'json.boolean':'two possible values, both train-only controls; no independent primitive heldout claim',
                                     'vm.fact':'one test argument9; finite-domain evidence, not extrapolation'},
              dictionary_coverage='enumerate every alias once under70/15/15 canonical-body ownership before weighted recipes',
              entity_holdout_scope='generated native tasks only; separately pinned natural chat replay is not certified unseen factual knowledge',
              production='integer Tern/Metal; no Python production backend',model_policy_certified=False)
    if extension is not None:
        plan.update(extension_recipe=quality.RECIPE,extension_parent=extension["pins"],requested_family_documents=quality.TARGETS,
                    sha_document_fraction_cap=None,finite_argument_splits={"preserved_parent":FINITE},
                    extension_vm_policy="alternate factorial templates n1..6; SUM/FIB aliases exclude old heldout14..19; new bounded numeric tasks",
                    extension_limits="TRAIN only; source/circuit verification, not general VM source or model-chosen skill execution")
        plan["producer_sources"]["tfs/native_quality_recipes.py"]=file_sha256(ROOT/"tfs/native_quality_recipes.py")
    planpin=digest(plan)
    ledger=Ledger(plan['profile_sha256'],plan['tokenizer_sha256'],heldout_families={digest(k):v for k,v in active_dags.items()},
                  entity_splits=entity_splits,evaluation_manifests=pins,evaluation_document_hashes=forbidden)
    verifier=Verifier(bundle,plan['runtime_manifest_sha256'],calls=calls,calls_identity=plan['call_manifest_sha256'])
    out.mkdir(parents=True);reference=out/'reference';reference.mkdir();stage=out/'verified_records';stage.mkdir()
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    shutil.copyfile(out/'plan.json',stage/'plan.json')
    shutil.copyfile(package/'tokenizer.json',out/'tokenizer.json')
    stats={};tasks=set(previous_args);questions=[];body_rows=[];indices=[];lineage=[]
    extension_records=[]
    group_accepted=Counter()
    with (out/'documents.jsonl').open('w') as documents:
        for split,goal in zip(active_splits,counts,strict=True):
            total=Counter();families=Counter();capstats={};accepted=0
            with (reference/(split+'.bin')).open('wb') as tokens,(reference/(split+'.mask.bin')).open('wb') as masks:
                if extension is None:
                    source_cases=(("",case) for case in candidates(f,split,seed))
                else:
                    source_cases=quality.interleaved(f,seed,group_accepted)
                for group,case in source_cases:
                    if extension is None and case.family=='sha.sha256' and families[case.family]>=max(1,goal//50):continue
                    arguments=digest(dict(family=case.family,arguments=case.arguments))
                    if arguments in tasks:continue
                    if any(entity_splits[body]!=split for body in case.entity_ids):continue
                    leaves=leaf_arguments(case,f)
                    oldfamily=legacy_family(case)
                    if split=='train' and (case.question in forbidden_questions or oldfamily in forbidden_families or
                                           any(leaf in forbidden_leaves for leaf in leaves)):continue
                    if any(leaf in ledger.leaf_arguments and ledger.leaf_arguments[leaf]!=split for leaf in leaves):continue
                    trace=case.trace(d,f.tokenizer)
                    if think in trace.ids:raise ValueError('ordinary native corpus cannot include added THINK anywhere')
                    ids=np.asarray(trace.ids,np.int64)
                    if any(np.array_equal(ids[j:j+int(n)],p[:int(n)])
                           for p,n in zip(phrases,lengths) for j in np.flatnonzero(ids==p[0]) if j+int(n)<=len(ids)):
                        continue
                    document=document_sha256(trace.ids,'chat-v1-bos')
                    if document in forbidden or document in ledger.documents:continue
                    verified=verifier.verify(trace)
                    axis='entity' if case.entity_ids else 'dag' if case.family in active_dags else 'argument'
                    provenance=dict(profile_sha256=plan['profile_sha256'],tokenizer_sha256=plan['tokenizer_sha256'],
                                    source_manifest_sha256=planpin,kind='skill',family_sha256=digest(case.family),
                                    split_axis=axis,argument_sha256=arguments,entity_ids=list(case.entity_ids),
                                    leaf_argument_sha256s=leaves,native_token_replay=True)
                    ledger.add(document,split,provenance)
                    np.asarray(trace.ids,dtype='<u4').tofile(tokens);np.asarray(trace.mask,np.uint8).tofile(masks)
                    documents.write(json.dumps(dict(document_sha256=document,split=split,family=case.family,
                        arguments=case.arguments,provenance=provenance,verification=verified))+'\n');documents.flush()
                    tasks.add(arguments);accepted+=1;families[case.family]+=1
                    if extension is not None:
                        group_accepted[group]+=1
                        extension_records.append(dict(family=case.family,arguments=case.arguments))
                        stats["extension_group_documents"]=dict(group_accepted)
                    q=f.tokenizer.encode(case.question.strip())
                    prefix=[0,2,*q,4,3]
                    if trace.ids[:len(prefix)]!=prefix:raise ValueError('native/shared-renderer reference framing differs')
                    body=trace.rows[len(prefix):]
                    indices.append([SPLITS.index(split),len(questions),len(q),len(body_rows),len(body)])
                    questions.extend(q)
                    body_rows.extend([r['token'],r['role'],r['outer'],int(trace.verified_admissible[len(prefix)+j])]
                                     for j,r in enumerate(body))
                    lineage.append('\t'.join([document,digest(case.family),arguments,','.join(leaves),
                                              ','.join(case.entity_ids) or '-',axis,oldfamily]))
                    for key in ('tokens','supervised_tokens','supervised_invocation_tokens','supervised_answer_tokens','forced_tokens'):
                        total[key]+=verified[key]
                    for row,mask,channel in zip(trace.rows,trace.mask,trace.channels):
                        cap=row['current_owner']
                        name=d.catalog['capability_order'][cap] if cap>=0 else 'assistant_answer_or_prompt'
                        bucket=capstats.setdefault(name,Counter());bucket['raw_tokens']+=1
                        bucket['supervised_tokens']+=mask;bucket['forced_tokens']+=int(row['role']==1)
                    stats[split]=dict(documents=accepted,counts=dict(total),families=dict(families),
                                      per_capability={k:dict(v) for k,v in capstats.items()})
                    (out/'progress.json').write_text(json.dumps(dict(status='partial',splits=stats),indent=2)+'\n')
                    if accepted==goal:break
                if accepted!=goal:raise ValueError('bounded unique task search exhausted before requested corpus count')
    if extension is not None:
        stats["extension_coverage"]=quality.coverage(extension_records)
        quality.verify_coverage(stats["extension_coverage"],group_accepted)
        if quality.parent_exclusions(extension_parent)["pins"]!=extension["pins"]:
            raise ValueError("frozen parent changed during quality extension")
    arrays={'config':np.array([1,d.V,2,3,4,think],np.int64),'index':np.array(indices,np.int64),
            'questions':np.array(questions,np.int64),'body':np.array(body_rows,np.int64),
            'phrases':phrases,'lengths':lengths}
    for name,array in arrays.items():np.save(stage/(name+'.npy'),array)
    (stage/'lineage.tsv').write_text('\n'.join(lineage)+'\n')
    (stage/'excluded.txt').write_text('\n'.join(sorted(forbidden))+'\n')
    (stage/'dags.tsv').write_text(''.join(digest(k)+'\t'+str(SPLITS.index(v))+'\n' for k,v in active_dags.items()))
    (stage/'bodies.tsv').write_text(''.join(k+'\t'+str(SPLITS.index(v))+'\n' for k,v in entity_splits.items()))
    for name in ('families','leaves'):(stage/('legacy_'+name+'.txt')).write_text('\n'.join(old[name])+'\n')
    (stage/'inventory.tsv').write_text(''.join(p.name+'\t'+file_sha256(p)+'\n' for p in sorted(stage.iterdir())))
    writer=out/'build_native_task_corpus';source=ROOT/'examples/build_native_task_corpus.tern'
    compile_tern(source.read_text(),writer,source)
    process=subprocess.run([str(writer),str(stage),str(out),file_sha256(stage/'plan.json'),file_sha256(stage/'inventory.tsv')],
                           capture_output=True,text=True,timeout=30,env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'})
    (out/'native_writer.log').write_text(process.stdout+process.stderr)
    if process.returncode:raise RuntimeError(process.stdout+process.stderr)
    for split in active_splits:
        for suffix in ('.bin','.mask.bin'):
            if file_sha256(out/(split+suffix))!=file_sha256(reference/(split+suffix)):
                raise ValueError('native document/mask output differs from independent reference')
    data.write_meta(out,dict(dtype='uint32',token_files=[s+'.bin' for s in active_splits],V=d.V,
                            builder='native-corpus-v1',plan_sha256=planpin,framing='chat-v1-bos',counts=stats))
    manifest=data.validate_dataset(out,d.V,padding=np.load(package/'padding.npy'),splits=active_splits,
                                   provenance=dict(plan_sha256=planpin,package_binding_sha256=seal,ledger=ledger.summary(),
                                                   documents_sha256=file_sha256(out/'documents.jsonl'),splits=stats,
                                                   native_writer_sha256=file_sha256(writer),native_source_sha256=file_sha256(source),
                                                   native_receipt_sha256=file_sha256(out/'native_writer.json'),
                                                   verified_record_inventory_sha256=file_sha256(stage/'inventory.tsv')))
    (out/'SEALED.sha256').write_text(file_sha256(out/'manifest.json')+'\n')
    return manifest
