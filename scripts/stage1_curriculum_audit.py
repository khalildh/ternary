"""Read-only independent metadata/mask reference for frozen TRAIN curriculum.

No training-data generation, tokenization, model, compiler, GPU, heldout-example read or source
mutation. Python is statistical/reference analysis, not a production data writer.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tfs import spell,vm,sha_tool


def analyse(source,tool_metadata,training_log=None):
    source=Path(source)
    meta=json.loads((source/'manifest.json').read_text())
    # Pin small manifest metadata, not model or source-array byte inventories.
    manifest_pin=hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()
    if manifest_pin!='50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff':raise ValueError('frozen source metadata differs')
    tools={row['kind']:row for row in json.loads(Path(tool_metadata).read_text())['tools']}
    spelling=spell.Layout(tools['spell']['lo'],letters=tools['spell']['letters'],digits=tools['spell']['digits'],K=tools['spell']['K'])
    machine=vm.Layout(tools['vm']['lo']);hashing=sha_tool.Layout(tools['sha']['lo'])
    index=np.load(source/'verified_records/index.npy',mmap_mode='r')
    body=np.load(source/'verified_records/body.npy',mmap_mode='r')
    masks=np.memmap(source/'train.mask.bin',dtype=np.uint8,mode='r')
    families=collections.defaultdict(collections.Counter)
    letters=collections.Counter();letter_ops={op:collections.Counter() for op in spell.CALLS}
    count_arguments=collections.Counter();at_arguments=collections.Counter();word_lengths=collections.Counter()
    spell_words=set();spell_markers=collections.Counter();spell_errors=collections.Counter();spell_positions=collections.Counter()
    machine_variants={};all_vm_opcodes=collections.Counter();first_register=collections.Counter();vm_markers=collections.Counter()
    sha_bytes=collections.Counter();sha_lengths=collections.Counter();sha_markers=collections.Counter()
    bridge_lengths=collections.Counter();bridge_targets=0;bridge_unique_invocation=0
    dags=collections.defaultdict(collections.Counter);offset=checked=0
    for position,line in enumerate((source/'documents.jsonl').open()):
        if int(index[position][0])!=0:raise ValueError('TRAIN prefix ended before expected document count')
        row=json.loads(line)
        if row['split']!='train':raise ValueError('TRAIN prefix/source metadata mismatch')
        split,q,nq,b,nb=map(int,index[position]);length=nq+4+nb;prefix=nq+4
        if split!=0:raise ValueError('TRAIN metadata/index split mismatch')
        section=body[b:b+nb];mask=masks[offset:offset+length];verification=row['verification'];calls=verification['calls']
        np.testing.assert_array_equal(mask[:prefix],0)
        np.testing.assert_array_equal(mask[prefix:],section[:,3])
        np.testing.assert_array_equal(section[:,3],section[:,1]==0)
        answer_start=max(call['terminal'] for call in calls)+1
        invocation=int(mask[:answer_start].sum());answer=int(mask[answer_start:].sum())
        if (invocation,answer)!=(verification['supervised_invocation_tokens'],verification['supervised_answer_tokens']):raise ValueError('independent channel segmentation differs')
        modeled=[int(token) for token,role,outer,admissible in section[:answer_start-prefix] if role==0]
        if modeled!=[token for call in calls for token in call['arguments']]:raise ValueError('modeled call arguments differ')
        for call in calls:
            # Every opener/argument/closing marker is a real supervised target.
            for j,token in enumerate(call['arguments']):
                at=call['start']+j
                if mask[at]!=1 or int(section[at-prefix,0])!=token:raise ValueError('call token is not a supervised source target')
        family=row['family'];arguments=row['arguments'];g=families[family]
        g.update(documents=1,raw_tokens=length,calls=len(calls),invocation_targets=invocation,answer_targets=answer,
                 forced_tokens=int(np.count_nonzero(section[:,1]==1)),success_calls=sum(c['status']==1 for c in calls),error_calls=sum(c['status']==2 for c in calls))
        if family.startswith('spell.'):
            op,word,arg=arguments['op'],arguments['word'],arguments['arg'];word_lengths[len(word)]+=1;spell_words.add(word)
            native_arg=spelling.own_letters[ord(arg)-97] if op=='count' else arg
            expected=spelling.call(op,spelling.word(word),native_arg)
            if calls[0]['arguments']!=expected:raise ValueError('spelling input encoding differs from reference')
            letters.update(word);letter_ops[op].update(word)
            for j,c in enumerate(word):spell_positions[f'{j+1}:{c}']+=1
            if op=='count':count_arguments[arg]+=1
            if op=='at':at_arguments[str(arg)]+=1
            spell_errors[op]+=int(calls[0]['status']==2)
            spell_markers.update(opener=1,eq=expected.count(spelling.EQ),input_separator=expected.count(spelling.IN),
                                 own_letter_targets=sum(t in spelling.own_letters for t in expected),
                                 base_word_piece_targets=sum(t<spelling.lo for t in expected),
                                 own_digit_targets=sum(t in spelling.own_digits for t in expected))
        if family.startswith('vm.'):
            variant,args=arguments['variant'],arguments['args']
            program=[('set','a',args[0]),('div','a',0)] if variant=='divzero' else vm.PROGRAMS[variant](*args)
            expected=machine.program(program)
            if calls[0]['arguments']!=expected:raise ValueError('VM reference program encoding differs')
            record=machine_variants.setdefault(variant,dict(documents=0,invocation_targets=0,answer_targets=0,inputs=collections.Counter(),
                programs=set(),templates=set(),opcodes=collections.Counter(),instruction_lengths=collections.Counter()))
            record['documents']+=1;record['invocation_targets']+=invocation;record['answer_targets']+=answer
            record['inputs'][json.dumps(args,separators=(',',':'))]+=1;record['programs'].add(tuple(expected))
            load_count=4 if variant=='gcd' else 1 if variant=='divzero' else 2
            template=tuple((opcode,x,'INPUT_DIGIT' if j<load_count else y) for j,(opcode,x,y) in enumerate(program))
            record['templates'].add(template);record['opcodes'].update(opcode for opcode,_,_ in program)
            record['instruction_lengths'][len(program)]+=1;all_vm_opcodes.update(opcode for opcode,_,_ in program)
            first_register[program[0][1]]+=1;vm_markers.update(run=expected.count(machine.RUN),go=expected.count(machine.GO))
        if family=='sha.sha256':
            payload=bytes.fromhex(arguments['payload_hex'])
            if calls[0]['arguments']!=hashing.call(payload):raise ValueError('SHA byte encoder differs')
            sha_lengths[len(payload)]+=1;sha_bytes.update(payload);sha_markers.update(call=1,go=1,byte_targets=len(payload))
        if '->'in family:
            signature='->'.join(str(c['capability'])+':'+str(c['operation']) for c in calls)
            dags[family].update(documents=1,calls=len(calls),invocation_targets=invocation,answer_targets=answer)
            dags[family]['signature:'+signature]+=1
        if family.startswith(('spell.','vm.')) or family=='sha.sha256' or '->'in family:
            bridge_unique_invocation+=invocation
            for call in calls:
                close=call['start']+len(call['arguments'])-1
                if close>512:raise ValueError('proposed invocation prefix exceeds K0 ABI')
                bridge_lengths[close]+=1;bridge_targets+=int(mask[:close+1].sum())
        offset+=length;checked+=1
        # The frozen source orders TRAIN before VALID/TEST. Stop without even
        # decoding a heldout record; do not use heldout questions for proposals.
        if checked==meta['splits']['train']['unique_documents']:break
    if offset!=len(masks) or checked!=3000:raise ValueError('complete TRAIN counts differ')
    if sum(v['invocation_targets']+v['answer_targets'] for v in families.values())!=meta['splits']['train']['supervised_tokens']:raise ValueError('policy coverage differs')
    for record in machine_variants.values():
        record['unique_programs']=len(record.pop('programs'));record['structural_templates']=len(record.pop('templates'))
    exposure={}
    if training_log is not None:
        totals=np.zeros(3,np.int64)
        for line in Path(training_log).read_text().splitlines():
            words=line.split()
            if words and words[0]=='sources':
                step=int(words[1]);totals+=np.array(list(map(int,words[2:])),np.int64)
                if step in (128,512,896,1024):
                    factor=float(totals[0]*512/len(masks))
                    exposure[str(step)]=dict(source_windows=totals.tolist(),native_processed_tokens=int(totals[0]*512),
                        native_raw_token_equivalent_passes=factor,
                        expected_fact_GO_targets_if_uniform_starts=6*factor,expected_spell_EQ_targets_if_uniform_starts=442*factor,
                        assumption='uniform512-token starts; expectations, not replayed per-record exposure')
    return dict(version=1,kind='read-only-train-curriculum-audit',source_manifest_sha256=manifest_pin,
        train_documents=checked,raw_tokens=offset,supervised_invocation_targets=sum(g['invocation_targets'] for g in families.values()),
        supervised_answer_targets=sum(g['answer_targets'] for g in families.values()),families=dict(families),
        spell=dict(documents=sum(g['documents'] for f,g in families.items() if f.startswith('spell.')),unique_words=len(spell_words),word_lengths=word_lengths,
            word_letter_counts=letters,word_letters_by_op=letter_ops,count_argument_letters=count_arguments,at_argument_values=at_arguments,
            supervised_markers=spell_markers,error_documents_by_op=spell_errors,letter_positions=spell_positions,
            input_encoding='dedicated own-letter tokens; ordinary BPE word inputs absent',
            forced_output_encoding='base alphabet IDs81..106 and base digits32..41; no forced target is supervised'),
        vm=dict(variants=machine_variants,opcode_targets={op:all_vm_opcodes[op] for op in vm.OPS},first_register_targets=first_register,supervised_markers=vm_markers,
                encoding='all algorithms share RUN/GO; model emits program, no distinct algorithm call token'),
        sha=dict(documents=sum(sha_lengths.values()),payload_lengths=sha_lengths,supervised_byte_counts={f'{b:02x}':sha_bytes[b] for b in range(256)},
            distinct_positive_byte_targets=len(sha_bytes),missing_positive_byte_targets=[f'{b:02x}' for b in range(256) if not sha_bytes[b]],supervised_markers=sha_markers),
        composition_dags=dict(dags),logged_training_exposure=exposure,
        closure_target_ids=dict(spell_eq=spelling.EQ,vm_go=machine.GO,sha_go=hashing.GO),
        bridge_proposal_support=dict(scope='counts only; no prefix dataset generated',TRAIN_prefix_windows=sum(bridge_lengths.values()),
            exact_N_counts=bridge_lengths,unique_prefix_Ns=len(bridge_lengths),
            invocation_target_exposures=bridge_targets,unique_invocation_source_targets=bridge_unique_invocation,
            repeated_prior_invocation_targets=bridge_targets-bridge_unique_invocation,
            source_span='BOS through existing supervised native close, source mask unchanged',
            families='spell, individual VM variants, SHA, two existing TRAIN composition DAGs'),
        checks=dict(mask_and_body_admissibility=True,independent_invocation_answer_segmentation=True,all_modeled_call_tokens_supervised=True,
                    spell_vm_sha_input_mappings_match_reference=True),
        limits=['TRAIN only; no VALID/TEST example read or targeted generation','no new data or source mutation','no full source/model hash or compiler/GPU',
                'metadata/mask audit, not model likelihood/gradient/causal diagnosis','logged exposure uses expectations rather than exact window replay'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('tools');p.add_argument('out',type=Path)
    p.add_argument('--training-log');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    report=analyse(a.source,a.tools,a.training_log);a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(documents=report['train_documents'],invocation=report['supervised_invocation_targets'],answer=report['supervised_answer_targets'],
                         spell_markers=report['spell']['supervised_markers'],vm_markers=report['vm']['supervised_markers'],
                         sha_distinct_positive_byte_targets=report['sha']['distinct_positive_byte_targets'])),flush=True)
