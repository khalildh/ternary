"""Read-only reference/HF inspection of an already sealed native corpus.

Writes metadata for every existing heldout record, without selecting examples,
changing splits or emitting training tokens. Model/GPU policy is not evaluated.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ternary.tokens import Tokenizer
from tfs.native import file_sha256
from tfs.native_binding import verify as verify_binding
from tfs.skill_data_contract import document_sha256


def report(corpus,identity,package,output):
    corpus,package,output=map(Path,(corpus,package,output))
    if output.exists():raise FileExistsError(output)
    if file_sha256(corpus/'manifest.json')!=identity or (corpus/'SEALED.sha256').read_text().strip()!=identity:
        raise ValueError('sealed native corpus identity differs')
    meta=json.loads((corpus/'manifest.json').read_text());plan=json.loads((corpus/'plan.json').read_text())
    if (package/'BOUND.sha256').read_text().strip()!=plan['package_binding_sha256']:
        raise ValueError('report package binding differs')
    verify_binding(package)
    operator=json.loads((package/'operator_profile.json').read_text())
    order=[None]*18
    for name,cap in operator['capability_ids'].items():order[cap]=name
    operations=operator['native_operations']
    if file_sha256(corpus/'tokenizer.json')!=meta['tokenizer_sha256']:raise ValueError('tokenizer differs')
    tok=Tokenizer(corpus/'tokenizer.json')
    stage=corpus/'verified_records';index=np.load(stage/'index.npy',mmap_mode='r')
    questions=np.load(stage/'questions.npy',mmap_mode='r');bodies=np.load(stage/'body.npy',mmap_mode='r')
    split_names=('train','valid','test');arrays={};masks={};offsets=Counter()
    for split in split_names:
        for suffix,key in (('.bin','tokens_sha256'),('.mask.bin','mask_sha256')):
            if file_sha256(corpus/(split+suffix))!=meta['splits'][split][key]:raise ValueError('token/mask bytes differ')
        arrays[split]=np.memmap(corpus/(split+'.bin'),dtype='<u4',mode='r')
        masks[split]=np.memmap(corpus/(split+'.mask.bin'),dtype=np.uint8,mode='r')
    stats={s:dict(records=0,canonical_bodies=set(),dictionary_aliases=0,dictionary_positive=0,dictionary_missing=0,
                  operations={},answer_attribution=Counter(),mask_checks=0,graph_cells=0) for s in split_names}
    output.mkdir(parents=True)
    with (output/'heldout_records.jsonl').open('w') as heldout,(corpus/'documents.jsonl').open() as stream:
        for i,line in enumerate(stream):
            row=json.loads(line);split=row['split'];record=index[i]
            sid,q,nq,b,nb=map(int,record)
            if split_names[sid]!=split:raise ValueError('record split differs')
            proof=row['verification'];n=proof['tokens'];start=offsets[split];end=start+n
            ids=arrays[split][start:end];mask=masks[split][start:end]
            if document_sha256(ids,'chat-v1-bos')!=row['document_sha256']:raise ValueError('whole-document lineage differs')
            if np.any(ids==plan['latent_think_id']):raise ValueError('added THINK in ordinary source')
            if not np.array_equal(ids[nq+4:],bodies[b:b+nb,0]):raise ValueError('native body/witness differs')
            expected=(bodies[b:b+nb,1]==0).astype(np.uint8)
            if np.any(mask[:nq+4]) or not np.array_equal(mask[nq+4:],expected):raise ValueError('native target origins differ')
            item=stats[split];item['records']+=1
            item['canonical_bodies'].update(row['provenance']['entity_ids'])
            item['dictionary_aliases']+=int(bool(row['provenance']['entity_ids']))
            item['mask_checks']+=proof['supervised_mask_checks']
            item['graph_cells']+=sum(v for k,v in proof.items() if k.endswith('cells_checked'))
            first=proof['calls'][0]['capability'];item['answer_attribution'][order[first]]+=proof['supervised_answer_tokens']
            calls=[]
            for call in proof['calls']:
                name=order[call['capability']];op=operations[name][call['operation']]
                key=name+'/'+op;entry=item['operations'].setdefault(key,Counter())
                entry['calls']+=1;entry['terminal_OK' if call['status']==1 else 'terminal_ERROR']+=1
                begin,stop=call['start'],call['terminal']+1
                role=bodies[b+begin-(nq+4):b+stop-(nq+4),1]
                forced=ids[begin:stop][role==1]
                entry['forced_targets']+=len(forced)
                entry['supervised_invocation_targets']+=int(mask[begin:stop].sum())
                if name=='dictionary.lookup':
                    present=bool(row['provenance']['entity_ids'])
                    item['dictionary_positive' if present else 'dictionary_missing']+=1
                calls.append(dict(capability=name,operation=op,status=call['status'],ticket=call['ticket'],
                                  supplied_native_input=call['arguments']))
            if split!='train':
                answer_n=proof['supervised_answer_tokens']
                heldout.write(json.dumps(dict(document_id=row['document_sha256'],split=split,family=row['family'],
                    question=tok.decode(questions[q:q+nq].tolist()),
                    answer=tok.decode(ids[-answer_n:-1].tolist()),expected_calls=calls,
                    original_split_token_span=[start,end],framing='chat-v1-bos',
                    entity_ids=row['provenance']['entity_ids'],origin='all existing heldout records; no model-based selection'))+'\n')
            offsets[split]=end
    for split in split_names:
        if offsets[split]!=len(arrays[split]):raise ValueError('unaccounted split suffix')
        stats[split]['canonical_bodies']=len(stats[split]['canonical_bodies'])
        stats[split]['operations']={k:dict(v) for k,v in stats[split]['operations'].items()}
        stats[split]['answer_attribution']=dict(stats[split]['answer_attribution'])
    result=dict(version=1,corpus_manifest_sha256=identity,source_plan=plan,splits=stats,
                stored_counts=meta['provenance']['splits'],heldout_records_sha256=file_sha256(output/'heldout_records.jsonl'),
                model_policy_evaluated=False,gpu_executed=False,
                scope='read-only lineage/mask/coverage inspection; all heldout records retained, no model-based selection')
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','identity','package','output'):p.add_argument(name)
    a=p.parse_args();report(a.corpus,a.identity,a.package,a.output)
