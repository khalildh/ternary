"""Stage exact-length actor prefixes for later native authorized phase capture.

This is offline dataset selection, not a runtime scheduler or a fabricated
readiness witness. Native Dec/Lat/controller execution must certify the staged
records before their training arrays are considered captured.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .actor_artifact import WireGraph


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(corpus, parser, output, *, per_split=4, maximum_n=64):
    corpus, output = Path(corpus), Path(output)
    meta = json.loads((corpus/'meta.json').read_text())
    if meta.get('actor_protocol_version') != 2 or meta.get('actor_action_source') != 'teacher curriculum':
        raise ValueError('only preserved versioned teacher actor curriculum is accepted')
    if not 1 <= maximum_n <= 64 or not 1 <= per_split <= 32:
        raise ValueError('bounded phase staging requires N<=64 and <=32 examples/split')
    layout = meta['layout'];lo = layout['v0'];think = lo+7
    episodes = [json.loads(line) for line in (corpus/'episodes.jsonl').read_text().splitlines()]
    ownership = {}
    for index,episode in enumerate(episodes):
        for actor,doc in enumerate(episode['documents']):
            if doc in ownership: raise ValueError('duplicate source document ownership')
            ownership[doc] = dict(episode=index,actor_id=actor,family=episode['family'],split=episode['split'],
                                  teacher_trace_sha256=episode['trace_sha256'])
    graph=WireGraph(parser)
    records=[];split_hashes={}
    for split in ('train','valid'):
        ids=np.fromfile(corpus/(split+'.bin'),dtype=np.dtype(meta['dtype']))
        masks=np.fromfile(corpus/(split+'.mask.bin'),dtype=np.uint8)
        if len(ids)!=len(masks):raise ValueError('mask/token length differs')
        cuts=np.flatnonzero(ids==0)
        found=[];hashes=set()
        for start,end in zip(cuts,cuts[1:]):
            if end==start+1:continue
            doc=np.r_[0,ids[start+1:end]].astype(np.int64)
            loss=np.r_[0,masks[start+1:end]]
            sha=hashlib.sha256(doc.tobytes()).hexdigest()
            owner=ownership.get(sha)
            if owner is None or owner['split']!=split:
                raise ValueError('zero-delimited document differs from certified episode hashes')
            hashes.add(sha)
            state=np.zeros(6,np.int64)
            for pos,(token,supervised) in enumerate(zip(doc,loss)):
                # Native actor controls are legal candidates only at an idle
                # MODEL boundary, never from forced/runtime/task/mail tokens.
                if supervised and int(token-lo) in (0,3,4,5,6,8) and state[0]==0 and 0<pos<=maximum_n:
                    prefix=doc[:pos].copy()
                    if think in prefix:raise ValueError('accepted THINK must not appear as a committed input')
                    found.append(dict(**owner,source_document_sha256=sha,committed_position=pos,
                        target_token_id=int(token),tokens=prefix,source_role=0,skill_forced=False,
                        actor_parser_idle=True,field_owner=-1,actor_epoch=1))
                    break  # at most one decision per independently split document
                if supervised:
                    step=graph.step(np.r_[state,pos,int(token)]);state=step[:6]
                    if step[8]:raise ValueError('preserved teacher document caused actor parser error')
        split_hashes[split]=hashes
        # Prefer different coordination families and actor IDs before repeats.
        priority={name:i for i,name in enumerate(('nested','delegate','cancel','discovery','empty_recv','direct'))}
        found.sort(key=lambda r:(priority[r['family']],r['actor_id']==0,r['actor_id'],r['episode']))
        chosen=[];seen_groups=set()
        for row in found:
            key=row['family']
            if key not in seen_groups:chosen.append(row);seen_groups.add(key)
            if len(chosen)==per_split:break
        for row in found:
            if len(chosen)>=per_split:break
            if not any(row is old for old in chosen):chosen.append(row)
        if len(chosen)<per_split:raise ValueError('not enough certified bounded actor decision prefixes')
        records.extend(chosen)
    if split_hashes['train'] & split_hashes['valid']:raise ValueError('actor source train/valid leakage')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    prefix_splits={}
    for index,row in enumerate(records):
        tokens=row.pop('tokens');k=1+(index%2)
        prefix_hash=hashlib.sha256(tokens.tobytes()).hexdigest()
        if prefix_hash in prefix_splits:raise ValueError('duplicate/overlapping staged phase prefixes')
        prefix_splits[prefix_hash]=row['split']
        directory=output/f'{row["split"]}_N{len(tokens):02d}_K{k}'
        directory.mkdir(exist_ok=True)
        name=f'prefix_{index:03d}.npy';np.save(directory/name,tokens)
        rows.append(dict(**row,record=index,k=k,n=len(tokens),prefix_file=str((directory/name).relative_to(output)),
            prefix_sha256=digest(directory/name),source_corpus=str(corpus.resolve()),
            source_tokens_sha256=digest(corpus/(row['split']+'.bin')),
            source_mask_sha256=digest(corpus/(row['split']+'.mask.bin')),
            target_source='teacher-authorized phase curriculum; not model-chosen benefit',
            authorization_captured=False,numeric_readiness_source='pending native Dec/Lat device capture',
            accepted_think_in_input=False,exact_n_bucket=True,exact_k_bucket=True))
    (output/'prefix_records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    identity=dict(version=1,kind='actor-phase-prefix-staging',records=len(rows),maximum_n=maximum_n,
        source_meta_sha256=digest(corpus/'meta.json'),source_episodes_sha256=digest(corpus/'episodes.jsonl'),
        source_tokenizer_sha256=digest(corpus/'tokenizer.json'),source_graph_sha256=meta['graph_sha256'],
        staged_records_sha256=digest(output/'prefix_records.jsonl'),authorization_captured=False,
        native_capture_required=True,teacher_targets=True,learned_decisions=False)
    (output/'staging.json').write_text(json.dumps(identity,indent=2)+'\n')
    return identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus');p.add_argument('parser');p.add_argument('output')
    p.add_argument('--per-split',type=int,default=4)
    a=p.parse_args();print(json.dumps(select(a.corpus,a.parser,a.output,per_split=a.per_split),indent=2))

if __name__=='__main__':main()
