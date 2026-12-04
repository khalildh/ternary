"""Full-model native experiments, isolated from public campaign authority.

Use the pinned campaign's trainer, examples, masks and equal-weight merge.
Selection uses valid records; heldout data is reserved for final qualification.
No function in this module promotes or edits a public checkpoint.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
from crowd import agent_package as P
from scripts.webgpu_train.campaign_round import dataset

ARMS = [
    dict(name='short', examples_per_family=1, language_ratio=1, lr=67109),
    dict(name='long', examples_per_family=4, language_ratio=1, lr=67109),
    dict(name='long_low_lr', examples_per_family=4, language_ratio=1, lr=16777),
    dict(name='long_language', examples_per_family=2, language_ratio=3, lr=67109),
    dict(name='extended', examples_per_family=16, language_ratio=1, lr=67109),
]


def selected_records(curriculum, arm, offset):
    pools = {}
    for item in curriculum['examples']:
        r = item['record']
        if r['split'] == 'train': pools.setdefault(r['family'], []).append(item)
    families = sorted(set(pools) - {'language.replay'})
    assert {'actor.delegate.depth1','actor.delegate.depth2'} <= set(families)
    rows = []
    for repetition in range(arm['examples_per_family']):
        for slot, family in enumerate(families):
            rows.append(pools[family][(offset + repetition) % len(pools[family])])
            for replay in range(arm['language_ratio']):
                position = ((offset + repetition) * len(families) + slot) * arm['language_ratio'] + replay
                rows.append(pools['language.replay'][position % len(pools['language.replay'])])
    assert len(rows) % 2 == 0
    return rows


def validation_data(curriculum, out):
    """Same document/mask convention as campaign_judge; only the valid split."""
    groups = {}
    for item in curriculum['examples']:
        r = item['record']
        if r['split'] == 'valid': groups.setdefault(r['family'], []).append(r)
    result = []
    for family, rows in sorted(groups.items()):
        seq = max(len(r['token_ids']) for r in rows)
        ids, masks = [], []
        for r in rows:
            assert r['loss_mask'][0] == 0
            pad = seq - len(r['token_ids'])
            ids += r['token_ids'] + [0] * pad
            masks += r['loss_mask'] + [0] * pad
        ids.append(0); masks.append(0)
        directory = out / family; directory.mkdir(parents=True)
        np.asarray(ids, '<u4').tofile(directory / 'valid.bin')
        np.asarray(masks, np.uint8).tofile(directory / 'valid.mask.bin')
        (directory/'meta.json').write_bytes(P.canonical(dict(dtype='uint32',token_files=['valid.bin'])))
        result.append(dict(family=family, seq=seq, eval_tokens=seq*len(rows),
                           supervised_tokens=sum(masks), rows=len(rows)))
    assert len(result) == 11
    return result


def score(root, state, data, groups, logs, report):
    logs.mkdir(parents=True, exist_ok=True)
    scores = {}
    for g in groups:
        report('evaluating ' + g['family'])
        text = P.J.run([root/'native/hybrid_int_train','eval',state,f'data={data/g["family"]}',
            'batch=1',f'seq={g["seq"]}',f'eval_tokens={g["eval_tokens"]}','mixed=0',
            'attn=recompute','attn_chunk=32','layer_recompute=1'], threads=1,device='gpu',timeout=600)
        (logs/(g['family']+'.log')).write_text(text)
        lines = [line for line in text.splitlines() if line.startswith('eval ')]
        assert len(lines) == 1, text[-1000:]
        m = re.search(r' ([0-9.eE+-]+) masked (\d+) of (\d+)$',lines[0])
        assert m, lines[0]
        loss, count, total = float(m[1]),int(m[2]),int(m[3])
        assert math.isfinite(loss) and loss >= 0 and count == g['supervised_tokens'] and total == g['eval_tokens']
        scores[g['family']] = dict(loss=loss,tokens=count,rows=g['rows'])
        report('scored ' + g['family'], scores=scores)
    return scores


def run(root, output, arm_name, offset=8, seed_index=None, source_override=None, evaluation="valid"):
    root,output=Path(root),Path(output)
    if offset < 0 or seed_index is not None and seed_index < 0:
        raise ValueError('negative selection or seed index')
    if arm_name not in ['base']+[a['name'] for a in ARMS] or evaluation not in ('valid','heldout','none'):
        raise ValueError('unknown experiment or evaluation split')
    output.mkdir(parents=True,exist_ok=False)
    def report(stage, **values):
        record=dict(stage=stage,arm=arm_name,time=time.time(),**values)
        (output/'progress.json').write_text(json.dumps(record,allow_nan=False))
        print(json.dumps(record),flush=True)
    source=Path(source_override) if source_override else root/'package'; model=P.check_package(source)
    original=json.loads((root/'curriculum.json').read_text())
    if evaluation == 'valid':
        evaluation_data=output/'validation';groups=validation_data(original,evaluation_data)
    else:
        evaluation_data=root/'heldout';groups=json.loads((evaluation_data/'groups.json').read_text())['groups']
    def evaluate_state(state):
        return score(root,state,evaluation_data,groups,output/'evaluation',report) if evaluation!='none' else {}
    if arm_name=='base':
        values=evaluate_state(source)
        result=dict(arm='base',source_package_id=model['package_id'],scores=values)
    else:
        arm=next(a for a in ARMS if a['name']==arm_name)
        selected=selected_records(original,arm,offset)
        valid_rows=[x for x in original['examples'] if x['record']['split']=='valid' and x['record']['family']=='language.replay']
        valid=valid_rows[(seed_index or 0)%len(valid_rows)]
        seeds=(seed_index if seed_index is not None else offset)*2
        names=sorted(n for n,row in model['files'].items() if row['role']!='protected')
        outputs=[]; training=[]; half=len(selected)//2
        for shard in range(2):
            report(f'preparing shard {shard+1}')
            subset=copy.deepcopy(selected[shard*half:(shard+1)*half]+[valid])
            for item in subset: item['record']['package_id']=model['package_id']
            curriculum={**original,'package_id':model['package_id'],'examples':subset}
            data=output/f'data-{shard}'
            steps,seq=dataset(root/'native/crowd_llm_tool',curriculum,data,seeds+shard+1)
            options=f'etrit=1 mixed=0 lr={arm["lr"]} attn=recompute attn_chunk=32 layer_recompute=1'
            report(f'training shard {shard+1}',steps=steps,seq=seq)
            start=time.monotonic()
            checkpoint,text=P.J.run_job(root/'native/hybrid_int_train',output/f'run-{shard}',source,data,
                steps,seq,seeds+shard+1,options,threads=1,device='gpu')
            (output/f'train-{shard}.log').write_text(text)
            P.J.check(root/'native/crowd_llm_tool',names,source,checkpoint,steps,output/f'check-{shard}.txt')
            training.append(dict(shard=shard,steps=steps,seq=seq,seconds=time.monotonic()-start,
                context_tokens=sum(len(x['record']['token_ids']) for x in subset[:-1]),
                supervised_tokens=sum(sum(x['record']['loss_mask']) for x in subset[:-1])))
            outputs.append(checkpoint)
        report('merging both shard updates')
        merged=output/'merged'
        merge_log=P.J.merge(root/'native/crowd_llm_tool',merged,names,source,outputs,momentum='zero',threads=1)
        (output/'merge.log').write_text(merge_log)
        candidate=output/'candidate'
        P.snapshot(source,candidate)
        manifest=copy.deepcopy(model)
        for name in names:
            shutil.copyfile(merged/name,candidate/name)
            manifest['files'][name].update(size=(candidate/name).stat().st_size,sha256=P.J.file_sha(candidate/name))
        manifest=P._write_manifest(candidate,manifest);P.check_package(candidate,manifest['package_id'])
        values=evaluate_state(candidate)
        result=dict(arm=arm,offset=offset,seed_index=seed_index,evaluation=evaluation,source_package_id=model['package_id'],
                    candidate_package_id=manifest['package_id'],training=training,scores=values,
                    selected_record_sha256=[P.digest(x['record']) for x in selected],
                    scope='native full-model training and merge; '+evaluation+' evaluation; no promotion',
                    shard_files=[{n:dict(size=(state/n).stat().st_size,sha256=P.J.file_sha(state/n)) for n in names} for state in outputs])
    (output/'result.json').write_text(json.dumps(result,allow_nan=False));report('completed')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('output');p.add_argument('arm');p.add_argument('--offset',type=int,default=8)
    p.add_argument('--seed-index',type=int);p.add_argument('--source');p.add_argument('--evaluation',choices=['valid','heldout','none'],default='valid')
    a=p.parse_args();run(a.root,a.output,a.arm,a.offset,a.seed_index,a.source,a.evaluation)
