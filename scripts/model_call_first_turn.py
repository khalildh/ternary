"""Conservative first-turn audit of preserved legacy open-loop episodes.

Never lets traffic following a committed policy chat boundary qualify. This is
an additional acceptance check; it does not rewrite the archived scorer output.
"""
import argparse
import re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from tfs.native_capability import file_hash
from scripts import model_call_learning as M
from scripts import model_call_seed_pilot as P


def first_turn(traces, stops):
    for i,t in enumerate(traces):
        if t[0]==0 and t[1] in stops and t[2]==0 and t[13]==1 and t[14]==0:
            return traces[:i],int(t[6]),i
    return traces,None,None


def audit(root):
    tok=Tokenizer.from_file(str(P.PACKAGE/'tokenizer.json'))
    stops=[tok.token_to_id(n) for n in ('<|endoftext|>','<|system|>','<|user|>','<|assistant|>','<|end|>')]
    rows=[];original=P.read(root/'baseline.json')
    for task in P.read(root/'plan.json')['rows']:
        if task['split']!='heldout':continue
        folder=Path(task['path']);traces=np.load(folder/'model.sampled.npy')
        kept,position,index=first_turn(traces,stops)
        bound=M.authenticated_answer_boundary(folder,task,P.PACKAGE)
        inside=bound is not None and (position is None or bound['reply_end']<position)
        ids=M.answer_policy_ids(kept,bound['reply_end'] if inside else None)
        answer=tok.decode(ids,skip_special_tokens=False).strip()
        match=re.fullmatch(r'(?:The result is\s+)?(-?\d+)\.?',answer)
        exact=match is not None and match.group(1)==task['expected']
        passed=bool(exact and inside and bound['request_matches_task'] and bound['reply_matches_task'])
        old=next(r for r in original['rows'] if r['id']==task['id'])
        # Old scoring independently verifies no pending logical ticket.
        passed=passed and not any(np.load(folder/'model.calls.npy')[3+6*j+1]==0 and np.load(folder/'model.calls.npy')[3+6*j+5]==1 for j in range(4))
        rows.append(dict(id=task['id'],first_boundary_index=index,first_boundary_position=position,
                         original_steps=len(traces),first_turn_steps=len(kept),answer=answer,
                         answer_exact=exact,authenticated_reply_before_boundary=inside,
                         task_pass=passed,archived_task_pass=old['task_pass'],
                         original_provider_calls=old['provider_calls'],trace_sha256=file_hash(folder/'model.sampled.npy')))
    return dict(scope='Additional conservative first-turn acceptance check; legacy reports preserved. Any first committed policy chat boundary cuts off subsequent traffic.',
                original_scorer_sha256=file_hash(root/'baseline.json'),stop_ids=stops,
                cases=len(rows),task_passes=sum(r['task_pass'] for r in rows),answers_exact=sum(r['answer_exact'] for r in rows),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.out);P.write(a.out/'first_turn_receipt.json',result)
    print({k:result[k] for k in ('cases','task_passes','answers_exact')})
