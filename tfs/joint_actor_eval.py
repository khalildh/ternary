"""Closed-loop compiled actors driven exclusively by one joint parameter bank."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
from triadic.sparse_integer import sparse_integer_matmuls
from . import joint_actor_block as J,actor_mid_data as D,region
from .actor_mid import Clock as OriginalClock,Skill
from .actor_graph_curriculum import prompt,leaf
from .actor_graph_eval import outcome
from .latent_actor_chains import actor_digest


class TokenPort:
    """Protocol log position only: no second neural decoder or KV cache."""
    def __init__(self):self.cfg=SimpleNamespace(V=94);self.pos=0
    def step(self,tokens):
        self.pos+=1
        return np.zeros((1,94),np.int64)


class ProtocolClock(OriginalClock):
    def __init__(self,nets,skill):
        self.nets=nets;self.state=dict.fromkeys(region.REGS,0)
        self.tokens=[];self.owners=[];self.positions=[];self.records=[]
        self.registry_tokens=[];self.registry_events=[];self.registry=False
        self.base=TokenPort();self.logits=None
        self.forbidden_nonzero=0;self.layer_checks=0;self.cross_owner_visible=0
        self.skill=skill;self.mode='token';self.override=None
        self.skill_state=np.zeros(len(skill.state_names),np.int64)
        self.pending=None;self.events=[];self.blocks=[];self.skill_calls=0;self.trace=False

    def view(self,start,count):
        positions,mask=super().view(start,count)
        owners=np.asarray(self.owners)
        self.cross_owner_visible+=int(np.count_nonzero(mask &
            (owners[start:start+count,None]!=owners[None,:start+count])))
        return positions,mask


def emit(clock,tokens):
    """Stop at a controller-reported actor switch/halt, never a gold boundary."""
    owner=clock.state['owner']
    for token in tokens:
        clock.append(int(token))
        if clock.state['owner']!=owner or clock.state['halt']:return


def predict(tr,memory,state,value,book,mode):
    f=tr.forward_call(memory[None],state,np.array([value]),np.array([book]),np.array([mode]))
    logits=f['logits'].reshape(1,J.T,J.V)[0,J.NAMES:]
    return int(logits[0].argmax())-J.NODE,logits[1:].argmax(-1),f['x'].reshape(1,J.T,J.DIM)[:,J.NAMES].copy()


def run(tr,nets,skill,case,layout_seed,interval,predictor=predict,encoder=J.encode_program):
    memory,order=encoder(case,layout_seed)
    states={0:J.node_state([order[0]])};value=case['start'];error=None
    clock=ProtocolClock(nets,skill);clock.feed(prompt(case))
    pcs=[];frames=[];latents=[];checks=0;resets=0;child_frames=[]
    try:
        for index in range(33):
            before=actor_digest(clock)
            pc,frame,state=predictor(tr,memory,states[0],value,case['book'],0)
            assert actor_digest(clock)==before;checks+=1
            states[0]=state;pcs.append(pc);frames.append(frame.tolist())
            latents.append(hashlib.sha256(state.tobytes()).hexdigest())
            emit(clock,frame)
            if clock.state['halt']:break
            clock.drain()
            owner=clock.state['owner']
            if owner==0:raise ValueError('joint request did not spawn a child or halt')
            if not D.NUM<=clock.tokens[-1]<D.NUM+31:
                raise ValueError('compiled tool did not return a scalar')
            result=clock.tokens[-1]-D.NUM
            visible=[t for t,o in zip(clock.tokens,clock.owners) if o==owner]
            if len(visible)<2 or not D.BOOK_A<=visible[1]<=D.BOOK_RAW:
                raise ValueError('invalid child codebook')
            book=visible[1]-D.BOOK_A
            before=actor_digest(clock);root_before=states[0].copy()
            _,reply,child_state=predictor(tr,np.zeros_like(memory),J.node_state([0]),result,book,1)
            assert actor_digest(clock)==before and np.array_equal(root_before,states[0]);checks+=1
            states[owner]=child_state;child_frames.append(reply.tolist())
            emit(clock,reply);clock.drain()
            if clock.state['owner']!=0 or clock.state['mode']!=0:
                raise ValueError('joint child did not return')
            root=[t for t,o in zip(clock.tokens,clock.owners) if o==0]
            if root[-3]!=D.RESULT or root[-1]!=D.DONE or not D.NUM<=root[-2]<D.NUM+31:
                raise ValueError('joint child returned malformed numeric payload')
            value=root[-2]-D.NUM
            if interval and (index+1)%interval==0:
                before=actor_digest(clock);other={k:v.copy() for k,v in states.items() if k}
                states[0]=J.node_state([pc]);resets+=1
                assert actor_digest(clock)==before and all(np.array_equal(states[k],v) for k,v in other.items())
        else:raise ValueError('no predicted halt within 33 calls')
    except ValueError as exc:error=str(exc)
    row=outcome(clock,case,'token',error)
    want=[];v=case['start']
    for s in case['steps']:
        want.append(leaf(v,s['token'],s['right'],2));v=s['value']
    row['correct_ordered_requests']=row['actual_requests']==want
    row['correct_call_prefix']=0
    for actual,expected in zip(row['actual_requests'],want):
        if actual!=expected:break
        row['correct_call_prefix']+=1
    row['complete_chain']=bool(row['correct_ordered_requests'] and row['answer_correct']
        and row['filesystem_correct'] and row['halted'] and error is None
        and len(clock.events)==case['length']
        and all(e['result']==s['value'] for e,s in zip(clock.events,case['steps'])))
    row.pop('exact_execution');row.pop('forbidden_attention')
    row.update(predicted_pcs=pcs,expected_pcs=order[1:case['length']+1].tolist(),
        pc_path_correct=pcs[:case['length']]==order[1:case['length']+1].tolist(),
        root_frames=frames,child_frames=child_frames,latent_hashes=latents,
        state_preservation_checks=checks,root_resets=resets,
        cross_owner_visible_rows=clock.cross_owner_visible,interval=interval)
    return row


def evaluate(checkpoint,out,count=64):
    checkpoint=Path(checkpoint);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    trained=json.loads((checkpoint.parent/'training.json').read_text())
    with np.load(checkpoint) as p:tr=J.Joint(trained['seed'],batch=1,width=trained['width'],
        normalize=trained.get('normalize',False),params={n:p[n] for n in p.files})
    before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    data=Path('build/actor-graph-curriculum-v2');meta=json.loads((data/'manifest.json').read_text())
    nets=region.Nets(data/'actors',94);nets.control.fast=nets.permission.fast=True;skill=Skill(data)
    summaries=[];rows=[]
    with sparse_integer_matmuls() as ops,(out/'episodes.jsonl').open('w') as f:
        for interval in (1,2):
            for length,cases in meta['test_tasks'].items():
                start=time.perf_counter();group=[]
                for i,case in enumerate(cases[:count]):
                    row=run(tr,nets,skill,case,923000+int(length)*1000+i,interval)
                    row.update(seed=trained['seed'],index=i)
                    rows.append(row);group.append(row);f.write(json.dumps(row)+'\n');f.flush()
                summary=dict(seed=trained['seed'],interval=interval,calls=int(length),examples=len(group),
                    complete=sum(r['complete_chain'] for r in group),pc_correct=sum(r['pc_path_correct'] for r in group),
                    seconds=time.perf_counter()-start)
                summaries.append(summary);print(json.dumps(summary),flush=True)
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==before
        report=dict(summary=summaries,checkpoint_sha256=before,checkpoint_unchanged=True,
            integer_operations=dict(ops),state_preservation_checks=sum(r['state_preservation_checks'] for r in rows),
            cross_owner_visible_rows=sum(r['cross_owner_visible_rows'] for r in rows))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=64)
    a=p.parse_args();evaluate(a.checkpoint,a.out,a.count)
