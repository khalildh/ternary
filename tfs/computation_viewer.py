"""Build versioned, lazy replay traces from three independently executed representations.

All int64 values are JSON decimal strings, including operands: browsers must not
round values above 2**53. Full port parity is mandatory, sampled internal detail
is explicitly distinguished from exhaustive output verification.
"""
import argparse
from array import array
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from .native_agent_survey import SurveyProgram
from .native_value_capture import CaptureProgram
from .reglu_export_runtime import Program, sha
from .reglu_lens import LensNetwork, Provenance
from .tensor_recurrence import Graph, OPS
from .recurrent_actor import Run
from .native_agent_study import token_name
from . import actor_mid_data as D

FORMAT = 'synchronized-computation-v1'
TARGET = 5258124
TARGET_NODE = 'n555'
TARGET_ELEMENT = 488  # head 3, global key position 8 (capacity160)
TARGET_TICK = 50


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(',', ':')) + '\n')


def strings(value):
    return [str(int(x)) for x in np.asarray(value).ravel()]


def flat_parts(value):
    return np.concatenate([np.asarray(a).ravel() for a in value]) if isinstance(value, tuple) else np.asarray(value).ravel()


class Native(SurveyProgram, CaptureProgram):
    pass


class Engine:
    def __init__(self, graph, archive, native, plain, provenance, *, detail_limit=24):
        self.graph = Graph.load(graph)
        self.lowered = LensNetwork.load(archive)
        self.native = Native(native)
        self.plain = Program(plain)
        self.prov = Provenance(directory=provenance)
        self.meta = self.lowered.meta
        proof = self.native.manifest['native_survey']['provenance']
        if sha(archive) != self.native.manifest['source_sha256'] or sha(Path(provenance)/'nodes.json') != proof['labels_sha256'] or sha(Path(provenance)/'provenance.npz') != proof['mapping_sha256']:
            raise ValueError('archive/provenance identity mismatch')
        if any(self.graph.meta[k] != self.meta[k] for k in ('capacity','vocabulary','width','layers','heads','mode','ticks_per_token')) or self.graph.initial.keys() != self.lowered.initial.keys():
            raise ValueError('structured graph ABI mismatch')
        for key, value in self.graph.initial.items():
            np.testing.assert_array_equal(value, self.lowered.initial[key])
        self.p = self.lowered.packed
        self.origin = self.prov.wire_node[self.p['ow']]
        last = {n['base']:i for i,n in enumerate(self.prov.nodes)}
        self.boundaries = {i for i,n in enumerate(self.prov.nodes) if last[n['base']] == i}
        # Diverse real boundaries; fixed point sampling is disclosed in the UI.
        preferred = ['actor.control', 'skill.add', 'skill.projection', 'attn.qkv', 'attn.rope_q',
            'attn.v', 'attn.mask', 'attn.softmax', 'attn.mix', 'attn.quant', 'ffn.codes', 'ffn.cube',
            'unembed', 'state.x', 'state.logits', 'actor.latch']
        chosen = [int(np.searchsorted(self.p['ow'], TARGET))]
        for component in preferred:
            candidates = [i for i,n in enumerate(self.prov.nodes) if i in self.boundaries and n['component']==component]
            for node in reversed(candidates):
                rows = np.flatnonzero((self.origin == node) & (self.prov.wire_elem[self.p['ow']] >= 0))
                if len(rows):
                    chosen.append(int(rows[0])); break
        self.rows = list(dict.fromkeys(chosen))[:detail_limit]
        self.selection = [self.describe_gate(row, plain) for row in self.rows]
        self.wires = sorted({w for gate in self.selection for w in [gate['wire'], *[e['wire'] for s in ('left','gate') for e in gate[s]]]})
        if len(self.wires)>self.native.maximum:
            raise ValueError('detail exceeds native capture budget')
        self.native.capture_wires = self.wires
        self.wire_index = {w:i for i,w in enumerate(self.wires)}
        self.identity = dict(archive_sha256=sha(archive), program_sha256=proof['program_sha256'],
            provenance_sha256=proof['mapping_sha256'], labels_sha256=proof['labels_sha256'],
            native_manifest_sha256=sha(Path(native)/'manifest.json'), native_library_sha256=sha(Path(native)/'program.so'),
            plain_manifest_sha256=sha(Path(plain)/'manifest.json'),
            graph_files={p.name:sha(p) for p in sorted(Path(graph).iterdir()) if p.is_file()},
            tool_files={name:sha(Path(__file__).with_name(name)) for name in ('computation_viewer.py','native_value_capture.py','reglu_lens.py')},
            source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip())

    def describe_gate(self, row, plain):
        p = self.p; wire = int(p['ow'][row]); node = int(self.prov.wire_node[wire])
        result = dict(row=row,wire=wire,node=node,element=int(self.prov.wire_elem[wire]),**self.prov.nodes[node])
        for side, name in [('l','left'),('g','gate')]:
            start, stop = map(int,p[side+'p'][row:row+2])
            result[name] = [dict(wire=int(p[side+'i'][j]),sign=-1 if int(p[side+'c_sign'][j//8])>>(j%8)&1 else 1) for j in range(start,stop)]
        m = self.plain.manifest
        executed = self.native.directory
        path = executed/'src'/f'gates_{row//m["chunk_gates"]:05d}.c'
        lines = path.read_text().splitlines()
        pattern = re.compile(r'(?:arithmetic_\d+\(v,'+str(wire)+r'(?:,|\)))|(?:&v\['+str(wire)+r'\])')
        hits = [i for i,line in enumerate(lines) if pattern.search(line)]
        if len(hits)!=1: raise ValueError('native source assignment identity')
        i = hits[0]; start=i
        if 'mul_overflow' in lines[i]:
            while start>0 and lines[start]!='l=0;': start-=1
        result['source'] = dict(file=str(path.relative_to(executed)),line=i+1,sha256=sha(path),
            lines=[dict(line=j+1,text=lines[j]) for j in range(max(start,i-24),i+1)],
            truncated=i-start>24)
        helper = re.search(r'(arithmetic_\d+)\(',lines[i])
        if helper:
            hpath=executed/'src/arithmetic.c'; hs=hpath.read_text().splitlines()
            a=next(j for j,line in enumerate(hs) if line.startswith('int '+helper[1]+'(')); b=next(j for j in range(a,len(hs)) if hs[j]=='return 0;}')
            result['source']['helper']=dict(file='src/arithmetic.c',sha256=sha(hpath),lines=[dict(line=j+1,text=hs[j]) for j in range(a,b+1)])
        src=Path(__file__).with_name('recurrent_actor.py');sl=src.read_text().splitlines();line=result['line']
        result['structured_source']=dict(file='tfs/recurrent_actor.py',sha256=sha(src),line=line,text=sl[line-1])
        result['boundary']=node in self.boundaries
        return result

    def fresh(self): return self.lowered.fresh()

    def __call__(self, state):
        self.tick += 1
        active = self.variant=='intervention' and self.tick==TARGET_TICK
        flat = self.lowered.flat(state)
        if hasattr(self, "state_sink"): self.state_sink.append(flat.copy())
        vals = {**self.graph.constants, **{'s:'+k:v for k,v in state.items()}}
        for node in self.graph.nodes:
            value = OPS[node['op']](*(vals[k] for k in node['inputs']), **node['attrs'])
            if active and node['name']==TARGET_NODE:
                value=value.copy();value.flat[TARGET_ELEMENT]=0
            vals[node['name']]=value
        structured = np.concatenate([np.asarray(vals[self.graph.outputs[k]],np.int64).ravel() for k in self.lowered.layout] +
            [np.asarray(vals[self.graph.observers[k]],np.int64).ravel() for k in self.lowered.observer_layout])
        bank = self.lowered.evaluate(flat, [(TARGET,0)] if active else ())
        lowered = bank[self.p['yw']]
        self.native.configure('attn.mix' if active else (),mode='close' if active else 'natural',window=(TARGET,TARGET+1) if active else None)
        raw = self.native.step(flat)
        native = np.frombuffer(raw,np.int64)
        np.testing.assert_array_equal(structured,native,err_msg=f'structured/native tick{self.tick}')
        np.testing.assert_array_equal(lowered,native,err_msg=f'lowered/native tick{self.tick}')
        if self.variant=='baseline':
            np.testing.assert_array_equal(native,np.frombuffer(self.plain.step(flat),np.int64))
        captured = np.asarray(self.native.captured_values,np.int64)
        np.testing.assert_array_equal(captured,bank[self.wires])
        details=[]
        for gate in self.selection:
            wire=gate['wire']; item=dict(wire=wire,lowered=str(int(bank[wire])),native=str(int(captured[self.wire_index[wire]])))
            if gate['boundary'] and gate['element']>=0:
                bv=flat_parts(vals[gate['base']]); e=gate['element']
                if e>=len(bv):raise ValueError('structured element mapping')
                item['structured']=str(int(bv[e]))
                base_node=self.graph.nodes[int(gate['base'][1:])]
                item['structured_inputs']=[dict(name=k,shape=[list(np.shape(a)) for a in (vals[k] if isinstance(vals[k],tuple) else (vals[k],))],values=strings(flat_parts(vals[k])[:8]),total=int(len(flat_parts(vals[k])))) for k in base_node['inputs']]
                if int(bv[e]) != int(bank[wire]):raise ValueError(f'internal boundary mismatch {gate["name"]} tick{self.tick}')
            for side in ('left','gate'):
                operands=[dict(**edge,value=str(int(captured[self.wire_index[edge['wire']]]))) for edge in gate[side]]
                item[side]=dict(sum=str(sum(e['sign']*int(e['value']) for e in operands)),operands=operands)
            item['natural_open']=int(item['gate']['sum'])>0
            item['selected_open']=False if active and wire==TARGET else item['natural_open']
            details.append(item)
        context={k:int(state[k][0]) for k in ('phase','at','ctx_owner','ctx_address','ctx_token')}
        state_digest=hashlib.sha256(native.astype('<i8').tobytes()).hexdigest()
        tick=dict(tick=self.tick,context=context,active_intervention=active,output_sha256=state_digest,
            parity=dict(structured_lowered_native=True,raw_scalars=len(native),internal_scalars=len(self.wires),plain_native=self.variant=='baseline'),
            state={k:strings(native[v['start']:v['stop']]) for k,v in self.lowered.layout.items() if k in ('ctx_token','ctx_owner','ctx_address','phase','fault','logits')},
            details=details)
        self.trace.append(tick)
        def unpack(layout):return {k:native[v['start']:v['stop']].astype(v['dtype']).reshape(v['shape']) for k,v in layout.items()}
        return unpack(self.lowered.layout),unpack(self.lowered.observer_layout)

    def run(self, variant, case):
        self.tick=0;self.variant=variant;self.trace=[]
        if hasattr(self, 'state_sink'): self.state_sink=[]
        run=Run(self);run.run(D.prompt(case))
        result=dict(case=case,answer=[token_name(x) for x in run.public_answer()],halted=bool(run.regs['halt']),fault=int(run.state['fault'][0]),
            ticks=run.ticks,records=run.records,skill_events=run.events,
            actors=[dict(owner=o,tokens=[token_name(t) for t,w in zip(run.tokens,run.owners) if w==o]) for o in sorted(set(run.owners))])
        return result,self.trace


def build(args):
    out=Path(args.out)
    if (out/'manifest.json').exists():raise FileExistsError('choose a fresh trace output directory')
    engine=Engine(args.graph,args.archive,args.native,args.plain,args.provenance)
    cases=[['delegate',11,15,1]]
    catalogue=[]
    for i,n in enumerate(engine.prov.nodes):
        catalogue.append(dict(id=i,**n,gates=int(np.count_nonzero(engine.origin==i)),captured_wires=[g['wire'] for g in engine.selection if g['node']==i]))
    write(out/'catalogue.json',dict(nodes=catalogue,selection=engine.selection))
    summaries={}; ticks={};start=time.monotonic()
    if args.states: engine.state_sink=[]
    for variant in ('baseline','intervention'):
        result,trace=engine.run(variant,cases[0]); summaries[variant]=result;ticks[variant]=trace
        if args.states:
            Path(args.states).mkdir(parents=True,exist_ok=True)
            np.save(Path(args.states)/(variant+'.npy'),np.asarray(engine.state_sink,np.int64))
        for tick in trace:write(out/variant/f'{tick["tick"]:04d}.json',tick)
        print(variant,result['ticks'],result['answer'],flush=True)
    b,i=ticks['baseline'],ticks['intervention']
    first=next((a['tick'] for a,z in zip(b,i) if a['output_sha256']!=z['output_sha256']),None)
    first_behavior=next((a['at'] for a,z in zip(summaries['baseline']['records'],summaries['intervention']['records']) if any(a[k]!=z[k] for k in ('token','owner','forced'))),None)
    manifest=dict(format=FORMAT,mode='verified precomputed replay',identity=engine.identity,
        case=cases[0],summaries=summaries,first_divergence_tick=first,first_behavior_divergence_at=first_behavior,
        intervention=dict(tick=TARGET_TICK,structured_node=TARGET_NODE,element=TARGET_ELEMENT,wire=TARGET,
            operation='Zero head 3 attention weighted-value contribution at global key position 8, during root-question BOS at block 1.',
            semantics='Structured tensor element zero; lowered output wire zero; native source predicate closure. No values copied between backends.'),
        timeline=[dict(tick=a['tick'],context=a['context'],equal_across_variants=a['output_sha256']==z['output_sha256'],active_intervention=z['active_intervention']) for a,z in zip(b,i)],
        coverage=dict(gates=len(engine.p['ow']),nodes=len(catalogue),captured_gates=len(engine.selection),captured_wires=len(engine.wires),
            raw_scalars_per_tick=engine.native.ny,verified_ticks=sum(x['ticks'] for x in summaries.values()),
            note='Full state and observer parity on every tick. Internal values are a bounded selection, not an exhaustive recording. Catalogue labels are source provenance; learned semantics require experiments.'),
        propagation=dict(decision_tick=54,book_margin={v:str(int(ticks[v][53]['state']['logits'][D.BOOK_B])-int(ticks[v][53]['state']['logits'][D.BOOK_A])) for v in ticks}),
        seconds=time.monotonic()-start)
    manifest['files']={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*.json'))}
    write(out/'manifest.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('graph','archive','native','plain','provenance','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--states',help='Optional private live-mode input state cache; never served as static files')
    a=p.parse_args();m=build(a);print(json.dumps(m['coverage']))

if __name__=='__main__': main()
