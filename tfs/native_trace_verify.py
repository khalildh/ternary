"""Offline exact-artifact checks for ABI2 native-policy training records.

Reference traces propose histories; exported graphs must independently agree
before publishing. This verifier does not run a model, GPU or production tools.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .flow import readers
from .native_verify import Circuit
from .native import file_sha256


class Verifier:
    def __init__(self,bundle,identity,*,calls=None,calls_identity=None,max_work_bytes=400*1024**2,telemetry=None,cpu_stream_work=None):
        self.bundle=Path(bundle)
        from .native_history import TeacherHistoryValidator
        self.history_validator=TeacherHistoryValidator(bundle,identity)
        self.meta=self.history_validator.meta
        self.identity=identity;self.max_work_bytes=max_work_bytes
        self.names=self.meta['components'];self.V=self.meta['vocabulary'];self.nb=self.meta['code_bits']
        self.widths=np.load(self.bundle/'core_widths.npy').tolist()
        self.components=(self.bundle/'component_files.txt').read_text().split()
        self.fronts=(self.bundle/'controller_files.txt').read_text().split()
        self.loaded={}
        self.telemetry=telemetry
        self.cpu_stream_work=cpu_stream_work
        self.prepared_streams={}
        self.calls=None
        if calls is not None:
            directory=Path(calls)
            if calls_identity is None or file_sha256(directory/'manifest.json')!=calls_identity:
                raise ValueError('call-profile manifest differs')
            metadata=json.loads((directory/'manifest.json').read_text())
            if metadata['session2_manifest_sha256']!=identity:raise ValueError('call ledger/runtime binding differs')
            for relative,digest in metadata['artifacts'].items():
                if file_sha256(directory/relative)!=digest:raise ValueError('call-profile dependency differs')
            graphs={name:Circuit(directory/(name+'.npy'),expected_sha256=metadata['artifacts'][name+'.npy'],
                                 max_work_bytes=max_work_bytes) for name in ('ledger','binding','grant')}
            self.calls=(metadata,graphs,calls_identity)

    def graph(self,relative,*,code_bits=0):
        if relative not in self.loaded:
            self.loaded[relative]=Circuit(self.bundle/relative,expected_sha256=self.meta['artifacts'][relative],
                                         code_bits=code_bits,max_work_bytes=self.max_work_bytes)
        graph=self.loaded[relative]
        if graph.nb!=code_bits:raise ValueError('graph readout type differs')
        return graph

    def _component(self,cap,trace):
        d=trace.d;component=d.components[cap];name=d.tools[cap].kind
        rows=trace.fs.inputs if cap==0 else trace.inputs[cap]
        expected=trace.fs.next_tokens if cap==0 else trace.nexts[cap]
        positions=trace.fs.positions if cap==0 else trace.positions[cap]
        graph=self.graph(self.components[component],code_bits=self.nb)
        # Core includes JSON grammar classes. Extra named copy bits are checked
        # below, rather than silently truncating them to the forcing prefix.
        if self.cpu_stream_work is not None and (len(rows)>1024 or graph.work_estimate(len(rows))>graph.max_work_bytes):
            from .native_cpu_stream import PreparedStream
            inputs=np.asarray(rows,np.int64)
            if not np.all(inputs[:,1:]==inputs[0,1:]):
                raise ValueError('long CPU stream requires fixed permission inputs')
            fixed=tuple(map(int,inputs[0,1:]))
            key=(graph.identity,self.nb,fixed,True,False)
            if key not in self.prepared_streams:
                self.prepared_streams[key]=PreparedStream(self.bundle/self.components[component],graph.identity,
                    self.nb,fixed,self.cpu_stream_work,all_outputs=True)
            # Only serialized weights are reused. Each reference gets fresh
            # actual-length K/V, clock, outputs, errors and virtual-page state.
            stream=self.prepared_streams[key].new_context(len(rows))
            try:
                fields=[]
                for token in inputs[:,0]:
                    stream.feed(token);fields.append(stream.outputs())
                fields=np.array(fields,np.int64)
            finally:stream.close()
        else:fields=graph.evaluate(rows)
        want=np.array([-1 if token is None else token for token in expected],np.int64)
        fire=fields[:,self.nb]
        np.testing.assert_array_equal(fire,(want>=0).astype(np.int64),err_msg=name+' fire')
        np.testing.assert_array_equal(fields[:,self.nb+1],np.zeros_like(fire) if name=='json' else self.nb*(1-fire),
                                      err_msg=name+' silence')
        code=fields[:,:self.nb]
        if np.any(code[fire==0]!=0) or np.any(np.abs(code[fire==1])!=1):
            raise ValueError(name+' noncanonical forcing code')
        decoded=(code>0)@(1<<np.arange(self.nb))
        np.testing.assert_array_equal(decoded[fire==1],want[fire==1],err_msg=name+' token')
        if name=='json':
            lay=d.tools[cap].lay
            masks=np.array([[int(allowed is not None and cls not in allowed) for cls in range(lay.NCLS)]+
                            [int(allowed is not None)] for allowed in trace.json_masks],np.int64)
            np.testing.assert_array_equal(fields[:,self.nb+2:self.widths[component]],masks,
                                          err_msg='JSON class mask')
        if name in ('fs','echo'):
            copied=np.array(trace.fs.copy_flags if name=='fs' else
                            [int(token is not None and trace._copy(cap,token)) for token in expected])
            np.testing.assert_array_equal(fields[:,self.widths[component]],copied,err_msg=name+' next-copy flag')
        # Multiple canonical bytes can map to one raw MODEL token. Retain only
        # the last physical output, exactly like the production span runner.
        raw={int(position):field for position,field in zip(positions,fields)}
        return raw,len(rows),len(rows)*fields.shape[1]

    def verify(self,trace):
        summary=trace.finish();d=trace.d;T=len(trace.ids);N=len(d.available);C=len(d.names)
        if self.names!=d.names or d.V!=self.V or d.nb!=self.nb:
            raise ValueError('reference description differs from pinned runtime')
        if self.meta['available']!=d.available:raise ValueError('reference capability allowlist differs')
        history=self.history_validator(trace)
        siblings=[i for i in range(C) if i not in d.components.values()]
        # Counting a passive sibling's history is sufficient only while its
        # outputs are provably ineligible. Active sibling masks need their own
        # independent output oracle before this verifier can certify them.
        if any(row['eligible'][i] for row in trace.rows for i in siblings):
            raise ValueError('eligible sibling output oracle is not implemented')
        fields=np.zeros((T,sum(self.widths)),np.int64)
        counts=Counter();component_cells=0;offsets=np.cumsum([0,*self.widths])
        for cap in d.tools:
            if self.telemetry:self.telemetry('before_component:'+d.tools[cap].kind)
            raw,physical,cells=self._component(cap,trace)
            if self.telemetry:self.telemetry('after_component:'+d.tools[cap].kind)
            counts[d.tools[cap].kind]=physical;component_cells+=cells
            comp=d.components[cap]
            for position,output in raw.items():
                if trace.rows[position]['eligible'][comp]:
                    fields[position,offsets[comp]:offsets[comp+1]]=output[:self.widths[comp]]
        # Check only the relevant next-target mask cells, plus all force/source
        # outputs. No vocabulary-by-position output matrix is materialized.
        targets=sorted({trace.ids[i] for i in range(1,T) if trace.mask[i]})
        selected=[0,1,*range(2+self.V,2+self.V+C+1),*[2+token for token in targets]]
        composed=self.graph('composition.npy').evaluate(fields,output_indices=selected)
        target_column={token:2+C+1+i for i,token in enumerate(targets)}
        routes=np.ones(C,np.int64)
        router_input=[];router_expected=[];commit_input=[];commit_expected=[]
        state=np.array([-1,0,-1,-1,-1],np.int64)
        force,id=0,-1
        stable=None
        supervised_checks=0
        trace.verified_admissible=np.zeros(T,np.int64)
        for i,row in enumerate(trace.rows):
            np.testing.assert_array_equal(state,row['before'],err_msg='reference state continuity')
            grant=np.zeros(N,np.int64);tickets=np.full(N,-1,np.int64)
            request=np.zeros(N,np.int64);hints=np.full(N,-1,np.int64)
            if row['request']>=0:
                cap=row['request'];grant[cap]=1;tickets[cap]=row['event'][2]
                request[cap]=1;hints[cap]=row['op_hint']
            router_input.append([*state,row['token'],row['role'],row['outer'],*grant,*tickets,
                                 *row['history_left'],*routes])
            router_expected.append([*request,*hints,row['current_owner'],row['selected'],
                                    row['current_actor_enable'],row['update'],*row['fronts'],
                                    *row['clocks'],*row['eligible'],*np.zeros(N,np.int64)])
            ctrl=composed[i];active=row['selected']
            next_token=row['expected_next'] if active>=0 else None
            expected_force=int(next_token is not None)
            expected_winner=d.components[active] if expected_force else -1
            np.testing.assert_array_equal(ctrl[[0,2+C]],[expected_force,expected_winner],err_msg='composition force/winner')
            if expected_force and ctrl[1]!=next_token:raise ValueError('composition selected the wrong token')
            expected_routes=np.ones(C,np.int64) if not expected_force else np.array(
                [int(readers(d.tools[active].kind,kind)) for kind in d.names],np.int64)
            np.testing.assert_array_equal(ctrl[2:2+C],expected_routes,err_msg='compiled force-source routes')
            commit_input.append([*state,row['update'],active,*row['event'],expected_force,expected_winner])
            commit_expected.append([*row['after'],*row['event'],row['update']])
            if row['update']:
                force,id=expected_force,int(ctrl[1]);routes=ctrl[2:2+C].copy()
                stable=ctrl
            state=np.array(row['after'],np.int64)
            if i+1<T and trace.mask[i+1]:
                if force or trace.rows[i+1]['role']!=0 or not trace.rows[i+1]['outer']:
                    raise ValueError('supervised target has forced/opaque source')
                if stable is None or stable[target_column[trace.ids[i+1]]]!=0:
                    raise ValueError('supervised target denied by actual compiled composition')
                supervised_checks+=1
                trace.verified_admissible[i+1]=1
        router=self.graph('router/route.npy').evaluate(router_input)
        if self.telemetry:self.telemetry('after_router')
        np.testing.assert_array_equal(router,router_expected,err_msg='serialized router/source isolation')
        committed=self.graph('commit.npy').evaluate(commit_input)
        np.testing.assert_array_equal(committed,commit_expected,err_msg='serialized ownership commit')
        frontend_cells=0
        for cap,rows in trace.front_rows.items():
            actual=self.graph(self.fronts[cap]).evaluate(rows)
            np.testing.assert_array_equal(actual,trace.front_expected[cap],err_msg=d.tools[cap].kind+' frontend')
            frontend_cells+=actual.size
        codec_cells=0
        for name,inputs,expected in (('span',trace.fs.span_inputs,trace.fs.span_expected),
                                     ('utf8',trace.fs.utf_inputs,trace.fs.utf_expected)):
            actual=self.graph('canonical_fs/'+name+'.npy').evaluate(inputs)
            np.testing.assert_array_equal(actual,expected,err_msg='canonical FS '+name)
            codec_cells+=actual.size
        if trace.mask[0] or supervised_checks!=sum(trace.mask):
            raise ValueError('supervised target is missing its preceding checked context')
        ledger=self.verify_calls(trace)
        if self.telemetry:self.telemetry('after_calls')
        return dict(**summary,artifact_verified=True,model_present=False,gpu_executed=False,**ledger,
                    backend='offline exact normalized int64 graphs plus independent protocol specifications',
                    bundle_manifest_sha256=self.identity,component_positions=history['component_positions'],
                    private_history_validation=history,primary_component_positions=dict(counts),
                    component_cells_checked=component_cells,frontend_cells_checked=frontend_cells,
                    canonical_codec_cells_checked=codec_cells,
                    router_cells_checked=router.size,commit_cells_checked=committed.size,
                    composition_cells_checked=composed.size,supervised_mask_checks=supervised_checks,
                    scope='native opcode/source/control/composition record; no learned invocation or GPU policy certification')

    def verify_calls(self,trace):
        if self.calls is None:return dict(call_ledger_verified=False)
        meta,graphs,identity=self.calls
        d=trace.d;N=len(d.available);K=meta['max_calls'];n=3+6*K
        if K!=d.max_calls or meta['enabled']!=d.available:raise ValueError('call limits differ from trace')
        state=np.zeros(n,np.int64)
        ins=[];binding_expected=[];ledger_ins=[];ledger_expected=[];grants=[];grant_expected=[]
        def step(phase,requests,hints,role,outer,event,resolved,owner,row=None):
            nonlocal state
            ins.append([*state,*requests,*hints,role,outer,0,1,phase,*event,resolved,owner])
            ev,cap,op,ticket=-1,-1,-1,-1
            requested=-1
            if phase==0:ev=0
            elif phase==1 and sum(requests)==1:
                cap=int(np.argmax(requests));op=int(hints[cap]);ev=1;requested=cap
            else:
                matching=[]
                for j in range(K):
                    p=3+6*j
                    if state[p+5]!=1 or state[p+1]!=0 or state[p+2]!=1:continue
                    if phase==2 and state[p+3]==owner and state[p+4]==-1 and resolved>=0:matching.append(p)
                    if phase==3 and state[p+3]==event[3] and event[4]>0:matching.append(p)
                if len(matching)==1:
                    p=matching[0];ev=6 if phase==2 else 3
                    cap=int(state[p+3]);op=resolved if ev==6 else int(state[p+4]);ticket=int(state[p])
                    if ev==3 and row is not None and ticket!=row['before'][2]:
                        raise ValueError('reference terminal does not match original native ticket')
            tail=[ev,0,1,cap,op,role,outer,1,ticket,event[4]]
            ledger_ins.append([*state,*tail]);binding_expected.append([*state,*tail,requested])
            accept=charge=0;issued=-1
            if ev==0 and state[0]==0:state=np.r_[1,0,1,np.zeros(6*K,np.int64)]
            elif ev==1:
                if role!=0 or not outer or state[1]>=K or not d.available[cap]:
                    raise ValueError('unapproved attempt cannot become a policy label')
                p=3+6*int(state[1]);issued=int(state[2]);accept=charge=1
                state[p:p+6]=[issued,0,1,cap,op,1];state[1]+=1;state[2]+=1
            elif ev in (3,6):
                p=next(3+6*j for j in range(K) if state[3+6*j]==ticket)
                if ev==6:state[p+4]=op
                else:state[p+5]=event[4]+1
            ledger_expected.append([*state,accept,issued,charge,0,*np.zeros(K,np.int64)])
            if phase==1:
                grants.append([requested,accept,issued])
                expected=np.zeros(2*N,np.int64);expected[N:]=-1
                if accept:expected[requested]=1;expected[N+requested]=issued
                grant_expected.append(expected)
        empty=[-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1]
        step(0,[0]*N,[-1]*N,0,1,empty,-1,-1)
        previous_event=empty;previous_op=-1;previous_owner=-1
        for row in trace.rows:
            requests=np.zeros(N,np.int64);hints=np.full(N,-1,np.int64)
            if row['request']>=0:requests[row['request']]=1;hints[row['request']]=row['op_hint']
            step(1,requests,hints,row['role'],row['outer'],previous_event,previous_op,previous_owner,row)
            op=row['resolved_operation']
            step(2,requests,hints,row['role'],row['outer'],row['event'],op,row['after'][0],row)
            step(3,requests,hints,row['role'],row['outer'],row['event'],op,row['after'][0],row)
            previous_event=row['event'];previous_op=op;previous_owner=row['after'][0]
        checks=0
        for name,inputs,expected in (('binding',ins,binding_expected),('ledger',ledger_ins,ledger_expected),
                                     ('grant',grants,grant_expected)):
            actual=graphs[name].evaluate(inputs)
            np.testing.assert_array_equal(actual,expected,err_msg='compiled call '+name)
            checks+=actual.size
        if state[1]!=len(trace.calls) or np.any(state[8::6][:len(trace.calls)]==1):
            raise ValueError('call ledger leaves active or mismatched accepted calls')
        return dict(call_ledger_verified=True,call_profile_sha256=identity,call_graph_cells_checked=checks)
