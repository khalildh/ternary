"""CPU fixture proof driven by actual force arbitration; supplied MODEL actions.

No model, GPU, sockets or messages. Reference specifications check the emitted
values but never select a forced token. The deterministic fixture supplies byte
responses through the compiled protected RunContext before virtual-page commit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from tfs import dns, dns_fuzz, fetch2, fetch3, find
from tfs.native import file_sha256
from tfs.native_verify import Circuit
from tfs.session2 import layouts
from experiments.provider_fixture.cpu_session import Session
from experiments.provider_fixture.cpu_physical import Physical


def run(source,package,output):
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('CPU proof requires explicit GPU prohibition')
    source,package,output=map(Path,(source,package,output));output.mkdir(parents=True,exist_ok=False)
    lite=layouts(json.loads((source/'weights/tools.json').read_text()))
    d,h,f=lite.get('dns').lay,lite.get('fetch3').lay,lite.get('find').lay
    address=bytes([93,184,216,34]);body=b'amber fox'
    http=b'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body
    def response(query):return dns_fuzz.answer(query,[('fixture.test',1,1,60,address)])
    specs={'dns':dns.Spec(d,['http://fixture.test'],lambda q:(response(q),dns.EOF)),
           'fetch3':fetch3.Spec(h,['http://fixture.test'],lambda *_:(http,fetch2.EOF)),
           'find':find.Spec(f,lite.get('find').decl['groups'])}
    session=Session(package,output/'cpu_work');physical=Physical(package,session)
    capmeta=json.loads((package/'capture/manifest.json').read_text())
    capture=Circuit(package/'capture/capture.npy',expected_sha256=capmeta['artifact_sha256'])
    capstate=np.zeros(capmeta['state_cells'],np.int64);exchanges=[];checks={kind:0 for kind in specs}
    start=time.monotonic()

    def install(kind,payload):
        protocol=dns if kind=='dns' else fetch2
        meta=json.loads((source/'projectors'/f'{kind}.json').read_text())
        graph=Circuit(source/'projectors'/f'{kind}.npy',expected_sha256=meta['sha256'])
        # Same byte-window kernel contract independently verified against Tern.
        rows=np.array([[0,pos,*window] for pos,window in protocol.tape_entries([*payload,protocol.EOF])],np.int64)
        projected=graph.evaluate(rows)
        stream=session.stream(session.meta['components'].index(kind))
        for slot,values in enumerate(projected):
            for mapping in meta['head_map']:
                desc=np.array([mapping['head'],slot,mapping['key_offset'],mapping['value_offset'],int(slot==0)],np.int64)
                stream.page_commit(desc,values)
        return dict(kind=kind,rows=len(rows),projector_sha256=meta['sha256'],pages=stream.page_counts().tolist())

    def feed(token,role=0):
        nonlocal capstate
        before=session.state.copy();positions={i:s.position for i,s in session.streams.items()}
        session.feed(token,role)
        for kind,spec in specs.items():
            i=session.meta['components'].index(kind)
            stream=session.streams.get(i)
            if stream is not None and stream.position>positions.get(i,0):
                expected=spec.feed(token)
                fields=np.array(stream.outputs(),np.int64)
                actual=int((fields[:session.nb]>0)@(1<<np.arange(session.nb))) if fields[session.nb] else None
                if actual!=expected:raise AssertionError(f'{kind} position{stream.position-1}: {actual} != {expected}')
                checks[kind]+=1
        row=session.trace[-1]
        inp=np.r_[capstate,[1,token,role,row['owner'],before[2],session.actor,session.epoch,session.force,session.next,0,0]]
        result=capture.evaluate([inp])[0]
        if result[-1]:raise ValueError('compiled request capture failed')
        capstate=result[:-1].copy()
        if capstate[4]:
            kind=int(capstate[4]);request=bytes(map(int,capstate[8:8+capstate[1]]))
            payload=response(request) if kind==1 else http
            protected=physical.exchange(capstate,request,payload)
            pages=[install(k,protected) for k in (('dns',) if kind==1 else ('fetch2','fetch3'))]
            np.save(output/f'payload{len(exchanges)}.npy',np.frombuffer(protected,np.int8))
            exchanges.append(dict(kind='dns' if kind==1 else 'http',request=list(request),
                payload_sha256=hashlib.sha256(protected).hexdigest(),payload_bytes=len(protected),
                ticket=int(capstate[5]),actor=int(capstate[6]),epoch=int(capstate[7]),pages=pages))
            delivered=np.r_[capstate,[2,0,1,7,capstate[5],session.actor,session.epoch,session.force,session.next,1,capstate[5]]]
            capstate=capture.evaluate([delivered])[0][:-1].copy()
            if capstate[4]:raise ValueError('protected delivery did not release matching capture')

    def drain():
        while session.force:
            if len(session.trace)>=950:raise ValueError('bounded fixture event limit')
            feed(session.next,1)

    try:
        feed(0)
        physical.core_event([7,session.actor,0,0,0])
        for token in d.call('http://fixture.test/'):feed(token)
        drain()
        assert session.trace[-1]['token']==h.PCE and session.event[3:6].tolist()==[7,1,0]
        physical.finish(capstate,h.PCE,1)
        assert session.ledger[1]==1 and session.ledger[3:9].tolist()==[1,0,1,7,0,2]
        assert capstate[3]==1 and capstate[-4:].tolist()==list(address)
        # Query a non-delimiter from the independently checked compact page.
        # This is a supplied-action transport proof, not model-selected policy.
        compact=specs['fetch3'].blocks[-1][1]
        begin=compact.index(h.PCT)+1
        keyword=next(t for t in compact[begin:] if h.textish(t) and t not in f.delims)
        for token in f.call([keyword]):feed(token)
        drain()
        assert session.trace[-1]['token']==f.DONE
        assert session.ledger[1]==2 and session.ledger[9:15].tolist()==[2,0,1,13,0,2]
        assert session.state[0]==-1 and not session.force
        assert len(exchanges)==2 and {e['ticket'] for e in exchanges}=={1}
        result=dict(format='native-provider-fixture-proof-v1',passed=True,model_present=False,gpu_executed=False,
            network_requests=0,source_plan_sha256=file_sha256(source/'plan.json'),
            session_sha256=file_sha256(package/'session/manifest.json'),
            physical_sha256=file_sha256(package/'physical/manifest.json'),
            calls_sha256=file_sha256(package/'calls/manifest.json'),
            events=len(session.trace),forced=sum(r['role']==1 for r in session.trace),
            logical_calls=2,physical_requests=4,checked_component_positions=checks,
            component_positions={session.meta['components'][i]:s.position for i,s in session.streams.items()},
            selected_ipv4=list(address),exchanges=exchanges,find_keyword=keyword,
            actor_woke_only_after_native_page_terminal=True,elapsed_seconds=time.monotonic()-start,
            scope='supplied MODEL calls, actual compiled graph/router/mask/ledger/protected fixture response path; not learned policy or real network')
        (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        (output/'trace.json').write_text(json.dumps(session.trace)+'\n')
        (output/'physical_events.json').write_text(json.dumps(physical.events)+'\n')
        np.save(output/'ledger.npy',session.ledger);np.save(output/'capture.npy',capstate)
        session.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','package','output'):p.add_argument(key)
    a=p.parse_args();print(json.dumps(run(a.source,a.package,a.output)),flush=True)
