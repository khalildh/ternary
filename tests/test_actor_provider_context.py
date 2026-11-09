"""CPU-only exact trit-graph fixture. No model, GPU, or serving authority."""
import os
import copy
import hashlib
import socket
import struct
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_external import INTENT as I, RESULT as R, manifest


@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    directory=tmp_path_factory.mktemp('provider_context')
    names=('context','validator','system','ledger','binding','grant','application_select','application_project','application_correlate')
    for name in names:(directory/name).mkdir()
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_provider_fixture_export.tern'),str(directory),'application'],
        cwd=ROOT,env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
    return {name:WireGraph(directory/name) for name in names},np.load(directory/'config.npy'),directory


class Replay:
    """Queues fixture events through the actual compiled actor and call ledgers."""
    def __init__(self,graphs,nonce=None):
        self.graphs,cfg=graphs[:2]
        _,a,_,_,slots,_,_,n,pn,ns,ls=map(int,cfg)
        self.a,self.n,self.pn,self.ns,self.ls,self.slots=a,n,pn,ns,ls,slots
        self.tail=n+35+a+slots
        self.state=np.zeros(n,np.int64);self.core=np.zeros(ns,np.int64);self.logical=np.zeros(ls,np.int64)
        self.nonce=[11,22,33,4294967295] if nonce is None else list(nonce)
        self.core_event([0,0,0,1,0])
        self.call([0,0,1,0,0,0,1,0,-1,0])
        self.core_event([2,0,0,1,0])
        self.core_event([7,0,0,0,0]);self.call([2,0,1,8,0,0,1,1,-1,0])
        self.core_event([7,1,0,0,0]);self.call([2,1,1,8,0,0,1,1,-1,0])
        assert self.core[0]==2 and self.core[8]==self.core[8+21]==6 and self.logical[1]==2
        self.step(0, intent=self.intent(0),tick=1)

    def core_event(self,command):
        self.core=self.graphs['system'].step(np.r_[self.core,command,[1,self.logical[1],1,0]])[:self.ns]

    def call(self,command):
        self.logical=self.graphs['ledger'].step(np.r_[self.logical,command])[:self.ls]

    def intent(self,actor=0,*,service=1,budget=220,deadline=10):
        record=np.zeros(32,np.int64)
        values=dict(version=1,valid=1,request_id=1,actor_id=actor,actor_epoch=1,capability=8,operation=0,
                    ticket=actor+1,service_id=service,peer_descriptor=actor+1,target_descriptor=(actor+1)*11,
                    payload_space=0,payload_byte_offset=actor*64,payload_byte_length=0 if service else 5,
                    source_role=5,source_owner=actor,reply_space=1,reply_byte_limit=32,wait_mode=1,
                    deadline_tick=deadline,transport_byte_budget=budget,wire_protocol_version=1)
        values.update({f'run_nonce{i}':value for i,value in enumerate(self.nonce)})
        for k,v in values.items():record[I[k]]=v
        return record

    @staticmethod
    def result(intent,*,length=4,tick=3,status=1,flags=0):
        record=np.zeros(24,np.int64)
        for key in manifest()['correlation']:record[R[key]]=intent[I[key]]
        for key,value in dict(version=1,valid=1,transport_status=status,payload_space=1,
            payload_byte_offset=int(intent[I['actor_id']])*64,payload_byte_length=length,received_tick=tick,
            io_descriptor=int(intent[I['target_descriptor']]),flags=flags).items():record[R[key]]=value
        return record

    @staticmethod
    def scope(intent):
        return intent[[3,4,7,5,6,2]]

    def step(self,event,*,intent=None,result=None,scope=None,tick=2,count=None):
        if intent is None:intent=np.r_[1,np.zeros(31,np.int64)]
        if result is None:result=np.r_[1,np.zeros(23,np.int64)]
        if scope is None:scope=np.zeros(6,np.int64)
        if count is None:count=int(intent[13] if event==1 else result[11])
        fields=np.r_[intent,result,tick,[128,128,0,0,0,0,0,0]]
        verdict=self.graphs['validator'].step(fields)
        x=np.r_[self.state,fields,verdict[:2],event,scope,count,self.core,self.logical]
        y=self.graphs['context'].step(x)
        self.state=y[:self.n].copy()
        return dict(intent=y[self.n:self.n+32],accepted=y[self.n+32],notify=y[self.n+33:self.n+35],
            cancel=y[self.n+35:self.n+37],error=y[self.tail-2],copy=y[self.tail:self.tail+3],
            view=y[self.tail+3:self.tail+34],close=y[self.tail+34:])


def test_bound_two_subjects_export_and_consume_separate_protected_spans(graphs):
    r=Replay(graphs)
    first=r.step(1,intent=r.intent(0))['intent'];second=r.step(1,intent=r.intent(1))['intent']
    assert first[2]==1 and second[2]==2 and r.state[r.pn:r.pn+3].tolist()==[440,220,220]
    before=r.state.copy()
    assert not r.step(2,result=r.result(first),tick=3)['accepted']
    np.testing.assert_array_equal(r.state,before)
    for actual in (first,second):
        exported=r.step(7,scope=r.scope(actual))['intent']
        np.testing.assert_array_equal(exported,actual)
        assert r.step(7,scope=r.scope(actual))['intent'][1]==0
    assert r.state[r.pn:r.pn+3].tolist()==[440,220,220], 'export charged a second physical reservation'
    wrong=r.result(first);wrong[R['payload_byte_offset']]=64
    assert r.step(2,result=wrong,tick=3)['copy'].tolist()==[0,0,0]
    wrong=r.result(first);wrong[R['run_nonce0']]+=1
    assert r.step(2,result=wrong,tick=3)['accepted']==0
    assert r.step(2,result=r.result(second),tick=3,count=3)['accepted']==0
    reply=r.step(2,result=r.result(second),tick=3)
    assert reply['accepted']==1 and reply['notify'].tolist()==[0,1] and reply['copy'].tolist()==[1,64,4]
    assert r.step(2,result=r.result(second),tick=3)['accepted']==0
    stale=r.scope(second).copy();stale[4]=1
    assert r.step(6,scope=stale,tick=3)['view'][0]==0
    assert r.step(6,scope=r.scope(second),tick=2)['view'][0]==0
    view=r.step(6,scope=r.scope(second),tick=3)['view']
    np.testing.assert_array_equal(view[1:7],r.scope(second));np.testing.assert_array_equal(view[7:],r.result(second))
    r.step(5,scope=r.scope(second),tick=3)
    assert r.step(6,scope=r.scope(second),tick=3)['view'][0]==0 and r.state[7]==1
    assert r.core[8]==r.core[29]==6 and r.logical[1]==2


@pytest.mark.parametrize('key,value',[('capability',1),('operation',1),('actor_epoch',2),('ticket',2),
                                      ('peer_descriptor',2),('target_descriptor',22),('wire_protocol_id',1),
                                      ('source_owner',1),('payload_byte_offset',1),('wait_mode',0),('retry_limit',1)])
def test_unauthorized_or_unbound_issue_is_nonmutating(graphs,key,value):
    r=Replay(graphs);before=r.state.copy();intent=r.intent();intent[I[key]]=value
    assert r.step(1,intent=intent)['intent'][1]==0
    np.testing.assert_array_equal(r.state,before)


def test_same_capability_cannot_borrow_another_actors_complete_peer_handle_pair(graphs):
    r=Replay(graphs);before=r.state.copy();intent=r.intent(0)
    intent[I['peer_descriptor']]=2;intent[I['target_descriptor']]=22
    assert r.step(1,intent=intent)['intent'][1]==0
    np.testing.assert_array_equal(r.state,before)


def test_ledger_closure_revokes_export_and_result_then_cancels_once(graphs):
    r=Replay(graphs);admitted=r.step(1,intent=r.intent())['intent'];scope=r.scope(admitted)
    assert r.step(4,scope=scope)['cancel'].tolist()==[0,0], 'live call cannot be transport-cancelled'
    r.call([4,0,1,0,0,4,1,0,-1,0])
    assert r.step(7,scope=scope)['intent'][1]==0
    assert r.step(2,result=r.result(admitted),tick=3)['accepted']==0
    out=r.step(4,scope=scope,tick=3)
    assert out['cancel'].tolist()==[0,0] and out['close'].tolist()==[-1,-1] and not out['notify'].any()
    assert r.state[7]==3, 'unexported request cancelled without a physical close'
    assert not r.step(4,scope=scope,tick=3)['cancel'].any()
    assert r.step(6,scope=scope,tick=3)['view'][0]==0
    r.step(5,scope=scope,tick=3)
    assert not r.state[7:65].any() and r.state[r.pn]==220


def test_cancel_after_export_emits_exact_one_shot_physical_close(graphs):
    r=Replay(graphs);admitted=r.step(1,intent=r.intent())['intent'];scope=r.scope(admitted)
    assert r.step(7,scope=scope)['intent'][1]==1
    r.call([4,0,1,0,0,4,1,0,-1,0])
    out=r.step(4,scope=scope,tick=3)
    assert out['cancel'].tolist()==[1,0] and out['close'].tolist()==[11,-1] and not out['notify'].any()
    out=r.step(4,scope=scope,tick=3)
    assert not out['cancel'].any() and out['close'].tolist()==[-1,-1]
    assert r.step(2,result=r.result(admitted),tick=3)['accepted']==0


def test_handoff_tick_is_a_lower_bound_and_unexported_expiry_does_not_taint(graphs):
    r=Replay(graphs);one=r.step(1,intent=r.intent(0))['intent'];two=r.step(1,intent=r.intent(1))['intent']
    assert r.step(7,scope=r.scope(one),tick=5)['intent'][1]==1
    assert r.step(2,result=r.result(one,tick=4),tick=5)['accepted']==0
    assert r.step(2,result=r.result(one,tick=5),tick=5)['accepted']==1
    expired=r.step(3,tick=11)
    assert expired['notify'].tolist()==[0,1] and expired['close'].tolist()==[-1,-1]
    view=r.step(6,scope=r.scope(two),tick=11)['view'][7:]
    assert view[[R[k] for k in ('transport_status','payload_byte_offset','flags','io_descriptor')]].tolist()==[3,64,0,22]
    r.step(5,scope=r.scope(two),tick=11)
    assert r.step(1,intent=r.intent(1,deadline=20),tick=11)['intent'][1]==1


def test_taint_and_inclusive_timeout_never_reuse_the_handle_or_another_slice(graphs):
    r=Replay(graphs);one=r.step(1,intent=r.intent(0))['intent'];two=r.step(1,intent=r.intent(1))['intent']
    for admitted in (one,two):assert r.step(7,scope=r.scope(admitted))['intent'][1]==1
    bad=r.result(one,length=0,status=2,flags=2)
    rejected=r.step(2,result=bad,tick=3)
    assert rejected['accepted']==0 and rejected['close'].tolist()==[11,-1] and not rejected['notify'].any()
    assert r.step(2,result=r.result(one),tick=3)['accepted']==0
    assert not r.step(3,tick=10)['notify'].any()
    expired=r.step(3,tick=11)
    assert expired['notify'].tolist()==[1,1] and expired['close'].tolist()==[-1,22]
    view=r.step(6,scope=r.scope(two),tick=11)['view'][7:]
    assert view[[R[k] for k in ('transport_status','payload_byte_offset','payload_byte_length','flags','io_descriptor')]].tolist()==[3,64,0,3,22]
    r.step(5,scope=r.scope(two),tick=11)
    assert r.step(1,intent=r.intent(1,deadline=20),tick=11)['intent'][1]==0
    assert r.state[r.pn:r.pn+3].tolist()==[440,220,220]


def test_full_reservation_is_never_refunded_at_ticket_or_run_scope(graphs):
    r=Replay(graphs)
    for request in (1,2):
        i=r.step(1,intent=r.intent(0,budget=280),tick=request+1)['intent']
        assert i[2]==request
        assert r.step(7,scope=r.scope(i),tick=request+1)['intent'][1]==1
        assert r.step(2,result=r.result(i,length=0,tick=request+1,status=2),tick=request+1)['accepted']==1
        r.step(5,scope=r.scope(i),tick=request+1)
    assert r.state[r.pn:r.pn+3].tolist()==[560,560,0]
    assert r.step(1,intent=r.intent(0,budget=188),tick=3)['intent'][1]==0
    other=r.step(1,intent=r.intent(1,budget=280),tick=3)['intent']
    assert other[2]==3
    assert r.step(7,scope=r.scope(other),tick=3)['intent'][1]==1
    assert r.step(2,result=r.result(other,length=0,tick=3,status=2),tick=3)['accepted']==1
    r.step(5,scope=r.scope(other),tick=3)
    assert r.step(1,intent=r.intent(1,budget=188),tick=3)['intent'][1]==0
    assert r.state[r.pn:r.pn+3].tolist()==[840,560,280]


class FixtureEndpoint:
    """Two-peer local harness only. The real Tern port is separately defined.

    This evaluates exported trit operands on CPU, uses the old fixture-only
    named-copy bridge source, and follows a supplied physical phase tape.
    """
    def __init__(self,graphs,actor,stream,key,peer_key,*,normalized=None,body_schema=b'stage2 opaque raw fixture bytes v1'):
        from tfs import native_capability as NC, signed_bytes as F
        from tfs.actor_external import signed_result_profile
        from tfs.actor_signed_provider import SignedProviderBoundary
        from tfs.external_io_bridge import CallbackFixtureSource,ExternalIOBridge
        from tfs.signed_stream import PreboundSignedStream

        self.graph=Replay(graphs,nonce=[31+actor,42,53,64]);self.actor=actor;self.tick=2
        self.rx=bytearray(128);self.raw=None;self.payload=b'';self.quarantine=b'';self.export=None;self.delivery=None
        self.events=[]
        self.frame_profile=F.Profile(0,1,0,hashlib.sha256(body_schema).hexdigest())
        self.driver=PreboundSignedStream(stream,profile=self.frame_profile,local_private_key=key,peer_public_key=peer_key,
            target_descriptor=11*(actor+1),peer_descriptor=actor+1,send_service_id=0,recv_service_id=1,
            max_body_bytes=32,tick_nanoseconds=100000000,relative_tick=self.relative_tick)
        self.provider=SignedProviderBoundary(self.driver,expected_binding_sha256=NC.digest(self.driver.binding),
            result_profile_sha256=signed_result_profile()['sha256'],receipt_key=key)
        schema=ROOT/'docs/actor_external_abi_v1.json'
        from tfs.native import file_sha256
        def graph_pin(name):
            if normalized is not None:return file_sha256(normalized/(name+'.npy'))
            return NC.digest({p.name:file_sha256(p) for p in sorted((graphs[2]/name).glob('*.npy'))})
        validator_pin=graph_pin('validator')
        source=CallbackFixtureSource(self.take, intent_fields=I,validator_sha256=validator_pin)
        bootstrap=dict(version=2,fixture_only=True,external_abi_sha256=NC.EXTERNAL_ACTOR_TARGET_ABI,
            ingress_validator_sha256=validator_pin,
            provider_graph_sha256=graph_pin('context'),
            services=[dict(service_id=i,mechanical_name=verb,wire_protocol_id=0,wire_protocol_version=1,
                           payload_codec_id=0,max_payload_bytes=32,max_reply_bytes=32)
                      for i,verb in enumerate(('SIGNED_SEND','SIGNED_RECV'))])
        self.bridge=ExternalIOBridge(schema,bootstrap,expected_bootstrap_sha256=NC.digest(bootstrap),
            source=source,arena=self,sink=self,callbacks=self.provider.callbacks())

    def relative_tick(self):return self.tick

    def phase(self,service,payload=b''):
        assert self.export is None
        intent=self.graph.intent(self.actor,service=service,budget=220)
        intent[13]=len(payload)
        issued=self.graph.step(1,intent=intent,tick=self.tick,count=len(payload))['intent']
        if not issued[1]:return None
        exported=self.graph.step(7,scope=self.graph.scope(issued),tick=self.tick)['intent']
        np.testing.assert_array_equal(exported,issued)
        self.raw=exported.copy();self.payload=payload
        self.export={key:int(exported[at]) for key,at in I.items()}
        bridge=self.bridge.step()
        assert self.bridge.step() is None
        return bridge,self.provider.sign_receipt(bridge)

    def take(self):
        frame=self.export;self.export=None
        return frame

    def read_admitted(self,fields,admission):
        assert len(admission)==64 and fields=={key:int(self.raw[at]) for key,at in I.items()}
        assert fields['payload_byte_offset']==self.actor*64
        return self.payload

    def write_reply(self,space,limit,body,owner,admission):
        assert space==1 and len(body)<=limit and owner==self.actor and len(admission)==64
        self.quarantine=body
        return dict(space=space,byte_offset=owner*64,byte_length=len(body))

    def submit_result(self,result,receipt):
        before=self.graph.core.copy()
        raw=np.array([result[key] for key in R],np.int64)
        outcome=self.graph.step(2,result=raw,tick=self.tick,count=len(self.quarantine))
        self.events.append(outcome)
        assert outcome['accepted']==1
        _,offset,count=map(int,outcome['copy'])
        assert offset==self.actor*64 and count==len(self.quarantine)
        self.rx[offset:offset+count]=self.quarantine
        scope=self.graph.scope(self.raw)
        view=self.graph.step(6,scope=scope,tick=self.tick)['view']
        assert view[0]==1
        np.testing.assert_array_equal(view[7:],raw)
        self.delivery=bytes(self.rx[offset:offset+count])
        self.graph.step(5,scope=scope,tick=self.tick)
        assert not self.graph.step(6,scope=scope,tick=self.tick)['view'][0]
        np.testing.assert_array_equal(self.graph.core,before)
        assert not receipt['actor_woken'] and not receipt['compiled_actor_correlation']


def test_two_prebound_peers_signed_opaque_roundtrip_preserves_distinct_request_and_ticket(graphs):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from tfs.actor_signed_provider import verify_receipt

    ka,kb=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
    left,right=socket.socketpair()
    try:
        a=FixtureEndpoint(graphs,0,left,ka,kb.public_key());b=FixtureEndpoint(graphs,1,right,kb,ka.public_key())
        body=b'\x00<|act_end|>\xff'
        a1=a.phase(0,body);b1=b.phase(1)
        assert b.delivery==body
        b2=b.phase(0,b.delivery);a2=a.phase(1)
        assert a.delivery==body and not any(a.rx[64:]) and not any(b.rx[:64])
        for peer,key,rows in ((a,ka,[a1,a2]),(b,kb,[b1,b2])):
            assert [row[0]['intent']['request_id'] for row in rows]==[1,2]
            assert {row[0]['intent']['ticket'] for row in rows}=={peer.actor+1}
            assert peer.graph.state[peer.graph.pn]==440
            for bridge,receipt in rows:
                observation=verify_receipt(receipt,bridge,trusted_key=key.public_key(),expected_binding_sha256=peer.provider.binding_sha256)
                assert observation['confirmed_bytes']==188+len(body) and observation['byte_count_exact']
                assert observation['identity']['run_nonce0']==31+peer.actor
                changed=copy.deepcopy(receipt);changed['observation']['identity']['ticket']+=1
                with pytest.raises(ValueError,match='verification failed'):
                    verify_receipt(changed,bridge,trusted_key=key.public_key(),expected_binding_sha256=peer.provider.binding_sha256)
        stale=a.graph.result(b.raw,tick=2)
        assert not a.graph.step(2,result=stale,tick=2)['accepted']
    finally:
        left.close();right.close()


@pytest.mark.parametrize('failure,flags,confirmed',[('wrong-peer-key',1,124),('forged-signature',1,203),('short-stream',3,7)])
def test_failed_signed_peer_quarantines_handle_and_never_publishes_bytes(graphs,failure,flags,confirmed):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from tfs import signed_bytes as F
    from tfs.actor_signed_provider import verify_receipt

    ka,kb=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
    left,right=socket.socketpair()
    try:
        peer=FixtureEndpoint(graphs,1,right,kb,ka.public_key())
        signer=Ed25519PrivateKey.generate() if failure=='wrong-peer-key' else ka
        frame=F.encode(b'never published',profile=peer.frame_profile,sender_private_key=signer,recipient_public_key=kb.public_key())
        if failure=='forged-signature':frame=frame[:-1]+bytes([frame[-1]^1])
        left.sendall(frame[:7] if failure=='short-stream' else frame);left.shutdown(socket.SHUT_WR)
        bridge,receipt=peer.phase(1)
        observation=verify_receipt(receipt,bridge,trusted_key=kb.public_key(),expected_binding_sha256=peer.provider.binding_sha256)
        assert observation['confirmed_bytes']==confirmed and observation['byte_count_exact']==(flags==1)
        assert bridge['result']['flags']==flags and bridge['result']['transport_status']==2
        assert peer.events[-1]['close'].tolist()==[22,-1] and not any(peer.rx) and peer.delivery==b''
        assert peer.driver.tainted and not peer.driver.closed  # no hidden close or recovery
        assert peer.phase(1) is None and peer.graph.state[peer.graph.pn]==220
    finally:
        left.close();right.close()


def test_tern_cpu_device_port_waits_for_signed_result_before_protected_copy(graphs,tmp_path):
    """Actual Tern bindings in the CPU kernel simulator, with a local signed peer."""
    import select
    import signal
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from tfs import signed_bytes as F
    from tfs.actor_artifact import normalize
    from tfs.actor_ref import Config
    from tfs.actor_signed_provider import verify_receipt
    from tfs.actor_stage1 import export_control

    _,cfg,wire=graphs
    artifacts=tmp_path/'artifacts';artifacts.mkdir();(artifacts/'calls').mkdir()
    for name in ('context','validator'):normalize(wire/name,artifacts/(name+'.npy'))
    for name in ('ledger','binding','grant'):normalize(wire/name,artifacts/'calls'/(name+'.npy'))
    np.save(artifacts/'config.npy',cfg)
    np.save(artifacts/'calls/config.npy',np.array([1,18,4,2,27],np.int64))
    export_control(artifacts/'actors',Config(actors=2,inbox=2,context=128,work=256,calls=4,quantum=8,turns=128),
                   1000,np.arange(256,dtype=np.int64))
    case=tmp_path/'private';case.mkdir()
    # Supply a proposal, never an old admitted copy. The Tern child compiles
    # its own live authority before the host sees an exported request ID.
    fixture=Replay(graphs,nonce=[32,42,53,64])
    np.save(case/'nonce.npy',np.array(fixture.nonce,np.int64))
    np.save(case/'plans.npy',fixture.intent(1)[None,:])
    np.save(case/'0.tx.npy',np.empty(0,np.int8))
    environment={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples'),
                 'TERN_GPU_LOG':'0','TERN_METAL_LOG':'0','TERN_THREADS':'2'}
    command=[sys.executable,'-m','tern',str(ROOT/'examples/actor_provider_fixture_run.tern'),str(artifacts),str(case)]
    process=subprocess.Popen(command,cwd=ROOT,env=environment,text=True,stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    left,right=socket.socketpair()
    try:
        assert select.select([process.stdout],[],[],18)[0], 'Tern component fixture stalled before export'
        line=process.stdout.readline().strip()
        assert line=='ADMITTED 0', (line,process.stderr.read() if process.poll() is not None else '')
        raw=np.load(case/'0.admitted.npy');assert raw[1]==1 and raw[2]==1 and raw[3]==1
        assert not (case/'0.accepted.npy').exists()
        ka,kb=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()

        class Port(FixtureEndpoint):
            def submit_result(self,result,receipt):
                # Stage raw cells + quarantined bytes only; Tern owns both the
                # acceptance and every write to its protected result arena.
                np.save(case/'0.result.npy',np.array([result[key] for key in R],np.int64))
                np.save(case/'0.quarantine.npy',np.frombuffer(self.quarantine,np.int8))

        peer=Port(graphs,1,right,kb,ka.public_key(),normalized=artifacts)
        peer.raw=raw;peer.export={key:int(raw[at]) for key,at in I.items()}
        body=b'\x80\x00<|act_end|>'
        left.sendall(F.encode(body,profile=peer.frame_profile,sender_private_key=ka,recipient_public_key=kb.public_key()))
        bridge=peer.bridge.step();signed=peer.provider.sign_receipt(bridge)
        verify_receipt(signed,bridge,trusted_key=kb.public_key(),expected_binding_sha256=peer.provider.binding_sha256)
        process.stdin.write('result 0\n');process.stdin.flush()
        stdout,stderr=process.communicate(timeout=18)
        assert process.returncode==0 and 'COMPLETION 0' in stdout,stdout+stderr
        assert np.load(case/'0.accepted.npy').tolist()==[1]
        assert np.load(case/'0.notify.npy').tolist()==[0,1]
        assert np.load(case/'0.protected.npy').tobytes()==body
        assert np.load(case/'0.witness.npy').tolist()==[1,1,2,8,0,1]
        rx=np.load(case/'0.rx.npy');assert not rx[:64].any() and rx[64:64+len(body)].tobytes()==body
    finally:
        left.close();right.close()
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGKILL);process.communicate(timeout=3)


def test_application_projection_requires_original_live_scope_and_valid_body(graphs):
    replay = Replay(graphs)
    chosen = replay.step(1, intent=replay.intent(1))['intent']
    scope = replay.scope(chosen)
    replay.step(7, scope=scope)
    result = replay.result(chosen, length=25)
    assert replay.step(2, result=result, tick=3)['accepted']
    select = lambda: replay.graphs['application_select'].step(
        np.r_[replay.state[:replay.pn], replay.core, replay.logical])
    selected = select()
    assert selected[:8].tolist() == [1, *scope, 1]
    assert selected[8] == 0

    body_header = struct.pack('<5I', int(scope[2]), *replay.nonce)
    def project(body, witness=scope, metadata=result, header=body_header):
        encoded = header + body
        raw = np.zeros(64, np.int64)
        raw[:len(encoded)] = np.frombuffer(encoded, np.uint8)
        return replay.graphs['application_project'].step(
            np.r_[selected[:8], witness, metadata, len(encoded), raw, replay.core, replay.logical])

    correlate = replay.graphs['application_correlate']
    def ingress(header):
        return correlate.step(np.r_[1, scope[2], replay.nonce, 25, np.frombuffer(header, np.uint8)])[0]
    assert ingress(body_header) == 1
    stale_ticket = struct.pack('<5I', 1, *replay.nonce)
    stale_run = struct.pack('<5I', int(scope[2]), 99, *replay.nonce[1:])
    for stale in (stale_ticket, stale_run):
        assert ingress(stale) == 0
        assert project(b'2,5,9', header=stale)[0] == 0

    for field in range(6):
        wrong = scope.copy()
        wrong[field] += 1
        assert project(b'2,5,9', witness=wrong)[0] == 0
    for field in (2, 3, 4, 5, 8, 9, 10, 11, 20, 21, 22):
        wrong = result.copy()
        wrong[field] += 1
        assert project(b'2,5,9', metadata=wrong)[0] == 0
    for body in (b'2,,99', b'02,59', b'1,29,', b'2,5\x00x'):
        malformed = project(body)
        assert malformed[0:3].tolist() == [1, 0, 64]
        assert malformed[3:8].tolist() == [8, 1, 0, 0, 134]
        assert malformed[17] == 2 and not malformed[18:].any()
    for code in (2, 3):
        failed = result.copy()
        failed[6] = code
        failed[11] = 0
        transport = project(b'', metadata=failed, header=b'')
        assert transport[3:8].tolist() == [8, 1, 0, 0, 133] and transport[17] == 2
    good = project(b'2,5,9')
    assert good[:8].tolist() == [1, 5, 64, 8, 1, 320, 5, 0]
    assert good[8:18].tolist() == [3, 1, 1, 8, 0, 5, 1, 0, 2, 1]
    assert good[18:23].tolist() == list(b'2,5,9')
    before = replay.core.copy()
    replay.step(5, scope=scope, tick=3)
    np.testing.assert_array_equal(replay.core, before)
    assert select()[0] == 0
    replay.call(good[8:18])
    replay.core_event(good[3:8])
    assert replay.core[8] == 6 and replay.core[29] == 1 and replay.logical[14] == 2
    assert project(b'2,5,9')[0] == 0


def test_application_selector_revokes_closed_pending_request(graphs):
    replay = Replay(graphs)
    chosen = replay.step(1, intent=replay.intent(1))['intent']
    scope = replay.scope(chosen)
    replay.step(7, scope=scope)
    replay.call([4, 1, 1, 0, 0, 4, 1, 0, -1, 0])
    row = replay.graphs['application_select'].step(
        np.r_[replay.state[:replay.pn], replay.core, replay.logical])
    assert row[0] == 0 and row[8:].tolist() == [1, *scope]
    cancelled = replay.step(4, scope=row[9:15], tick=3)
    assert cancelled['cancel'].tolist() == [1, 0] and cancelled['close'].tolist() == [22, -1]
    replay.step(5, scope=scope, tick=3)
    assert not replay.step(2, result=replay.result(chosen), tick=3)['accepted']
    assert replay.core[29] == 6


def test_signed_sort_to_49_resumes_original_actor_on_cpu(graphs, tmp_path):
    """Scripted same-host control with signed I/O, compiled resume, and compiled tool weights."""
    import json
    import select
    import signal
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from tfs import act_rt, signed_bytes as F
    from tfs.actor_artifact import normalize
    from tfs.actor_ref import Config
    from tfs.actor_signed_provider import verify_receipt
    from tfs.actor_stage1 import export_control

    _, cfg, wire = graphs
    artifacts = tmp_path / 'artifacts'
    artifacts.mkdir()
    (artifacts / 'calls').mkdir()
    for name in ('context', 'validator', 'application_select', 'application_project', 'application_correlate'):
        normalize(wire / name, artifacts / f'{name}.npy')
    for name in ('ledger', 'binding', 'grant'):
        normalize(wire / name, artifacts / 'calls' / f'{name}.npy')
    np.save(artifacts / 'config.npy', cfg)
    np.save(artifacts / 'application_config.npy', np.load(wire / 'application_config.npy'))
    np.save(artifacts / 'calls/config.npy', np.array([1, 18, 4, 2, 27], np.int64))
    export_control(artifacts / 'actors',
                   Config(actors=2, inbox=2, context=128, work=256, calls=4, quantum=8, turns=128),
                   1000, np.arange(256, dtype=np.int64), provider_capable=True)
    sort = act_rt.Registry([act_rt.sort_net_tool(tmp_path / 'sort')])
    calc = act_rt.Registry([act_rt.calc_net_tool(tmp_path / 'calc')])

    case = tmp_path / 'private'
    case.mkdir()
    proposer = Replay(graphs, nonce=[32, 42, 53, 64])
    np.save(case / 'nonce.npy', np.array(proposer.nonce, np.int64))
    header = struct.pack('<5I', 2, *proposer.nonce)
    request = header + b'9,2,5'
    send = proposer.intent(1, service=0)
    send[I['payload_byte_length']] = len(request)
    np.save(case / 'plans.npy', np.stack([send, proposer.intent(1)]))
    np.save(case / '0.tx.npy', np.frombuffer(request, np.int8))
    np.save(case / '1.tx.npy', np.empty(0, np.int8))
    environment = {**os.environ, 'TERN_NO_GPU': '1', 'TERN_DEVICE': 'cpu',
                   'TERN_PATH': str(ROOT / 'examples'), 'TERN_THREADS': '2'}
    command = [sys.executable, '-m', 'tern', str(ROOT / 'examples/actor_provider_fixture_run.tern'),
               str(artifacts), str(case), 'application']
    process = subprocess.Popen(command, cwd=ROOT, env=environment, bufsize=0,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    left, right = socket.socketpair()
    left.settimeout(4)
    try:
        local, remote = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()

        class Port(FixtureEndpoint):
            def submit_result(self, result, receipt):
                np.save(case / f'{phase}.result.npy', np.array([result[key] for key in R], np.int64))
                np.save(case / f'{phase}.quarantine.npy', np.frombuffer(self.quarantine, np.int8))

        port = Port(graphs, 1, right, local, remote.public_key(), normalized=artifacts,
                    body_schema=b'actor provider decimal list reply v1')
        reply = None
        for phase in range(2):
            assert select.select([process.stdout], [], [], 15)[0], 'pending native fixture stopped responding'
            line = process.stdout.readline().decode().strip()
            assert line == f'ADMITTED {phase}', (line, process.stderr.read().decode() if process.poll() is not None else '')
            port.raw = np.load(case / f'{phase}.admitted.npy')
            assert port.raw[[2, 3, 4, 7, 8]].tolist() == [phase + 1, 1, 1, 2, phase]
            port.export = {key: int(port.raw[at]) for key, at in I.items()}
            port.payload = np.load(case / f'{phase}.exported.npy').tobytes()
            port.tick = 3 + 3 * phase
            if phase == 1:
                assert reply is not None
                left.sendall(F.encode(reply, profile=port.frame_profile, sender_private_key=remote,
                                      recipient_public_key=local.public_key()))
            receipt = port.bridge.step()
            signed = port.provider.sign_receipt(receipt)
            verify_receipt(signed, receipt, trusted_key=local.public_key(),
                           expected_binding_sha256=port.provider.binding_sha256)
            if phase == 0:
                frame = left.makefile('rb').read(F.OVERHEAD + len(port.payload))
                body = F.decode(frame, profile=port.frame_profile, sender_public_key=local.public_key(),
                                recipient_public_key=remote.public_key())
                ok, value, _ = sort.call('sort', json.dumps({'op': 'sort', 'items': body[20:].decode('ascii')}))
                assert ok and body[:20] == header
                reply = body[:20] + value.encode('ascii')
            process.stdin.write(f'result {phase}\n'.encode())
            process.stdin.flush()
            if phase == 0:
                assert select.select([process.stdout], [], [], 15)[0]
                assert process.stdout.readline().strip() == b'COMPLETION 0'
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0 and b'COMPLETION 1' in stdout, stdout + stderr
        assert np.load(case / '0.state.npy')[[1, 5, 8, 29]].tolist() == [-1, 0, 6, 6]
        assert np.load(case / '1.state.npy')[[1, 5, 8, 29]].tolist() == [1, 0, 6, 1]
        projected = np.load(case / 'projected.npy')
        assert not projected[:64].any() and projected[64:69].tolist() == list(b'2,5,9')
        framed = np.load(case / 'framed.npy').tolist()
        assert framed[0] == 1010 and framed[-1] == 1009
        first, second, _ = map(int, bytes(framed[1:-1]).split(b','))
        ok, subtotal, _ = calc.call('calc', json.dumps({'a': first, 'op': 'add', 'b': second}))
        assert ok
        ok, answer, _ = calc.call('calc', json.dumps({'a': int(subtotal), 'op': 'mul', 'b': 7}))
        assert ok and answer == '49'
    finally:
        left.close()
        right.close()
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=3)
