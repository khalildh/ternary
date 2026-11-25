"""Expanded outbound bodies must not widen the admitted reply or byte budget."""
from dataclasses import replace
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from tfs import signed_bytes as F
from tfs.native_numeric_service import PROFILE
from tfs.external_io_bridge import MechanicalRequest
from tfs.signed_stream import PreboundSignedStream


class Stream:
    def __init__(self,data=b''):self.data=data;self.written=b''
    def settimeout(self,value):pass
    def send(self,data):self.written+=data;return len(data)
    def recv(self,n):data=self.data[:n];self.data=self.data[n:];return data
    def close(self):pass


def fixture(body=b'',incoming=b''):
    a=Ed25519PrivateKey.from_private_bytes(bytes([1])*32);b=Ed25519PrivateKey.from_private_bytes(bytes([2])*32)
    stream=Stream(F.encode(incoming,profile=PROFILE,sender_private_key=b,recipient_public_key=a.public_key()))
    driver=PreboundSignedStream(stream,profile=PROFILE,local_private_key=a,peer_public_key=b.public_key(),
        target_descriptor=11,peer_descriptor=1,send_service_id=0,recv_service_id=1,max_body_bytes=256,
        tick_nanoseconds=10**9,relative_tick=lambda:2)
    request=MechanicalRequest(target_descriptor=11,peer_descriptor=1,source_owner=0,actor_id=0,actor_epoch=1,
        payload=body,reply_byte_limit=64,transport_byte_budget=512,deadline_tick=258,dispatch_tick=2,
        service_id=0,wire_protocol_id=1,wire_protocol_version=1,payload_codec_id=1)
    return stream,driver,request


@pytest.mark.parametrize('size',[56,68,80,256])
def test_outbound_expansion_is_bounded(size):
    stream,driver,request=fixture(b'x'*size)
    assert driver.send(request).status=='OK' and len(stream.written)==size+F.OVERHEAD


def test_outbound_limit_and_transport_budget_are_both_enforced():
    stream,driver,request=fixture(b'x'*257)
    assert driver.send(request).status=='OVER_LIMIT' and not stream.written
    assert driver.send(replace(request,payload=b'x'*80,transport_byte_budget=80+F.OVERHEAD-1)).status=='OVER_LIMIT'
    assert not stream.written


@pytest.mark.parametrize('size,status',[(64,'OK'),(65,'INVALID_FRAME')])
def test_receive_keeps_admitted_64_byte_cap(size,status):
    stream,driver,request=fixture(incoming=b'x'*size)
    result=driver.receive(replace(request,service_id=1,payload=b''))
    assert result.status==status
    assert result.payload==(b'x'*64 if size==64 else b'')
