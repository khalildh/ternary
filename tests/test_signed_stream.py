"""Physical stream fixtures only: no native admission, model or WAN proof."""
from dataclasses import replace
import hashlib
import socket
import ssl
import threading

from cryptography.hazmat.primitives import serialization as S
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from tfs import signed_bytes as F
from tfs.external_io_bridge import MechanicalRequest
from tfs.signed_stream import PreboundSignedStream
from tfs.msg_rt import make_cert, cert_key


class ScriptedStream:
    def __init__(self, data=b"", *, write_limit=7, read_limit=5, fail_write=None, fail_read=None):
        self.data, self.written = data, b""
        self.write_limit, self.read_limit = write_limit, read_limit
        self.fail_write, self.fail_read = fail_write, fail_read
        self.writes, self.reads, self.timeouts, self.closes = 0, 0, [], 0

    def settimeout(self, value):
        self.timeouts.append(value)

    def send(self, data):
        self.writes += 1
        if self.fail_write is not None and self.writes == self.fail_write:
            raise TimeoutError("fixture write timeout; hidden progress unknown")
        count = min(self.write_limit,len(data))
        self.written += data[:count]
        return count

    def recv(self, count):
        self.reads += 1
        if self.fail_read is not None and self.reads == self.fail_read:
            raise TimeoutError("fixture read timeout")
        data, self.data = self.data[:min(count,self.read_limit)], self.data[min(count,self.read_limit):]
        return data

    def close(self):
        self.closes += 1


@pytest.fixture
def context():
    a = Ed25519PrivateKey.from_private_bytes(bytes([1])*32)
    b = Ed25519PrivateKey.from_private_bytes(bytes([2])*32)
    profile = F.Profile(101,7,9,hashlib.sha256(b"unassigned stream fixture schema").hexdigest())
    return a,b,profile


def driver(stream,context,*,reverse=False,**changes):
    a,b,p = context
    if reverse:
        a,b = b,a
    options = dict(profile=p,local_private_key=a,peer_public_key=b.public_key(),target_descriptor=10,
                   peer_descriptor=20,send_service_id=100,recv_service_id=101,max_body_bytes=1024,
                   tick_nanoseconds=1000000,relative_tick=lambda:100)
    options.update(changes)
    return PreboundSignedStream(stream,**options)


def request(mode="send",**changes):
    fields = dict(target_descriptor=10,peer_descriptor=20,source_owner=3,actor_id=2,actor_epoch=1,
                  payload=b"opaque",reply_byte_limit=1024,transport_byte_budget=2048,deadline_tick=2100,
                  dispatch_tick=100,service_id=100,wire_protocol_id=101,wire_protocol_version=7,payload_codec_id=9)
    if mode == "recv":
        fields.update(service_id=101,payload=b"")
    fields.update(changes)
    return MechanicalRequest(**fields)


class ShortSocket:
    """Real socketpair syscalls with deliberately short frame progress."""
    def __init__(self,sock):
        self.socket = sock
        self.writes,self.reads = 0,0

    def settimeout(self,value):
        self.socket.settimeout(value)

    def send(self,data):
        self.writes += 1
        return self.socket.send(data[:7])

    def recv(self,count):
        self.reads += 1
        return self.socket.recv(min(count,5))

    def close(self):
        self.socket.close()


def test_real_local_stream_opaque_roundtrip_and_explicit_duplicate(context):
    a,b = socket.socketpair()
    left,right = ShortSocket(a),ShortSocket(b)
    sender,receiver = driver(left,context),driver(right,context,reverse=True)
    body = b'\x00\xff<|act_spawn|>{"ttl":"never parsed"}\x00'
    try:
        for _ in range(2):
            sent = sender.send(request(payload=body,transport_byte_budget=len(body)+F.OVERHEAD))
            got = receiver.receive(request("recv",reply_byte_limit=len(body),transport_byte_budget=len(body)+F.OVERHEAD))
            assert sent.status == got.status == "OK"
            assert got.payload == body and sent.payload == b""
            assert sent.confirmed_bytes == got.confirmed_bytes == len(body)+F.OVERHEAD
            assert sent.byte_count_exact and got.byte_count_exact
            assert not sent.handle_tainted and not got.handle_tainted
        assert left.writes > 2 and right.reads > 2
        # Both receives are explicit. Duplicate suppression/admission is the
        # compiled ledger's future responsibility, never this framing layer's.
    finally:
        sender.close()
        receiver.close()


def test_already_authenticated_loopback_tls_handle_exchanges_opaque_signed_bytes(context,tmp_path):
    """TLS bootstrap is a host fixture outside the driver, not compiled policy."""
    a,b,_ = context
    certs,keys = [],[]
    for index,key in enumerate((a,b)):
        cert = tmp_path / f"peer{index}.pem"
        cert.write_text(ssl.DER_cert_to_PEM_cert(make_cert(key,f"fixture-{index}")))
        private = tmp_path / f"key{index}.pem"
        private.write_bytes(key.private_bytes(S.Encoding.PEM,S.PrivateFormat.PKCS8,S.NoEncryption()))
        certs.append(cert)
        keys.append(private)
    client_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_context.check_hostname = False  # exact prebound key below, not DNS names
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.verify_mode = ssl.CERT_REQUIRED
    for index,ctx in enumerate((client_context,server_context)):
        ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(certs[index],keys[index])
        ctx.load_verify_locations(cafile=certs[1-index])
        ctx.set_alpn_protocols(["tern-unbound-stream-fixture/1"])
    listener = socket.socket()
    listener.bind(("127.0.0.1",0))
    listener.listen(1)
    listener.settimeout(2)
    client_raw = socket.create_connection(listener.getsockname(),timeout=2)
    server_raw,_ = listener.accept()
    listener.close()
    server_raw.settimeout(2)
    client = client_context.wrap_socket(client_raw,do_handshake_on_connect=False)
    server = server_context.wrap_socket(server_raw,server_side=True,do_handshake_on_connect=False)
    errors = []
    def server_handshake():
        try:
            server.do_handshake()
        except Exception as error:
            errors.append(error)
    thread = threading.Thread(target=server_handshake)
    thread.start()
    try:
        client.do_handshake()
        thread.join(timeout=3)
        assert not thread.is_alive() and not errors
        for handle,peer_key in ((client,b.public_key()),(server,a.public_key())):
            assert handle.version() == "TLSv1.3"
            assert handle.selected_alpn_protocol() == "tern-unbound-stream-fixture/1"
            assert cert_key(handle.getpeercert(binary_form=True)) == peer_key.public_bytes(S.Encoding.Raw,S.PublicFormat.Raw)
        caller,callee = driver(client,context),driver(server,context,reverse=True)
        for sending,receiving,body in ((caller,callee,b'\x00\xff{"task":"opaque"}'),
                                     (callee,caller,b'<|act_answer|> literal response\x00')):
            sent = sending.send(request(payload=body))
            got = receiving.receive(request("recv"))
            assert sent.status == got.status == "OK" and got.payload == body
            assert sent.confirmed_bytes == got.confirmed_bytes == len(body)+F.OVERHEAD
            assert sent.byte_count_exact and got.byte_count_exact
    finally:
        client.close()
        server.close()
        thread.join(timeout=3)


@pytest.mark.parametrize("changes,status", [
    ({"target_descriptor":11},"DENIED"),({"peer_descriptor":21},"DENIED"),
    ({"service_id":101},"DENIED"),({"wire_protocol_id":102},"DENIED"),
    ({"wire_protocol_version":8},"DENIED"),({"payload_codec_id":10},"DENIED"),
    ({"payload":b"x"*1025},"OVER_LIMIT"),({"transport_byte_budget":193},"OVER_LIMIT"),
    ({"deadline_tick":100},"TIMEOUT"),({"deadline_tick":True},"DENIED"),
    ({"dispatch_tick":101},"DENIED")])
def test_mismatch_or_budget_never_touches_the_bound_handle(context,changes,status):
    stream = ScriptedStream()
    d = driver(stream,context)
    result = d.send(request(**changes))
    assert result.status == status and not result.payload and result.confirmed_bytes == 0
    assert result.byte_count_exact and not result.handle_tainted
    assert stream.writes == stream.reads == 0 and stream.timeouts == [] and not stream.closes


def test_short_write_failure_keeps_uncertain_accounting_and_requires_explicit_close(context):
    stream = ScriptedStream(write_limit=3,fail_write=2)
    d = driver(stream,context)
    failed = d.send(request())
    assert failed.status == "TIMEOUT" and failed.confirmed_bytes == 3
    assert failed.handle_tainted and not failed.byte_count_exact and not failed.payload
    assert d.send(request()).status == d.receive(request("recv")).status == "TAINTED"
    assert stream.writes == 2 and stream.reads == 0 and stream.closes == 0
    assert d.close().status == "CLOSED" and stream.closes == 1
    assert d.send(request()).status == "CLOSED"
    assert d.close().status == "CLOSED" and stream.closes == 1


@pytest.mark.parametrize("malformation", ["signature","profile","recipient","length","body-limit","truncated"])
def test_invalid_or_partial_frame_never_exposes_body(context,malformation):
    a,b,p = context
    body = b"control-looking bytes remain opaque"
    frame = F.encode(body,profile=p,sender_private_key=a,recipient_public_key=b.public_key())
    limit = 1024
    if malformation == "signature":
        frame = frame[:-1]+bytes([frame[-1]^1])
    elif malformation == "profile":
        frame = F.encode(body,profile=replace(p,protocol_id=102),sender_private_key=a,recipient_public_key=b.public_key())
    elif malformation == "recipient":
        frame = F.encode(body,profile=p,sender_private_key=a,recipient_public_key=a.public_key())
    elif malformation == "length":
        values = list(F.HEADER.unpack(frame[:F.HEADER.size]))
        values[6] = 2**32-1
        frame = F.HEADER.pack(*values)+frame[F.HEADER.size:]
    elif malformation == "body-limit":
        limit = len(body)-1
    else:
        frame = frame[:130]
    stream = ScriptedStream(frame)
    d = driver(stream,context,reverse=True)
    result = d.receive(request("recv",reply_byte_limit=limit))
    assert result.status in ("INVALID_FRAME","IO_ERROR") and result.payload == b""
    assert result.handle_tainted
    assert result.confirmed_bytes == (len(frame) if malformation in ("signature","truncated") else F.HEADER.size)
    assert d.receive(request("recv")).status == "TAINTED" and not stream.closes
    d.close()


def test_receive_budget_includes_wrapper_and_stops_before_overbudget_body(context):
    a,b,p = context
    body = b"x"*100
    frame = F.encode(body,profile=p,sender_private_key=a,recipient_public_key=b.public_key())
    stream = ScriptedStream(frame)
    d = driver(stream,context,reverse=True)
    refused = d.receive(request("recv",transport_byte_budget=187))
    assert refused.status == "OVER_LIMIT" and refused.confirmed_bytes == 0 and not refused.handle_tainted
    got = d.receive(request("recv",transport_byte_budget=188))
    assert got.status == "OVER_LIMIT" and got.confirmed_bytes == F.HEADER.size and got.handle_tainted
    assert stream.data == frame[F.HEADER.size:] and not got.payload


def test_one_receive_consumes_exactly_one_frame_even_when_concatenated(context):
    a,b,p = context
    frame = F.encode(b"x",profile=p,sender_private_key=a,recipient_public_key=b.public_key())
    stream = ScriptedStream(frame+frame)
    d = driver(stream,context,reverse=True)
    for remaining in (frame,b""):
        result = d.receive(request("recv"))
        assert result.status == "OK" and result.payload == b"x"
        assert stream.data == remaining and result.confirmed_bytes == len(frame)


def test_short_io_cannot_reset_a_stalled_run_clocks_first_deadline(context):
    class Time:
        now = 0
    clock = Time()
    class Slow(ScriptedStream):
        def send(self,data):
            clock.now += .4
            return super().send(data)
    stream = Slow(write_limit=1)
    d = driver(stream,context,tick_nanoseconds=10**9,monotonic=lambda:clock.now)
    result = d.send(request(deadline_tick=101))
    assert result.status == "TIMEOUT" and result.confirmed_bytes == 3 and result.handle_tainted
    assert stream.writes == 3
    assert stream.timeouts == pytest.approx([1,.6,.2])


def test_busy_driver_does_not_queue_or_change_the_stream(context):
    stream = ScriptedStream()
    d = driver(stream,context)
    d._lock.acquire()
    try:
        assert d.send(request()).status == d.close().status == "BUSY"
    finally:
        d._lock.release()
    assert not stream.timeouts and not stream.closes and stream.writes == stream.reads == 0


def test_raw_intent_cells_cannot_enter_physical_driver(context):
    stream = ScriptedStream()
    with pytest.raises(TypeError,match="never raw intent"):
        driver(stream,context).send([0]*32)
    assert not stream.timeouts
