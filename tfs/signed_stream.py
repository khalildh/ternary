"""Unregistered physical signed-frame driver for an already-bound stream.

No connection, TLS handshake, discovery, key lookup, body parser, actor control,
retry or callback registration. Fixture use is not native compiled admission.
Receipt byte counts concern application stream API calls, excluding TLS/TCP
overhead. Exceptions can leave unobservable progress, reported explicitly.
"""
from dataclasses import dataclass
import threading
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from . import signed_bytes as F
from .external_io_bridge import MechanicalRequest


@dataclass(frozen=True)
class Transfer:
    status: str
    payload: bytes = b""
    confirmed_bytes: int = 0
    byte_count_exact: bool = True
    handle_tainted: bool = False


@dataclass
class _Progress:
    count: int = 0
    attempted: bool = False


class PreboundSignedStream:
    """One explicit send/receive on a single fixed, already-open stream.

    The resource owner supplies an exclusive stream and approved immutable
    profile/key/descriptor/clock bindings. Nothing here authenticates that
    bootstrap or grants a capability. This class does not map Result24 itself:
    the explicit fixture adapter verifies the handle owner's versioned mapping.
    A tainted stream remains unusable until explicit close(), with no recovery.
    """
    def __init__(self, stream, *, profile, local_private_key, peer_public_key,
                 target_descriptor, peer_descriptor, send_service_id, recv_service_id,
                 max_body_bytes, tick_nanoseconds, relative_tick, monotonic=time.monotonic):
        if not isinstance(profile, F.Profile) or not isinstance(local_private_key, Ed25519PrivateKey):
            raise TypeError("explicit profile and prebound Ed25519 keys required")
        F.key_fingerprint(peer_public_key)
        for value in (target_descriptor, peer_descriptor, send_service_id, recv_service_id):
            if type(value) is not int or not 0 <= value < 2**32:
                raise ValueError("invalid prebound descriptor/service")
        if send_service_id == recv_service_id:
            raise ValueError("physical send/receive verbs require distinct service IDs")
        if type(max_body_bytes) is not int or not 0 <= max_body_bytes <= F.MAX_BODY_BYTES:
            raise ValueError("invalid profile body bound")
        if type(tick_nanoseconds) is not int or not 0 < tick_nanoseconds <= 10**9:
            raise ValueError("explicit bounded tick unit required")
        if not callable(relative_tick) or not callable(monotonic):
            raise TypeError("explicit run clock required")
        self._stream, self._profile = stream, profile
        self._key, self._peer_key = local_private_key, peer_public_key
        self._target, self._peer = target_descriptor, peer_descriptor
        self._services = {"send":send_service_id, "recv":recv_service_id}
        self._max_body = max_body_bytes
        self._tick_ns, self._tick, self._monotonic = tick_nanoseconds, relative_tick, monotonic
        self._lock = threading.Lock()
        self.tainted, self.closed = False, False

    def _result(self, status, progress=None, *, payload=b"", exact=True, taint=False):
        self.tainted |= taint
        return Transfer(status, payload, progress.count if progress else 0, exact, self.tainted)

    @property
    def binding(self):
        """Detached static pins for an explicit owner-bound provider adapter."""
        return dict(target_descriptor=self._target, peer_descriptor=self._peer,
                    send_service_id=self._services['send'], recv_service_id=self._services['recv'],
                    wire_protocol_id=self._profile.protocol_id, wire_protocol_version=self._profile.protocol_version,
                    payload_codec_id=self._profile.payload_codec_id, body_schema_sha256=self._profile.body_schema_sha256,
                    local_key_sha256=F.key_fingerprint(self._key.public_key()).hex(),
                    peer_key_sha256=F.key_fingerprint(self._peer_key).hex(),
                    max_body_bytes=self._max_body,tick_nanoseconds=self._tick_ns)

    def _preflight(self, call, mode):
        if not isinstance(call, MechanicalRequest):
            raise TypeError("named mechanical request required, never raw intent cells")
        if self.closed:
            return "CLOSED"
        if self.tainted:
            return "TAINTED"
        if (call.target_descriptor,call.peer_descriptor,call.service_id,call.wire_protocol_id,
            call.wire_protocol_version,call.payload_codec_id) != (
                self._target,self._peer,self._services[mode],self._profile.protocol_id,
                self._profile.protocol_version,self._profile.payload_codec_id):
            return "DENIED"
        if type(call.payload) is not bytes or any(type(n) is not int or not 0 <= n < 2**32
                for n in (call.reply_byte_limit,call.transport_byte_budget)):
            return "DENIED"
        if any(type(n) is not int or not 0 <= n <= 2147483647
               for n in (call.deadline_tick,call.dispatch_tick)):
            return "DENIED"
        if mode == "send" and (len(call.payload) > self._max_body or
                               len(call.payload)+F.OVERHEAD > call.transport_byte_budget):
            return "OVER_LIMIT"
        if mode == "recv" and call.payload:
            return "DENIED"
        if mode == "recv" and call.transport_byte_budget < F.OVERHEAD:
            return "OVER_LIMIT"

    def _remaining_ticks(self, call):
        now = self._tick()
        if type(now) is not int or not call.dispatch_tick <= now <= 2147483647:
            raise ValueError("run clock changed/reset outside admitted context")
        return call.deadline_tick - now

    def _timeout(self, call, end):
        # Repeated short I/O cannot refresh either the run deadline or the first
        # operation's monotonic projection, even if a supplied run clock stalls.
        seconds = min(end-self._monotonic(), self._remaining_ticks(call)*self._tick_ns/10**9)
        if seconds <= 0:
            raise TimeoutError("admitted physical deadline elapsed")
        self._stream.settimeout(seconds)

    def _read(self, count, call, end, progress):
        parts, remaining = [], count
        while remaining:
            self._timeout(call, end)
            progress.attempted = True
            data = self._stream.recv(remaining)
            if type(data) is not bytes or len(data) > remaining:
                raise OSError("stream violated bounded read contract")
            if not data:
                raise EOFError("stream ended within signed frame")
            progress.count += len(data)
            parts.append(data)
            remaining -= len(data)
        return b"".join(parts)

    def _send(self, call, end, progress):
        frame = F.encode(call.payload, profile=self._profile, sender_private_key=self._key,
                         recipient_public_key=self._peer_key)
        while progress.count < len(frame):
            self._timeout(call, end)
            progress.attempted = True
            count = self._stream.send(frame[progress.count:])
            if type(count) is not int or not 0 <= count <= len(frame)-progress.count:
                raise OSError("stream violated bounded write contract")
            if count == 0:
                raise EOFError("stream stopped during signed frame")
            progress.count += count
        return self._result("OK", progress)

    def _receive(self, call, end, progress):
        header = self._read(F.HEADER.size, call, end, progress)
        bound = min(self._max_body,call.reply_byte_limit)
        try:
            length = F.inspect_header(header, profile=self._profile, sender_public_key=self._peer_key,
                                      recipient_public_key=self._key.public_key(), max_body_bytes=bound)
        except ValueError:
            return self._result("INVALID_FRAME", progress, taint=True)
        if length+F.OVERHEAD > call.transport_byte_budget:
            return self._result("OVER_LIMIT", progress, taint=True)
        frame = header + self._read(length+F.SIGNATURE_BYTES,call,end,progress)
        try:
            body = F.decode(frame, profile=self._profile, sender_public_key=self._peer_key,
                            recipient_public_key=self._key.public_key(),max_body_bytes=bound)
        except ValueError:
            return self._result("INVALID_FRAME", progress, taint=True)
        return self._result("OK", progress, payload=body)

    def _operate(self, call, mode):
        if not self._lock.acquire(blocking=False):
            return self._result("BUSY")  # no host scheduling/queue or concurrent timeout mutation
        progress = _Progress()
        try:
            refusal = self._preflight(call,mode)
            if refusal:
                return self._result(refusal)
            ticks = self._remaining_ticks(call)
            if ticks <= 0:
                return self._result("TIMEOUT")
            end = self._monotonic()+ticks*self._tick_ns/10**9
            return (self._send if mode=="send" else self._receive)(call,end,progress)
        except TimeoutError:
            return self._result("TIMEOUT",progress,exact=not progress.attempted,taint=progress.attempted)
        except (OSError,EOFError):
            return self._result("IO_ERROR",progress,exact=False,taint=True)
        except ValueError:
            return self._result("DENIED",progress,exact=not progress.attempted,taint=progress.attempted)
        finally:
            self._lock.release()

    def send(self, call):
        return self._operate(call,"send")

    def receive(self, call):
        return self._operate(call,"recv")

    def close(self):
        """Explicit owner/compiled-selected close only; never called on failure."""
        if not self._lock.acquire(blocking=False):
            return self._result("BUSY")
        try:
            if self.closed:
                return self._result("CLOSED")
            self.closed = True
            try:
                self._stream.close()
            except OSError:
                return self._result("IO_ERROR",exact=False,taint=True)
            return self._result("CLOSED")
        finally:
            self._lock.release()
