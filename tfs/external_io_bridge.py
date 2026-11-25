"""Mechanical byte I/O after compiled ingress; no actor/provider scheduling.

The currently supplied source is a callback contract fixture, not a native
admission implementation. A live source must copy only fields returned by
actor_external_ingress.validate and retain its compiled admission evidence.
Neither this module nor its API accepts raw Intent32/int64 arrays.
"""
from dataclasses import dataclass
import hashlib
from types import MappingProxyType

from . import native_capability as NC

_SEAL = object()
# Opaque receipt metadata only. A physical callback still dispatches solely by
# the prebound service/handle; no key here grants or selects a logical call.
PHYSICAL_RECEIPT_FIELDS=("request_id","ticket","capability","operation","run_nonce0","run_nonce1","run_nonce2","run_nonce3")


def _u32(value, *, minus_one=False):
    if type(value) is not int or not (-1 if minus_one else 0) <= value < 2 ** 32:
        raise ValueError("already copied field is not bounded uint32/-1")
    return value


def _hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("missing bridge pin")
    return value


@dataclass(frozen=True, init=False)
class AdmittedCopy:
    fields: object
    admission_sha256: str
    evidence_class: str

    def __init__(self, fields, admission, evidence_class, seal):
        if seal is not _SEAL:
            raise TypeError("admitted copies must come from the configured admission source")
        object.__setattr__(self, "fields", MappingProxyType(dict(fields)))
        object.__setattr__(self, "admission_sha256", admission)
        object.__setattr__(self, "evidence_class", evidence_class)


class CallbackFixtureSource:
    """Fixture for an eventual post-ingress native copy port; never native proof."""
    def __init__(self, callback, *, intent_fields, validator_sha256):
        self.callback, self.names = callback, frozenset(intent_fields)
        self.validator_sha256 = _hash(validator_sha256)
        self.abi_sha256 = NC.EXTERNAL_ACTOR_TARGET_ABI

    def take_admitted(self):
        fields = self.callback()
        if fields is None:
            return None
        if not isinstance(fields, dict) or set(fields) != self.names:
            raise TypeError("source requires a named post-ingress copy, never raw cells")
        for value in fields.values():
            _u32(value, minus_one=True)  # no int(), ndarray access or host narrowing
        admission = NC.digest({"fields": fields, "validator_sha256": self.validator_sha256,
                               "evidence_class": "fixture-callback"})
        return AdmittedCopy(fields, admission, "fixture-callback", _SEAL)


@dataclass(frozen=True)
class MechanicalRequest:
    target_descriptor: int
    peer_descriptor: int
    source_owner: int
    actor_id: int
    actor_epoch: int
    payload: bytes
    reply_byte_limit: int
    transport_byte_budget: int
    deadline_tick: int
    dispatch_tick: int
    service_id: int
    wire_protocol_id: int
    wire_protocol_version: int
    payload_codec_id: int
    receipt_identity: tuple = ()


@dataclass(frozen=True)
class MechanicalCompletion:
    transport_status: int
    payload: bytes = b""
    io_descriptor: int = -1
    evidence_ref: int = -1
    flags: int = 0
    transport_bytes: int = 0


class ExternalIOBridge:
    """One admitted physical operation per step, selected solely by service_id.

    arena.read_admitted(fields, admission_sha256) copies its existing byte span.
    arena.write_reply(space, limit, bytes, owner, admission_sha256) returns the
    controller-selected space and allocator's byte offset. sink.submit_result
    publishes named Result24 fields for compiled ingress/correlation; it must not
    wake an actor merely because this bridge produced a transport completion.
    """
    def __init__(self, schema_path, bootstrap, *, expected_bootstrap_sha256, source, arena, callbacks, sink):
        self.schema = NC.verify_external_abi_manifest(schema_path)
        if not isinstance(bootstrap, dict) or type(bootstrap.get("version")) is not int or bootstrap["version"] not in (1, 2) or \
                bootstrap.get("external_abi_sha256") != NC.EXTERNAL_ACTOR_TARGET_ABI:
            raise ValueError("unsupported bridge bootstrap ABI")
        if NC.digest(bootstrap) != _hash(expected_bootstrap_sha256):
            raise ValueError("bridge bootstrap differs from configured pin")
        self.bootstrap_sha256 = expected_bootstrap_sha256
        self.bootstrap_version = bootstrap["version"]
        if source.abi_sha256 != NC.EXTERNAL_ACTOR_TARGET_ABI or \
                source.validator_sha256 != _hash(bootstrap["ingress_validator_sha256"]):
            raise ValueError("admission source differs from pinned ingress")
        _hash(bootstrap["provider_graph_sha256"])
        self.provider_graph_sha256 = bootstrap["provider_graph_sha256"]
        self.ingress_validator_sha256 = bootstrap["ingress_validator_sha256"]
        if not isinstance(bootstrap.get("services"), list):
            raise ValueError("prebound services must be an explicit list")
        self.bindings = {}
        service_names = {}
        for binding in bootstrap["services"]:
            if not isinstance(binding, dict) or set(binding) != {"service_id", "mechanical_name", "wire_protocol_id",
                    "wire_protocol_version", "payload_codec_id", "max_payload_bytes", "max_reply_bytes"} or \
                    not isinstance(binding.get("mechanical_name"), str):
                raise ValueError("malformed prebound mechanical service descriptor")
            service = _u32(binding["service_id"])
            for name in ("wire_protocol_id", "wire_protocol_version", "payload_codec_id",
                         "max_payload_bytes", "max_reply_bytes"):
                _u32(binding[name])
            key = tuple(binding[name] for name in ("service_id", "wire_protocol_id", "wire_protocol_version", "payload_codec_id"))
            if self.bootstrap_version == 1 and service in service_names:
                raise ValueError("duplicate prebound service; multiple wire tuples require bootstrap v2")
            if key in self.bindings:
                raise ValueError("duplicate prebound service wire tuple")
            if service in service_names and service_names[service] != binding["mechanical_name"]:
                raise ValueError("wire profiles cannot change a service's mechanical verb")
            service_names[service] = binding["mechanical_name"]
            if max(binding["max_payload_bytes"], binding["max_reply_bytes"]) > 65536:
                raise ValueError("service byte bound exceeds external ABI")
            self.bindings[key] = MappingProxyType(dict(binding))
        for service in callbacks:
            _u32(service)
        if set(callbacks) != set(service_names):
            raise ValueError("callbacks differ from pinned service descriptors")
        self.callbacks = dict(callbacks)
        self.source, self.arena, self.sink = source, arena, sink
        self.records = []

    def step(self):
        admitted = self.source.take_admitted()
        if admitted is None:
            return None
        if not isinstance(admitted, AdmittedCopy):
            raise TypeError("bridge cannot consume raw or self-declared admitted frames")
        if self.source.validator_sha256 != self.ingress_validator_sha256 or \
                self.source.abi_sha256 != NC.EXTERNAL_ACTOR_TARGET_ABI:
            raise ValueError("admission source changed after bootstrap binding")
        intent = admitted.fields
        if set(intent) != set(self.schema["intent"]):
            raise ValueError("admitted field schema differs")
        if intent["version"] != 1 or intent["valid"] != 1 or intent["reserved"] != 0:
            raise ValueError("source did not provide an active canonical admitted intent")
        key = tuple(intent[name] for name in ("service_id", "wire_protocol_id", "wire_protocol_version", "payload_codec_id"))
        binding = self.bindings.get(key)
        if binding is None:
            raise ValueError("service protocol/version/codec tuple is not prebound")
        # operation is the logical operation; never dispatch a physical phase by it.
        payload = self.arena.read_admitted(intent, admitted.admission_sha256)
        if type(payload) is not bytes or len(payload) != intent["payload_byte_length"]:
            raise ValueError("admitted arena span copy differs")
        if len(payload) > min(binding["max_payload_bytes"], intent["transport_byte_budget"]) or \
                intent["reply_byte_limit"] > binding["max_reply_bytes"]:
            raise ValueError("admitted transport byte bound exceeded")
        dispatch_tick = self._tick()
        call = MechanicalRequest(*(intent[k] for k in ("target_descriptor", "peer_descriptor", "source_owner",
                                 "actor_id", "actor_epoch")), payload,
                                 intent["reply_byte_limit"], intent["transport_byte_budget"],
                                 self._bounded_tick(intent["deadline_tick"]), dispatch_tick,
                                 receipt_identity=tuple(intent[name] for name in PHYSICAL_RECEIPT_FIELDS),
                                 **{k: intent[k] for k in ("service_id", "wire_protocol_id",
                                                          "wire_protocol_version", "payload_codec_id")})
        completion = self.callbacks[intent["service_id"]](call)
        return self._complete(admitted, binding, payload, completion, dispatch_tick)

    def _tick(self):
        return self._bounded_tick(self.arena.relative_tick())

    def _bounded_tick(self, value):
        tick = _u32(value)
        if tick > self.schema["defaults"]["max_tick"]:
            raise ValueError("run tick exceeds bounded relative clock")
        return tick

    def _complete(self, admitted, binding, payload, completion, dispatch_tick):
        if not isinstance(completion, MechanicalCompletion):
            raise TypeError("service must return a transport completion, never an application result")
        intent = admitted.fields
        if completion.transport_status not in self.schema["transport_status"].values() or \
                type(completion.transport_status) is not int:
            raise ValueError("unknown transport-only status")
        if type(completion.payload) is not bytes or len(completion.payload) > intent["reply_byte_limit"]:
            raise ValueError("transport completion exceeds reply span")
        _u32(completion.io_descriptor, minus_one=True)
        _u32(completion.evidence_ref, minus_one=True)
        _u32(completion.flags)
        _u32(completion.transport_bytes)
        minimum_bytes = len(completion.payload)
        if completion.transport_status == self.schema["transport_status"]["OK"]:
            minimum_bytes += len(payload)
        # A failed/partial send need not have transmitted the admitted payload.
        # Its actual count still includes every returned byte and obeys budget.
        if not minimum_bytes <= completion.transport_bytes <= intent["transport_byte_budget"]:
            raise ValueError("transport byte accounting exceeds admitted budget or omits payload bytes")
        span = self.arena.write_reply(intent["reply_space"], intent["reply_byte_limit"], completion.payload,
                                      intent["source_owner"], admitted.admission_sha256)
        if not isinstance(span, dict) or set(span) != {"space", "byte_offset", "byte_length"}:
            raise TypeError("result arena must return a bounded byte span")
        for value in span.values():
            _u32(value)
        if span["space"] != intent["reply_space"] or span["byte_length"] != len(completion.payload):
            raise ValueError("result arena changed controller-selected space or byte length")
        if span["byte_offset"] + span["byte_length"] > self.schema["defaults"]["max_arena_bytes"]:
            raise ValueError("result span exceeds external ABI arena bound")
        tick = self._tick()
        result = {name: 0 for name in self.schema["result"]}
        for name in self.schema["correlation"]:
            result[name] = intent[name]
        result.update(version=1, valid=1, transport_status=completion.transport_status,
                      payload_space=span["space"], payload_byte_offset=span["byte_offset"],
                      payload_byte_length=span["byte_length"], received_tick=tick,
                      evidence_ref=completion.evidence_ref, flags=completion.flags,
                      io_descriptor=completion.io_descriptor, reserved=0)
        receipt = {"schema": "external-byte-bridge/v1", "abi_sha256": NC.EXTERNAL_ACTOR_TARGET_ABI,
                   "bootstrap_sha256": self.bootstrap_sha256, "admission_sha256": admitted.admission_sha256,
                   "bootstrap_version": self.bootstrap_version, "dispatch_tick": dispatch_tick,
                   "ingress_validator_sha256": self.source.validator_sha256,
                   "provider_graph_sha256": self.provider_graph_sha256,
                   "evidence_class": admitted.evidence_class, "intent": dict(intent), "result": result,
                   "service": dict(binding), "payload_sha256": hashlib.sha256(payload).hexdigest(),
                   "result_payload_sha256": hashlib.sha256(completion.payload).hexdigest(),
                   "transport_bytes": completion.transport_bytes, "learned_delegation": False,
                   "compiled_actor_correlation": False, "actor_woken": False}
        receipt["receipt_sha256"] = NC.digest(receipt)
        # Publishing Result24 is not compiled admission/correlation or actor wake.
        self.sink.submit_result(MappingProxyType(result), MappingProxyType(receipt))
        self.records.append(receipt)
        del self.records[:-256]
        return receipt
