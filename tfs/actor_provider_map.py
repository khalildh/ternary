"""Pinned physical-provider descriptors and bounded RunContext arena layout.

Declarations are not live bindings or capability support. Runtime bootstrap must
pin approved peer/target/handle tables and concrete provider implementations.
"""
import hashlib
import json

from .actor_external import manifest as external_manifest
from .actor_registry import catalog

VERSION = 1
SERVICE_IDS = dict(SIGNED_SEND=0, SIGNED_RECV=1, TCP_CONNECT=2, TCP_SEND=3, TCP_RECV=4, TCP_CLOSE=5,
                   UDP_OPEN=6, UDP_SEND=7, UDP_RECV=8, UDP_CLOSE=9,
                   FILE_OPEN=10, FILE_READ=11, FILE_WRITE=12, FILE_CLOSE=13)
PROTOCOL_IDS = dict(RAW=0, NATIVE_TTL_NUMERIC=1, DNS_WIRE=2, TLS_RECORD=3, HTTP_WIRE=4, MODEL_RPC=5, FILE_BYTES=6)
CODEC_IDS = dict(OPAQUE_BYTES=0, U32_LE=1, I64_LE=2, UTF8=3)
SLOTS = 32
ARENAS = (
    dict(id=0, name="TX_REQUESTS", slots=32, slot_bytes=65536, capacity=2097152),
    dict(id=1, name="RX_RESULTS", slots=32, slot_bytes=65536, capacity=2097152),
    dict(id=2, name="SIGNED_SCRATCH", slots=32, slot_bytes=66048, capacity=2113536),
    dict(id=3, name="PROJECTED_TEXT", slots=32, slot_bytes=4096, capacity=131072),
    dict(id=4, name="COMMON_CALL_BYTES", slots=8, slot_bytes=4096, capacity=32768),
    dict(id=5, name="REGISTRY_BYTES", slots=1, slot_bytes=65536, capacity=65536),
    dict(id=6, name="PROVIDER_SCRATCH", slots=1, slot_bytes=1048576, capacity=1048576),
    dict(id=7, name="RESERVED", slots=0, slot_bytes=0, capacity=0),
)


def mapping():
    value = dict(version=VERSION, external_abi_sha256=external_manifest()["sha256"],
                 registry_catalog_sha256=catalog()["sha256"], service_ids=SERVICE_IDS,
                 reserved_service_ids=[14, 15], protocol_ids=PROTOCOL_IDS, protocol_versions={name: 1 for name in PROTOCOL_IDS},
                 codec_ids=CODEC_IDS, arenas=list(ARENAS), total_arena_bytes=sum(x["capacity"] for x in ARENAS),
                 operation="accepted logical operation; service_id selects the complete physical transport verb",
                 signed_target="existing explicit transport handle; never implicit CONNECT, target selection or semantic reuse",
                 bytes="request/result spans address raw bytes; UTF8/U32/I64 tags do not authorize host semantic conversion",
                 physical_limits={"max_payload_bytes": 65536, "udp_max_payload_bytes": 65507,
                                  "larger_streams": "bounded chunks/pages; never silent truncation"},
                 live_binding="none implied: approved provider/peer/target/handle tables are separately pinned in RunContext bootstrap",
                 bootstrap_required=["run_nonce_u32x4", "tick_period_ns", "tick_origin", "peer_table_sha256",
                                     "target_table_sha256", "provider_bindings_sha256", "wire_codec_bindings_sha256",
                                     "arena_bindings_sha256", "external_abi_sha256", "provider_map_sha256", "registry_catalog_sha256"],
                 correlation="compiled pending ledger checks physical request ID, nonce, actor/epoch, ticket, peer, owner and codec",
                 transport_cache="connection/auth cache may use sender+nonce+ticket; distinct physical-phase results must not be memoized by ticket alone")
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return {**value, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def tern_mapping():
    lines = ["# Generated provider descriptors: declarations, not live bindings.", f"let VERSION = {VERSION}"]
    for prefix, values in (("SERVICE", SERVICE_IDS), ("PROTOCOL", PROTOCOL_IDS), ("CODEC", CODEC_IDS)):
        for name, index in values.items():
            lines.append(f"let {prefix}_{name} = {index}")
    for arena in ARENAS:
        lines.append(f"let ARENA_{arena['name']} = {arena['id']}")
        lines.append(f"let BYTES_{arena['name']} = {arena['capacity']}")
    return "\n".join(lines) + "\n"
