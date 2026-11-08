"""Versioned tensor layout for generic mid-execution external transport.

This module describes the wire ABI only. It does not select services, schedule
actors, convert call values, apply deadlines, or format model-visible replies.
"""
import hashlib
import json

VERSION = 1
INTENT_FIELDS = (
    "version", "valid", "request_id", "actor_id", "actor_epoch", "capability", "operation", "ticket",
    "service_id", "peer_descriptor", "target_descriptor", "payload_space", "payload_byte_offset",
    "payload_byte_length", "source_role", "source_owner", "reply_space", "reply_byte_limit", "wait_mode",
    "deadline_tick", "transport_byte_budget", "retry_limit", "attempt", "flags", "run_nonce0", "run_nonce1",
    "run_nonce2", "run_nonce3", "wire_protocol_id", "wire_protocol_version", "payload_codec_id", "reserved",
)
RESULT_FIELDS = (
    "version", "valid", "request_id", "actor_id", "actor_epoch", "ticket", "transport_status", "peer_descriptor",
    "source_owner", "payload_space", "payload_byte_offset", "payload_byte_length", "received_tick", "evidence_ref",
    "run_nonce0", "run_nonce1", "flags", "run_nonce2", "run_nonce3", "io_descriptor", "wire_protocol_id",
    "wire_protocol_version", "payload_codec_id", "reserved",
)
INTENT = {name: offset for offset, name in enumerate(INTENT_FIELDS)}
RESULT = {name: offset for offset, name in enumerate(RESULT_FIELDS)}
SOURCE_ROLES = dict(MODEL=0, SKILL_FORCED=1, ACTOR_TASK=2, ACTOR_MAIL=3, ACTOR_RUNTIME=4,
                    COMMON_ADAPTER=5, LATENT_REENCODE=6, CAPABILITY_RESULT=7)
TRANSPORT_STATUS = dict(OK=1, ERROR=2, TIMEOUT=3, CANCELLED=4, DENIED=5, OVER_LIMIT=6)
WAIT_MODES = dict(SEND_ONLY=0, SUSPEND_ONE=1)


def manifest():
    schema = dict(version=VERSION, intent=INTENT, result=RESULT, source_roles=SOURCE_ROLES,
                  transport_status=TRANSPORT_STATUS, wait_modes=WAIT_MODES,
                  wire_cells="little-endian signed64; nonce limbs and opaque handles bounded uint32",
                  canonical={"reserved": 0, "valid": [0, 1]},
                  ingress="every scalar cell is -1 or uint32 before circuit evaluation; native int64 guard, never host narrowing",
                  defaults={"max_tick": 2147483647, "max_request_id": 1048576,
                            "max_payload_bytes": 65536, "max_arena_bytes": 16777216, "max_retries": 16},
                  validation_codes={"OK": 0, "CANONICAL_HEADER": 1, "CLOCK_BOUND": 2,
                                    "FIELD_BOUND": 3, "PHYSICAL_INGRESS": 4},
                  ticks="bounded nonnegative relative run ticks; disabled deadline=-1; no full-int64 host conversion",
                  tick_unit="RunContext.tick_period_ns, fixed per run and pinned in bootstrap metadata",
                  payload="raw byte spans only; codec/protocol independently identified",
                  io_descriptor="opaque handle returned by CONNECT/OPEN; controller selects later SEND/RECV/CLOSE target",
                  ticket="one accepted logical call may own multiple physical request IDs and retries",
                  correlation=["request_id", "actor_id", "actor_epoch", "ticket", "peer_descriptor", "source_owner",
                               "run_nonce0", "run_nonce1", "run_nonce2", "run_nonce3",
                               "wire_protocol_id", "wire_protocol_version", "payload_codec_id"],
                  status_scope="transport only; compiled projectors interpret HTTP/DNS/TTL/application semantics",
                  bridge="sign, transport, copy; no scheduler, call-value converter or model reply formatter",
                  live_state="ephemeral RunContext GPU buffers; never learned/checkpoint parameters")
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return {**schema, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def signed_result_profile():
    """Optional Result24 profile, separate from the unchanged generic ABI pin."""
    schema=dict(version=1,name='signed-stream-result-flags-v1',status='unbound; compiled provider binding required',
        result_schema_sha256=manifest()['sha256'],services=[0,1],
        flags=dict(HANDLE_TAINTED=1,TRANSFER_COUNT_INEXACT=2),allowed_flags=[0,1,3],
        rules=['inexact implies tainted; flag2 alone and unknown bits rejected',
               'OK requires flags0; nonOK requires payload_byte_length0',
               'io_descriptor echoes the exact prebound Intent.target_descriptor on every status',
               'tainted or invalid profile result requires compiled CLOSE of the prebound handle; no hidden reuse/retry'],
        byte_count='confirmed_bytes and byte_count_exact are audit receipt fields only; never encode them as payload length, evidence_ref, reserved or arbitrary flag bits',
        byte_budget='reserve and charge the FULL admitted transport-byte bound at ISSUE; no refund based on incomplete counts; aggregate logical/run reservation enforcement required before live binding',
        scope='socket application-frame bytes; any explicitly allowed host TLS/handshake traffic requires separate physical-budget metrics',
        no_host_policy='bridge signs/verifies/transports/copies; controller selects explicit CLOSE or subsequent action',
        decoder='physical int64 ingress validation precedes trit graph; transport status never substitutes semantic RPC/HTTP status',
        live_binding=False)
    canonical=json.dumps(schema,sort_keys=True,separators=(',',':'))
    return {**schema,'sha256':hashlib.sha256(canonical.encode()).hexdigest()}
