"""Unbound numeric actor-RPC body proposal; no transport or live capability.

The body is produced/parsed by future compiled providers. Python here writes
immutable schema data, never converts live common-call values or dispatches.
Existing TTL0.1 JSON and NATIVE_TTL_NUMERIC1/version1 are unchanged.
"""
import hashlib
import json

PROTOCOL_ID=7
PROTOCOL_VERSION=1
PAYLOAD_CODEC_ID=2  # I64_LE: bounded signed64 cells in little-endian byte order
HEADER_FIELDS=(
    'magic','version','kind','reserved','ticket','exchange_id','source_actor','source_epoch',
    'depth','remaining_ticks','max_model_work','max_response_tokens','token_count','semantic_status',
    'chunk_index','chunk_count','run_nonce0','run_nonce1','run_nonce2','run_nonce3',
    *[f'agent_manifest_sha{i}' for i in range(8)],*[f'tokenizer_sha{i}' for i in range(8)],
)
HEADER={name:i for i,name in enumerate(HEADER_FIELDS)}
MAGIC=0x31505241  # little-endian bytes ARP1, represented as a bounded u32 cell


def schema():
    value=dict(version=1,status='unbound proposal; compiled body producer/parser and live proof required',
        name='actor-rpc-tokens-v1',wire_tuple=[PROTOCOL_ID,PROTOCOL_VERSION,PAYLOAD_CODEC_ID],
        existing_protocols='TTL0.1 JSON and NATIVE_TTL_NUMERIC1/v1 are unchanged; no mapping to this body',
        storage='little-endian signed64 cells; each is uint32 except remaining_ticks=-1 when disabled',
        header=HEADER,header_cells=len(HEADER),header_bytes=len(HEADER)*8,magic=MAGIC,
        kinds=dict(REQUEST=1,RESPONSE=2,CANCEL=3),semantic_status=dict(REQUEST=0,OK=1,ERROR=2,CANCELLED=3),
        canonical=dict(reserved=0,chunk_index=0,chunk_count=1),
        limits=dict(max_tokens=1024,max_body_bytes=len(HEADER)*8+1024*8,max_ticket=1048576,max_exchange_id=1048576,
                    max_actor=63,max_depth=64,max_model_work=1048576,max_remaining_ticks=2147483647),
        exact_length='288 + 8*token_count bytes; no trailing cells, truncation, concatenation or implicit paging',
        tokens='uint32 IDs in the prebound identical tokenizer namespace; differing tokenizer hashes fail without host retokenization',
        request='positive token_count, semantic_status0; task tokens are opaque ACTOR_TASK, never MODEL control',
        response='status1/2/3, request identity echoed; body tokens project as opaque CAPABILITY_RESULT',
        cancel='token_count0/status3; compiled receiver ledger authorizes cancellation, never direct body actor dispatch',
        exchange='logical exchange ID persists across SEND/RECV/retries; it is NOT a physical transport request ID',
        identity='source_actor/epoch are correlation labels; compiled pending/remote ledgers select actual local actor',
        nonce='four uint32 limbs from originating RunContext; echoed by replies; compiled ledger rejects duplicates/stale epochs',
        hashes='8 little-endian uint32 limbs each; target agent artifact manifest and identical tokenizer fingerprints are prebound',
        clock='remaining_ticks is a bounded DURATION in a prebound tick unit, never a remote absolute deadline; sender local deadline remains authoritative',
        budgets='compiled provider clips advertised work/response/depth/duration to admitted local limits; no host policy or retries',
        receiver='compiled parser validates pins/bounds/inner identity before scheduling, result projection or wake; signature validity alone grants none',
        transport='signed frame overhead188 is additional; max signed frame65536, UDP65507; existing handle/service chosen in weights',
        transport_flags_proposal=dict(HANDLE_TAINTED=1),
        taint='partial frame taints the complete bound stream; only an explicit compiled CLOSE clears ownership; no implicit reconnect/reuse',
        advertisement=False,learned_delegation=False)
    canonical=json.dumps(value,sort_keys=True,separators=(',',':'))
    return {**value,'sha256':hashlib.sha256(canonical.encode()).hexdigest()}
