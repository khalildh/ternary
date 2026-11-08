"""Unbound numeric actor-RPC proposal and OFFLINE conformance vectors.

No live byte converter, transport, scheduler or capability is implemented here.
Compiled providers must produce/validate this body before binding tuple7/1/2.
Existing TTL0.1 JSON and NATIVE_TTL_NUMERIC1/version1 remain unchanged.
"""
import hashlib
import json
import struct

PROTOCOL_ID=7
PROTOCOL_VERSION=1
PAYLOAD_CODEC_ID=2
HEADER_FIELDS=(
    'magic','version','kind','reserved','ticket','exchange_id','source_actor','source_epoch',
    'depth','remaining_ticks','max_model_work','max_response_tokens','token_count','semantic_status',
    'chunk_index','chunk_count','run_nonce0','run_nonce1','run_nonce2','run_nonce3',
    *[f'callee_package_id{i}' for i in range(8)],*[f'tokenizer_sha{i}' for i in range(8)],
    *[f'receiver_session_nonce{i}' for i in range(4)],
)
HEADER={name:i for i,name in enumerate(HEADER_FIELDS)}
MAGIC=0x31505241  # bounded numeric cell whose first four LE bytes are ARP1


def schema():
    value=dict(version=1,proposal_revision=2,status='unbound proposal; compiled producer/parser/replay ledger and live proof required',
        name='actor-rpc-tokens-v1',scope='remote inference task/result/cancel only; no mailbox get/list/put assignment',
        wire_tuple=[PROTOCOL_ID,PROTOCOL_VERSION,PAYLOAD_CODEC_ID],
        existing_protocols='TTL0.1 JSON and NATIVE_TTL_NUMERIC1/v1 unchanged; old proposal5eacf7 is superseded, never live',
        storage='little-endian signed64 cells; every cell uint32 except REQUEST remaining_ticks=-1 when disabled',
        header=HEADER,header_cells=len(HEADER),header_bytes=len(HEADER)*8,magic=MAGIC,
        kinds=dict(REQUEST=1,RESPONSE=2,CANCEL=3),semantic_status=dict(REQUEST=0,OK=1,ERROR=2,CANCELLED=3),
        canonical=dict(reserved=0,chunk_index=0,chunk_count=1),
        limits=dict(max_tokens=1024,max_body_bytes=len(HEADER)*8+1024*8,max_ticket=1048576,max_exchange_id=1048576,
                    max_actor=63,max_depth=64,max_model_work=1048576,max_remaining_ticks=2147483647),
        per_kind={
            'REQUEST':dict(kind=1,status=0,token_count='1..1024',depth='1..64',remaining_ticks='-1 or1..2147483647',
                           max_model_work='1..1048576',max_response_tokens='1..1024'),
            'OK':dict(kind=2,status=1,token_count='0..original max_response_tokens',zero_fields=['depth','remaining_ticks','max_model_work','max_response_tokens']),
            'ERROR':dict(kind=2,status=2,token_count=0,zero_fields=['depth','remaining_ticks','max_model_work','max_response_tokens']),
            'CANCELLED_RESPONSE':dict(kind=2,status=3,token_count=0,zero_fields=['depth','remaining_ticks','max_model_work','max_response_tokens']),
            'CANCEL':dict(kind=3,status=3,token_count=0,zero_fields=['depth','remaining_ticks','max_model_work','max_response_tokens'])},
        exact_length='320+8*token_count bytes; reject trailing cells/bytes, truncation and concatenation; no implicit paging',
        physical_ingress='range-check every raw int64 before40-trit/host narrowing; -1 only permitted for REQUEST duration; canonical high32 bits0 otherwise',
        callee_identity='callee_package_id is the validated crowd.agent_package package_id: SHA256 of canonical complete package manifest excluding only package_id; NOT raw manifest-file SHA or capability descriptor ID',
        package_canonical='sort_keys=true,separators comma/colon,ensure_ascii=false,allow_nan=false UTF8; browser-safe contract JSON; exact existing crowd.agent_package.canonical/digest semantics',
        identity_direction='REQUEST and every RESPONSE/CANCEL bind the SAME callee package ID/tokenizer; sender serving package/version is pinned in peer/bootstrap, never reinterpreted in this field',
        package_gate='package must pass its explicitly supported state/asset ABI; a latent-containing package rejected by current full-v1 serializer cannot be made live by naming its hash here',
        sha_limbs='decode lowercase64hex digest into32raw bytes; limb i is uint32 LE of digest[4*i:4*i+4], stored as one canonical int64 cell',
        tokens='all IDs0<=id<pinned callee vocabulary; tokenizer SHA is raw tokenizer.json file SHA; identical caller/callee namespace required, no host retokenization',
        quotation='REQUEST task tokens enter opaque ACTOR_TASK; response tokens opaque CAPABILITY_RESULT; no actor/tool/THINK control from body tokens',
        exchange='logical exchange ID stable across physical SEND/RECV/retry IDs; source actor/epoch are correlation labels, never direct local actor selection',
        request_fingerprint='SHA256 of EXACT complete canonical REQUEST body bytes including task, budgets and remaining_ticks; body must be byte-identical on every retry',
        retry_duration='remaining_ticks is IMMUTABLE for an exchange; receiver lease is fixed at first valid request admission, duplicates never renew/extend it',
        replay_key=['authenticated_sender_key_fingerprint','receiver_session_nonce4','run_nonce4','source_actor','source_epoch','ticket','exchange_id'],
        replay_rules={
            'first_valid_request':'reserve bounded ledger entry before model admission; immutable fingerprint/first receive tick/deadline/work/reply caps stored; budget rejection is retained terminal rejection',
            'malformed_request':'reject before actor admission; no numeric narrowing, model work or wake',
            'same_fingerprint_active_duplicate':'no new actor/work/lease; ignore duplicate while existing inference continues',
            'different_fingerprint_same_key':'reject exchange_conflict without changing original actor, caps, deadline or result',
            'completed_duplicate':'replay exact retained response if available; if result span retired return ERROR empty; never fresh inference',
            'cancel_before_request':'install CANCELLED tombstone without actor; later request under same key cannot start inference',
            'cancel_active':'compiled controller cancels existing actor/descendants/pending requests; later completions dropped; CANCELLED response empty',
            'cancel_after_complete':'first terminal outcome wins; keep/replay completed result or ERROR empty if retired',
            'repeat_cancel':'idempotent tombstone; no actor, lease renewal or extra model work',
            'retention':'keys/fingerprints/terminal tombstones retained for entire receiver session; bounded capacity exhaustion rejects new exchanges, NEVER evicts to re-admit old keys'},
        receiver_restart='fresh unpredictable uint32x4 receiver-session nonce from approved bootstrap each restart; receiver compares device RunContext nonce before ledger admission; renewed bootstrap required; old-session frames always rejected; no durable exactly-once across explicit new exchanges claimed',
        clock='bounded duration in prebound tick unit, not peer absolute ticks; first admission computes clipped local lease; sender local deadline remains authoritative',
        budgets='compiled provider clips/checks depth/work/reply/duration against local admission; host never selects limits, reconnects or retries',
        transport='signed wrapper188 additional; body max8512/frame8700; obey actual service/UDP limits and account all transferred bytes',
        transport_flags_proposal=dict(HANDLE_TAINTED=1),
        taint='partial frame taints bound stream; further operations except explicit compiled CLOSE refused; no implicit recovery/reuse',
        advertisement=False,learned_delegation=False)
    canonical=json.dumps(value,sort_keys=True,separators=(',',':'))
    return {**value,'sha256':hashlib.sha256(canonical.encode()).hexdigest()}


def vectors():
    """OFFLINE fixed bytes only; fixture identities are not admitted packages."""
    package_manifest=dict(format='unbound-actor-rpc-conformance-fixture',files={},capabilities=dict(abi_version=1))
    package_id=hashlib.sha256(json.dumps(package_manifest,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).digest()
    tokenizer=bytes(range(32,64))
    def limbs(raw):return [int.from_bytes(raw[i:i+4],'little') for i in range(0,32,4)]
    base=[0]*len(HEADER_FIELDS)
    for name,value in dict(magic=MAGIC,version=1,ticket=7,exchange_id=11,source_actor=1,source_epoch=3,chunk_count=1).items():base[HEADER[name]]=value
    base[16:20]=[0x01234567,0x89abcdef,0x0fedcba9,0x87654321]
    base[20:28]=limbs(package_id);base[28:36]=limbs(tokenizer)
    base[36:40]=[0x11223344,0x55667788,0x99aabbcc,0xddeeff00]
    cases=[]
    for name,kind,status,tokens in [('REQUEST',1,0,[178359,42,178365]),('OK',2,1,[177286,177297,178363]),('ERROR',2,2,[]),('CANCELLED_RESPONSE',2,3,[]),('CANCEL',3,3,[])]:
        cells=base.copy();cells[2]=kind;cells[12]=len(tokens);cells[13]=status
        if kind==1:cells[8:12]=[1,1000,4096,64]
        body=struct.pack('<'+'q'*(len(cells)+len(tokens)),*cells,*tokens)
        cases.append(dict(name=name,cells=cells,tokens=tokens,body_bytes=len(body),body_hex=body.hex(),body_sha256=hashlib.sha256(body).hexdigest()))
    return dict(version=1,schema_sha256=schema()['sha256'],fixture_only=True,live_binding=False,pinned_vocabulary=179334,
                fixture_callee_manifest=package_manifest,fixture_callee_package_id=package_id.hex(),
                fixture_tokenizer_sha256=tokenizer.hex(),cases=cases)
