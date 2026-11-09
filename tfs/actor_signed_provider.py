"""Explicit signed-stream transport adapter for local RunContext fixtures.

No socket creation, peer discovery, phase choice, semantic body parsing, retry,
automatic close or actor wake. Result24 carries transport status and the pinned
taint bits. Uncertain counts remain separately signed observation receipts.
"""
import hashlib
from types import MappingProxyType

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from . import native_capability as NC
from .actor_external import TRANSPORT_STATUS, signed_result_profile
from .external_io_bridge import MechanicalCompletion, MechanicalRequest, PHYSICAL_RECEIPT_FIELDS
from .signed_bytes import key_fingerprint
from .signed_stream import PreboundSignedStream

DOMAIN=b'ternary-signed-provider-fixture-v1\0'
NUMERIC_SCHEMA = NC.digest({'version':1,'header':'ticket+nonce4 uint32 LE','request':'skill_id,count,native_token_ids uint32 LE','reply':'safe decimal-list base token IDs uint32 LE','skills':{'calc':1,'sort':5}})
STATUS={'OK':'OK','TIMEOUT':'TIMEOUT','DENIED':'DENIED','OVER_LIMIT':'OVER_LIMIT',
        'IO_ERROR':'ERROR','INVALID_FRAME':'ERROR','TAINTED':'ERROR','BUSY':'ERROR','CLOSED':'ERROR'}


class SignedProviderBoundary:
    def __init__(self,driver,*,expected_binding_sha256,result_profile_sha256,receipt_key,record_limit=32,numeric_v1=False):
        if not isinstance(driver,PreboundSignedStream) or not isinstance(receipt_key,Ed25519PrivateKey):
            raise TypeError('a prebound stream and explicit receipt signing key are required')
        binding=driver.binding
        if NC.digest(binding)!=expected_binding_sha256 or result_profile_sha256!=signed_result_profile()['sha256']:
            raise ValueError('signed provider bootstrap pin differs')
        expected_tuple=(0,1,1,1,1) if numeric_v1 else (0,1,0,1,0)
        if tuple(binding[k] for k in ('send_service_id','recv_service_id','wire_protocol_id','wire_protocol_version','payload_codec_id'))!=expected_tuple:
            raise ValueError('explicit signed provider wire tuple differs')
        if numeric_v1 and binding['body_schema_sha256']!=NUMERIC_SCHEMA:
            raise ValueError('numeric provider body schema differs')
        if binding['local_key_sha256']!=key_fingerprint(receipt_key.public_key()).hex():
            raise ValueError('receipt identity differs from prebound local peer')
        if type(record_limit) is not int or not 1<=record_limit<=1024:
            raise ValueError('bounded physical observation store required')
        self._driver,self._key=driver,receipt_key
        self._binding=MappingProxyType(binding)
        self.binding_sha256=expected_binding_sha256
        self.result_profile_sha256=result_profile_sha256
        self._records=[]
        self._limit=record_limit

    def callbacks(self):
        return {0:self.send,1:self.receive}

    def send(self,call):
        return self._run(call,0,self._driver.send)

    def receive(self,call):
        return self._run(call,1,self._driver.receive)

    def _run(self,call,service,physical):
        if not isinstance(call,MechanicalRequest):
            raise TypeError('named admitted mechanical request required')
        b=self._binding
        if (call.service_id,call.target_descriptor,call.peer_descriptor,call.wire_protocol_id,
                call.wire_protocol_version,call.payload_codec_id)!=(service,b['target_descriptor'],b['peer_descriptor'],b['wire_protocol_id'],b['wire_protocol_version'],b['payload_codec_id']):
            raise ValueError('mechanical request differs from prebound service/handle/tuple')
        if len(self._records)>=self._limit:
            raise ValueError('physical observation bound exhausted before I/O')
        identity=call.receipt_identity
        if type(identity) is not tuple or len(identity)!=len(PHYSICAL_RECEIPT_FIELDS) or any(type(v) is not int or not 0<=v<2**32 for v in identity):
            raise ValueError('bounded immutable physical receipt identity required')
        transfer=physical(call)
        if transfer.status not in STATUS or (not transfer.byte_count_exact and not transfer.handle_tainted):
            raise ValueError('physical stream returned unrepresentable status/taint')
        if not 0<=transfer.confirmed_bytes<=call.transport_byte_budget:
            raise ValueError('confirmed physical progress exceeds admitted reservation')
        if transfer.status!='OK' and transfer.payload:
            raise ValueError('unverified body cannot enter result quarantine')
        flags=int(transfer.handle_tainted)+2*int(not transfer.byte_count_exact)
        if transfer.status=='OK' and flags:
            raise ValueError('tainted transfer cannot be transport OK')
        ref=len(self._records)+1
        status=TRANSPORT_STATUS[STATUS[transfer.status]]
        self._records.append(dict(evidence_ref=ref,service_id=service,target_descriptor=call.target_descriptor,
            peer_descriptor=call.peer_descriptor,actor_id=call.actor_id,actor_epoch=call.actor_epoch,source_owner=call.source_owner,
            dispatch_tick=call.dispatch_tick,deadline_tick=call.deadline_tick,reserved_transport_bytes=call.transport_byte_budget,
            confirmed_bytes=transfer.confirmed_bytes,byte_count_exact=transfer.byte_count_exact,handle_tainted=transfer.handle_tainted,
            physical_status=transfer.status,transport_status=status,flags=flags,
            identity=dict(zip(PHYSICAL_RECEIPT_FIELDS,identity)),
            payload_sha256=hashlib.sha256(call.payload).hexdigest(),
            result_payload_sha256=hashlib.sha256(transfer.payload).hexdigest()))
        # For this pinned profile transport_bytes is confirmed progress, never
        # a refund authority or a claim that an uncertain count was exact.
        return MechanicalCompletion(status,transfer.payload,call.target_descriptor,ref,flags,transfer.confirmed_bytes)

    def sign_receipt(self,bridge_receipt):
        result=bridge_receipt['result'];ref=result['evidence_ref']
        if type(ref) is not int or not 1<=ref<=len(self._records):
            raise ValueError('unknown physical evidence reference')
        observation=dict(self._records[ref-1])
        _check_link(bridge_receipt,observation)
        body=dict(version=1,scope='same-host signed transport observation; no application success or actor wake',
            binding_sha256=self.binding_sha256,result_profile_sha256=self.result_profile_sha256,
            bridge_receipt_sha256=bridge_receipt['receipt_sha256'],observation=observation)
        return {**body,'signature_hex':self._key.sign(DOMAIN+bytes.fromhex(NC.digest(body))).hex()}


def _check_link(bridge,observation):
    intent,result=bridge['intent'],bridge['result']
    if NC.digest({k:v for k,v in bridge.items() if k!='receipt_sha256'})!=bridge['receipt_sha256']:
        raise ValueError('bridge receipt bytes changed')
    if observation['identity']!={name:intent[name] for name in PHYSICAL_RECEIPT_FIELDS} or \
       any(observation[k]!=intent[k] for k in ('service_id','target_descriptor','peer_descriptor','actor_id','actor_epoch','source_owner','deadline_tick')) or \
       any(observation[k]!=result[k] for k in ('evidence_ref','transport_status','flags')) or \
       any(observation[k]!=bridge[k] for k in ('dispatch_tick','payload_sha256','result_payload_sha256')) or \
       observation['reserved_transport_bytes']!=intent['transport_byte_budget'] or \
       observation['confirmed_bytes']!=bridge['transport_bytes'] or result['io_descriptor']!=intent['target_descriptor']:
        raise ValueError('signed physical observation does not bind this completion')
    if bridge['actor_woken'] or bridge['compiled_actor_correlation'] or bridge['learned_delegation']:
        raise ValueError('mechanical bridge cannot attest actor semantics')


def verify_receipt(receipt,bridge_receipt,*,trusted_key,expected_binding_sha256):
    from cryptography.exceptions import InvalidSignature

    body={k:v for k,v in receipt.items() if k!='signature_hex'}
    if (body['version']!=1 or body['binding_sha256']!=expected_binding_sha256 or
        body['result_profile_sha256']!=signed_result_profile()['sha256'] or
        body['bridge_receipt_sha256']!=bridge_receipt['receipt_sha256']):
        raise ValueError('signed transport receipt pins differ')
    try:trusted_key.verify(bytes.fromhex(receipt['signature_hex']),DOMAIN+bytes.fromhex(NC.digest(body)))
    except (ValueError,InvalidSignature) as error:raise ValueError('signed transport receipt verification failed') from error
    _check_link(bridge_receipt,body['observation'])
    return dict(body['observation'])
