"""Explicit prebound signed numeric service; no discovery or learned routing.

Keys, capability identity and the shared resource lock are deployment inputs.
The authenticated, bounded service verb selects only the named ABI2 component.
Body parsing is transport framing; arithmetic and lexical projection are graphs.
"""
import struct
from . import signed_bytes as F
from .actor_signed_provider import NUMERIC_SCHEMA
from .native_ttl import NativeRunner

PROFILE=F.Profile(1,1,1,NUMERIC_SCHEMA)


class SignedNumericService:
    def __init__(self, runner, local_key, peer_key, *, run_nonce, max_requests=8):
        if not isinstance(runner,NativeRunner) or runner.deployment is None:
            raise ValueError('numeric service requires deployment-verified ABI2 runner')
        if type(max_requests) is not int or not 1<=max_requests<=64:raise ValueError('bounded service required')
        self.runner,self.local_key,self.peer_key=runner,local_key,peer_key
        if not isinstance(run_nonce,(list,tuple)) or len(run_nonce)!=4 or any(type(v) is not int or not 0<=v<2**32 for v in run_nonce):
            raise ValueError('explicit bounded run nonce required')
        self.run_nonce=tuple(run_nonce)
        self.maximum=max_requests;self.seen=set()

    def handle(self,frame):
        body=F.decode(frame,profile=PROFILE,sender_public_key=self.peer_key,
                      recipient_public_key=self.local_key.public_key(),max_body_bytes=256)
        if len(body)<32 or len(body)%4:raise ValueError('numeric request shape')
        words=struct.unpack('<'+'I'*(len(body)//4),body)
        ticket,*nonce=words[:5];skill_id,count=words[5:7];tokens=list(words[7:])
        if count!=len(tokens) or not count or skill_id not in (1,5):raise ValueError('numeric verb/count')
        if tuple(nonce)!=self.run_nonce:raise ValueError('numeric run nonce differs')
        identity=tuple(words[:5])
        if identity in self.seen or len(self.seen)>=self.maximum:raise ValueError('numeric replay/request bound')
        # Reserve before execution: a failed admitted invocation is not replayable.
        self.seen.add(identity)
        result=self.runner.run({1:'calc',5:'sort'}[skill_id],tokens,16,admitted=True)
        if result['cut']:raise ValueError('truncated numeric result')
        values=result['data_tokens']
        if not 0<len(values)<=11:raise ValueError('bounded numeric result required')
        reply=body[:20]+struct.pack('<'+'I'*len(values),*values)
        return F.encode(reply,profile=PROFILE,sender_private_key=self.local_key,recipient_public_key=self.peer_key)
