"""The signed provider transport behind the toolset (docs/tools_unified.md "Remote tools").

The CALL / provider line (docs/model_call_provider.md, docs/native_abi2_provider.md) carried a tool call to another
process as a signed frame (tfs/signed_bytes.py: Ed25519, a pinned wire profile), with the body
`ticket, nonce[4], skill_id, count, tokens...` as little-endian uint32 words (tfs/actor_signed_provider.py
NUMERIC_SCHEMA) and the reply `the 20-byte header, then the result tokens`. This module keeps that transport and puts
it behind the toolset: the call is a tool's own tokens (`<|calc|> 2 7 <|calc_add|> 1 3 <|calc_eq|>`), the reply is
the tool's forced response (the span the local net would force: `8 4 <|calc_done|>`), and the client checks the
reply against the local spec whenever it has the tool (exactness is kept end to end). There is one call format,
the toolset's; the signed stream is where a tool runs, not what the model writes.

    provider = Provider(ts, local_key=sk_p, peer_key=pk_c, run_nonce=(1, 2, 3, 4))      # the service side
    remote = Remote(ts, local_key=sk_c, peer_key=pk_p, run_nonce=(1, 2, 3, 4), send=provider.handle)
    remote.call("calc", lay.call(27, "add", 13))     -> the forced tokens [8 4 <|calc_done|>] (checked)

`send(frame) -> frame` is the stream (a socket, a pipe, a queue, or the provider in process); replay (a ticket and
nonce seen twice), an unknown skill, a count over the bound and a tampered frame are refused on the provider; the
client refuses a reply whose header is not its request's and (check=True, the default where the tool is local) a
reply that is not the spec's. `SKILLS` are the component ids the ABI2 numeric service used (calc 1, sort 5); other
forcing tools get ids after them.
"""

import struct

from . import signed_bytes as F
from .actor_signed_provider import NUMERIC_SCHEMA

PROFILE = F.Profile(1, 1, 1, NUMERIC_SCHEMA)
SKILLS = {"calc": 1, "sort": 5}
HEADER_WORDS = 7                      # ticket, nonce[4], skill_id, count
MAX_TOKENS = 1024


def skill_ids(ts):
    """kind -> skill id for every forcing tool with tokens: the ABI2 ids for calc and sort, then the others in
    priority order from 8."""
    out = dict(SKILLS)
    nxt = 8
    for t in ts.tools:
        if getattr(t, "mode", "force") == "force" and t.S and t.kind not in out:
            out[t.kind] = nxt
            nxt += 1
    return out


def respond(ts, kind, tokens):
    """What the tool forces after the call: the composite spec of the toolset fed [BOS, *tokens], drained."""
    owner = ts.get(kind)
    if owner is None or not all(owner.lo <= x < owner.lo + owner.S for x in tokens):
        raise ValueError("remote: a call must be the named tool's tokens")
    specs = []
    for t in ts.tools:
        try:
            specs.append(t.spec())
        except ValueError:               # a tool without a Python spec (a native package's canonical filesystem)
            continue
    out = []
    nxt = None
    for x in (0, *tokens):
        if nxt is not None:
            raise ValueError("remote: a call must not hold a forced position")
        nxt = next((g for g in [s.feed(int(x)) for s in specs] if g is not None), None)
    while nxt is not None:
        out.append(int(nxt))
        if len(out) > MAX_TOKENS:
            raise ValueError("remote: the response does not end")
        nxt = next((g for g in [s.feed(nxt) for s in specs] if g is not None), None)
    return out


def pack(ticket, nonce, skill, tokens):
    words = [int(ticket), *(int(x) for x in nonce), int(skill), len(tokens), *(int(x) for x in tokens)]
    return struct.pack("<" + "I" * len(words), *words)


def unpack(body):
    if len(body) < 4 * HEADER_WORDS or len(body) % 4:
        raise ValueError("remote: body shape")
    words = struct.unpack("<" + "I" * (len(body) // 4), body)
    ticket, nonce, skill, count = words[0], words[1:5], words[5], words[6]
    tokens = list(words[HEADER_WORDS:])
    if count != len(tokens):
        raise ValueError("remote: count differs from the tokens")
    return ticket, nonce, skill, tokens


class Provider:
    """The service side: a toolset's tools served over signed frames. The result is the tool's forced response, from
    the toolset's spec (`respond`) or from `serve(kind, tokens) -> tokens` (another runner: the ABI2 native runner, a
    net on the GPU), checked against the spec when both are there."""

    def __init__(self, ts, *, local_key, peer_key, run_nonce, max_requests=64, serve=None, max_tokens=MAX_TOKENS):
        self.ts, self.key, self.peer = ts, local_key, peer_key
        if len(run_nonce) != 4 or any(type(v) is not int or not 0 <= v < 2 ** 32 for v in run_nonce):
            raise ValueError("remote: the run nonce is four uint32")
        self.nonce = tuple(run_nonce)
        self.ids = skill_ids(ts)
        self.kinds = {v: k for k, v in self.ids.items()}
        self.serve, self.maximum, self.max_tokens = serve, max_requests, max_tokens
        self.seen = set()
        self.log = []

    def handle(self, frame):
        body = F.decode(frame, profile=PROFILE, sender_public_key=self.peer, recipient_public_key=self.key.public_key(),
                        max_body_bytes=4 * (HEADER_WORDS + self.max_tokens))
        ticket, nonce, skill, tokens = unpack(body)
        if nonce != self.nonce:
            raise ValueError("remote: run nonce differs")
        if skill not in self.kinds or self.ts.get(self.kinds[skill]) is None:
            raise ValueError("remote: unknown skill")
        if not tokens or len(tokens) > self.max_tokens:
            raise ValueError("remote: call length")
        identity = (ticket, nonce)
        if identity in self.seen or len(self.seen) >= self.maximum:
            raise ValueError("remote: replay or request bound")
        self.seen.add(identity)                    # reserved before running: a failed call is not replayable
        kind = self.kinds[skill]
        result = respond(self.ts, kind, tokens)
        if self.serve is not None:
            got = [int(x) for x in self.serve(kind, tokens)]
            if got != result:
                raise ValueError("remote: the runner's result differs from the spec")
        if len(result) > self.max_tokens:
            raise ValueError("remote: result length")
        self.log.append(dict(ticket=ticket, kind=kind, call=list(tokens), result=list(result)))
        reply = body[:4 * HEADER_WORDS - 4] + struct.pack("<" + "I" * (len(result) + 1), len(result), *result)
        return F.encode(reply, profile=PROFILE, sender_private_key=self.key, recipient_public_key=self.peer)


class Remote:
    """The client side: a tool call sent as a signed frame, the forced response read back and checked."""

    def __init__(self, ts, *, local_key, peer_key, run_nonce, send, check=True, max_tokens=MAX_TOKENS):
        self.ts, self.key, self.peer, self.send = ts, local_key, peer_key, send
        self.nonce = tuple(int(v) for v in run_nonce)
        self.ids = skill_ids(ts)
        self.check, self.max_tokens = check, max_tokens
        self.ticket = 0
        self.log = []

    def call(self, kind, tokens):
        if kind not in self.ids:
            raise ValueError(f"remote: no skill id for {kind}")
        self.ticket += 1
        body = pack(self.ticket, self.nonce, self.ids[kind], tokens)
        frame = F.encode(body, profile=PROFILE, sender_private_key=self.key, recipient_public_key=self.peer)
        reply = F.decode(self.send(frame), profile=PROFILE, sender_public_key=self.peer,
                         recipient_public_key=self.key.public_key(), max_body_bytes=4 * (HEADER_WORDS + self.max_tokens))
        ticket, nonce, skill, result = unpack(reply)
        if (ticket, nonce, skill) != (self.ticket, self.nonce, self.ids[kind]):
            raise ValueError("remote: the reply is not this request's")
        if self.check and self.ts.get(kind) is not None and result != respond(self.ts, kind, tokens):
            raise ValueError("remote: the provider's result is not the spec's")
        self.log.append(dict(ticket=ticket, kind=kind, call=list(tokens), result=list(result)))
        return result


def keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    sk = Ed25519PrivateKey.generate()
    return sk, sk.public_key()
