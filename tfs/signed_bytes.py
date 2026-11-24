"""Unregistered opaque signed-frame proposal; no live transport callbacks.

No TTL body parsing, routing, replay cache, key discovery or connection control
lives here. An operator-approved bootstrap must separately bind this profile to
a newly assigned wire tuple, compiled body schema and fixed peer/key handles.
Existing TTL0.1 and NATIVE_TTL_NUMERIC version1 behavior is unchanged.
"""
from dataclasses import dataclass
import hashlib
import struct

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization as S
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


MAGIC = b"TNSIG001"
VERSION = 1
DOMAIN = b"Tern native signed bytes v1\n"
HEADER = struct.Struct("!8sHHIIII32s32s32s")
SIGNATURE_BYTES = 64
MAX_FRAME_BYTES = 65536
OVERHEAD = HEADER.size + SIGNATURE_BYTES
MAX_BODY_BYTES = MAX_FRAME_BYTES - OVERHEAD


def require(condition, message):
    if not condition:
        raise ValueError("signed frame: " + message)


@dataclass(frozen=True)
class Profile:
    protocol_id: int
    protocol_version: int
    payload_codec_id: int
    body_schema_sha256: str

    def __post_init__(self):
        for value in (self.protocol_id, self.protocol_version, self.payload_codec_id):
            require(type(value) is int and 0 <= value < 2**32, "invalid wire tuple")
        require(self.protocol_version > 0, "protocol version must be positive")
        value = self.body_schema_sha256
        require(isinstance(value, str) and len(value) == 64
                and all(c in "0123456789abcdef" for c in value), "invalid body schema pin")


def key_fingerprint(key):
    require(isinstance(key, Ed25519PublicKey), "expected pinned Ed25519 public key")
    return hashlib.sha256(key.public_bytes(S.Encoding.Raw, S.PublicFormat.Raw)).digest()


def encode(body, *, profile, sender_private_key, recipient_public_key):
    """Sign exact caller-supplied bytes with an explicitly selected key pair."""
    require(isinstance(profile, Profile), "explicit wire profile required")
    require(type(body) is bytes and len(body) <= MAX_BODY_BYTES, "body type/size exceeds frame bound")
    require(isinstance(sender_private_key, Ed25519PrivateKey), "expected prebound private key")
    header = HEADER.pack(MAGIC, VERSION, HEADER.size, profile.protocol_id, profile.protocol_version,
                         profile.payload_codec_id, len(body), key_fingerprint(sender_private_key.public_key()),
                         key_fingerprint(recipient_public_key), bytes.fromhex(profile.body_schema_sha256))
    signature = sender_private_key.sign(DOMAIN + header + body)
    require(len(signature) == SIGNATURE_BYTES, "unexpected signature size")
    return header + body + signature


def inspect_header(header, *, profile, sender_public_key, recipient_public_key, max_body_bytes=MAX_BODY_BYTES):
    """Check only wrapper pins/length; this does NOT verify any signature/body."""
    require(isinstance(profile, Profile), "explicit wire profile required")
    require(type(max_body_bytes) is int and 0 <= max_body_bytes <= MAX_BODY_BYTES,
            "invalid admitted reply bound")
    require(type(header) is bytes and len(header) == HEADER.size, "invalid header size")
    magic, version, size, protocol, pv, codec, n, sender, recipient, schema = HEADER.unpack(header)
    require(magic == MAGIC and version == VERSION and size == HEADER.size, "unknown framing profile")
    require((protocol, pv, codec) == (profile.protocol_id, profile.protocol_version, profile.payload_codec_id),
            "wire tuple differs from prebound profile")
    require(schema == bytes.fromhex(profile.body_schema_sha256), "body schema differs from prebound profile")
    require(n <= max_body_bytes, "body length differs from admitted frame")
    require(sender == key_fingerprint(sender_public_key) and recipient == key_fingerprint(recipient_public_key),
            "sender/recipient differs from prebound keys")
    return n


def decode(frame, *, profile, sender_public_key, recipient_public_key, max_body_bytes=MAX_BODY_BYTES):
    """Verify framing/key/profile pins before exposing the unchanged body.

    Repeated valid frames remain valid here. Logical request replay, deadlines,
    tickets and source projection are the compiled controller's responsibility.
    """
    require(type(frame) is bytes and OVERHEAD <= len(frame) <= MAX_FRAME_BYTES, "invalid frame size")
    n = inspect_header(frame[:HEADER.size], profile=profile, sender_public_key=sender_public_key,
                       recipient_public_key=recipient_public_key, max_body_bytes=max_body_bytes)
    require(len(frame) == OVERHEAD + n, "body length differs from admitted frame")
    unsigned = frame[:-SIGNATURE_BYTES]
    try:
        sender_public_key.verify(frame[-SIGNATURE_BYTES:], DOMAIN + unsigned)
    except InvalidSignature as error:
        raise ValueError("signed frame: invalid signature") from error
    return frame[HEADER.size:-SIGNATURE_BYTES]
