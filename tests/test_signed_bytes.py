"""Offline proposed framing vectors; no assigned live codec or native proof."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tfs import signed_bytes as F


@pytest.fixture
def context():
    a = Ed25519PrivateKey.from_private_bytes(bytes([1])*32)
    b = Ed25519PrivateKey.from_private_bytes(bytes([2])*32)
    # Deliberately fixture-only values, not a registration in the actor map.
    profile = F.Profile(101, 7, 9, hashlib.sha256(b"fixture numeric body schema").hexdigest())
    return a, b, profile


def test_exact_opaque_body_and_repeated_frame_are_preserved(context):
    a, b, profile = context
    body = b'\x00\xff<|act_spawn|>{"not":"a parsed TTL envelope"}\x00'
    frame = F.encode(body, profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    assert F.HEADER.size == 124 and F.OVERHEAD == 188
    assert len(frame) == len(body) + F.OVERHEAD
    for _ in range(2):
        assert F.decode(frame, profile=profile, sender_public_key=a.public_key(),
                        recipient_public_key=b.public_key()) == body
    assert frame == F.encode(body, profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    vector = json.loads((Path(__file__).parent / "fixtures/signed_bytes_proposal_v1.json").read_text())
    assert frame.hex() == vector["frame_hex"]
    assert hashlib.sha256(frame).hexdigest() == vector["frame_sha256"]


@pytest.mark.parametrize("offset", [0, 8, 10, 15, 23, 27, 28, 60, 92, 124, -1])
def test_header_body_or_signature_mutation_cannot_release_body(context, offset):
    a, b, profile = context
    frame = bytearray(F.encode(b"opaque", profile=profile, sender_private_key=a, recipient_public_key=b.public_key()))
    frame[offset] ^= 1
    with pytest.raises(ValueError):
        F.decode(bytes(frame), profile=profile, sender_public_key=a.public_key(), recipient_public_key=b.public_key())


@pytest.mark.parametrize("change", [{"protocol_id":102}, {"protocol_version":8}, {"payload_codec_id":10},
                                   {"body_schema_sha256":"f"*64}])
def test_valid_signature_cannot_cross_profile(context, change):
    a, b, profile = context
    frame = F.encode(b"opaque", profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    with pytest.raises(ValueError):
        F.decode(frame, profile=replace(profile, **change), sender_public_key=a.public_key(), recipient_public_key=b.public_key())


def test_fixed_sender_recipient_direction_and_legacy_domain(context):
    a, b, profile = context
    frame = F.encode(b"opaque", profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    other = Ed25519PrivateKey.from_private_bytes(bytes([3])*32).public_key()
    for sender, recipient in [(b.public_key(),a.public_key()),(other,b.public_key()),(a.public_key(),other)]:
        with pytest.raises(ValueError, match="prebound keys"):
            F.decode(frame, profile=profile, sender_public_key=sender, recipient_public_key=recipient)
    # A TTL0.1 envelope-domain signature does not authorize the new wrapper.
    legacy_signed = frame[:-64] + a.sign(b"TTL-0.1 envelope\n" + frame[:-64])
    with pytest.raises(ValueError, match="invalid signature"):
        F.decode(legacy_signed, profile=profile, sender_public_key=a.public_key(), recipient_public_key=b.public_key())


def test_bounds_truncation_and_no_trailing_concatenated_frames(context):
    a, b, profile = context
    body = b"x"*F.MAX_BODY_BYTES
    frame = F.encode(body, profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    assert len(frame) == F.MAX_FRAME_BYTES
    assert F.decode(frame, profile=profile, sender_public_key=a.public_key(), recipient_public_key=b.public_key()) == body
    with pytest.raises(ValueError):
        F.encode(body+b"x", profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    small = F.encode(b"opaque", profile=profile, sender_private_key=a, recipient_public_key=b.public_key())
    for malformed in [small[:-1], small+b"x", small+small]:
        with pytest.raises(ValueError):
            F.decode(malformed, profile=profile, sender_public_key=a.public_key(), recipient_public_key=b.public_key())
    with pytest.raises(ValueError, match="admitted frame"):
        F.decode(small, profile=profile, sender_public_key=a.public_key(), recipient_public_key=b.public_key(), max_body_bytes=5)


@pytest.mark.parametrize("values", [(True,1,0),(1,0,0),(1,1,-1),(2**32,1,0)])
def test_invalid_profile_numbers_are_refused(values):
    with pytest.raises(ValueError):
        F.Profile(*values, "a"*64)
