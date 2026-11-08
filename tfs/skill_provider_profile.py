"""Offline requested provider profiles, never enabled-capability declarations.

Changing an allowlist needs explicit graph recompilation and native live proof.
The strict HTTP profile deliberately makes no compiled TLS/HTTPS claim.
"""
import copy
import hashlib
import json

from .fetch import parse_allow

VERSION = 1
NETWORK_COMPONENTS = ('fetch','fetch2','fetch3','fetch3_mask','dns')
STRICT_HTTP = dict(
    name='strict-http-example-v1',version=1,status='unbound-unadvertised',
    origins=['http://example.com'],starts=['http://example.com/'],
    protocols={'dns':'DNS_WIRE/v1','http':'HTTP_WIRE/v1'},payload_codec='OPAQUE_BYTES',
    dns_services=['UDP_OPEN','UDP_SEND','UDP_RECV','UDP_CLOSE'],
    http_services=['TCP_CONNECT','TCP_SEND','TCP_RECV','TCP_CLOSE'],
    routing='compiled DNS numeric address plus compiled public-address guard; no host DNS lookup',
    request_bytes='compiled fetch request span copied to TX arena; host sends verbatim',
    response_bytes='host copies raw RX bytes; compiled HTTP/body parser consumes them',
    source_roles='provider bytes remain CAPABILITY_RESULT under the accepted web ticket',
    unsupported=['HTTPS/TLS handshake and certificate validation','redirects including HTTPS upgrade'],
    pending_proofs=['compiled request/intent projection','compiled numeric DNS handoff and public guard',
                    'compiled redirect rejection before dispatch','native HTTP/body live response and source routing',
                    'failure/time/byte-budget/stale-result paths','model-selected request and arguments'],
    evidence_policy='recorded fixtures and host-TLS compatibility do not satisfy strict native live coverage',
)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def proposal(metadata,*,expected_metadata_sha256,profile=None):
    """Reviewable configuration diff only; no checkpoint files are changed."""
    if digest(metadata) != expected_metadata_sha256:
        raise ValueError('network source metadata differs from the approved snapshot')
    profile = copy.deepcopy(STRICT_HTTP if profile is None else profile)
    origins = parse_allow(profile['origins'])
    if not origins or any(not origin.startswith('http://') for origin in origins):
        raise ValueError('strict native profile currently supports HTTP only')
    if profile.get('status') != 'unbound-unadvertised':
        raise ValueError('a proposal cannot enable an unproved provider capability')
    if any(not any(start == origin+'/' for origin in origins) for start in profile['starts']):
        raise ValueError('strict profile start URL must be explicitly pinned')
    tools = copy.deepcopy(metadata['tools'])
    present = {row['kind'] for row in tools}
    missing = set(NETWORK_COMPONENTS)-present
    if missing:
        raise ValueError(f'strict native HTTP requires all network components: {sorted(missing)}')
    changes = []
    for row in tools:
        if row['kind'] not in NETWORK_COMPONENTS:
            continue
        before = copy.deepcopy(row)
        row['allow'] = origins
        if row['kind'] in ('fetch3','fetch3_mask'):
            row['starts'] = profile['starts']
        changes.append(dict(kind=row['kind'],before=before,after=copy.deepcopy(row)))
    proposed = {**copy.deepcopy(metadata),'tools':tools}
    return dict(version=VERSION,profile=profile,profile_sha256=digest(profile),
                source_metadata_sha256=expected_metadata_sha256,proposed_metadata_sha256=digest(proposed),
                changes=changes,proposed_metadata=proposed,
                unchanged_vocabulary=metadata['V'],token_ids_unchanged=True,
                required_reexports=[*NETWORK_COMPONENTS,'composition'],
                requires_explicit_reprepare=True,enabled_capabilities=[],
                scope='reviewable proposal only; all positive/live/model-policy proofs remain pending')
