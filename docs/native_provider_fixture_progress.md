# Deterministic provider fixture integration

This work is an isolated continuation of the native Session2 bridge. It does
not enable network access, send messages, advertise a new capability, or show
learned policy success. Existing packages and checkpoints remain unchanged.

The compiled request capture consumes admitted FORCED events with a matching
actor, epoch, web capability and logical ticket. It retains exact DNS and HTTP
request bytes, and the IPv4 bytes selected by the original DNS graph. MODEL and
opaque copies of these markers cannot populate the request. A protected
physical delivery clears a pending request only for the same scope and ticket.
Overflow and unsupported IPv6/TLS fail explicitly in this narrow HTTP profile.

The provider frontend reuses the native call lifecycle but requires the
consumed compact-page `PCE` terminal for success. An interrupted force stream
returns error108; physical SEND/RECV completion is not application completion.
Protected response pages must be installed before the corresponding forced
SEND marker is consumed. DNS and HTTP retain one logical web ticket; FIND
requires another admitted call on the same ledger.

Three compiled capture tests and two compiled lifecycle tests pass under
`TERN_NO_GPU=1 TERN_DEVICE=cpu`. They cover exact bytes, scope isolation,
untrusted markers, overflow, premature termination and ticket retention.
These are controller tests, not an end-to-end provider or model result.

In-progress source preparation recompiles only fetch/fetch2/fetch3/fetch3_mask
and DNS for the pinned origin `http://fixture.test`, preserving original token
IDs and all other source artifacts. The separate fixture package will alias
internal DNS to the web capability, retain standalone DNS as unavailable, and
admit only fetch and FIND for proof. Full serialized graph, mask, physical
ingress, ledger and terminal validation is required before any availability
claim. The source preparation and package executor remain experimental until
that complete trace passes.
