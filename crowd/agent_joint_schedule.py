"""External logical schedule producer/projection checks; no native transition.

Implements the path-free logical shape in the numeric owner's 9fb3bc3 proposal.
No paths are opened, model/data arrays read, cursors changed or jobs admitted.
Physical mapping/native loader semantics remain a separate agreement.
"""
import hashlib
import json

from crowd import agent_package as P

LOGICAL_FIELDS = {"version","kind","dataset_canonical_sha256","buckets","order"}
LEGACY_FIELDS = {"version","kind","buckets","order"}
LEGACY_OPTIONAL = {"dataset_canonical_sha256","purpose"}


def _sha(raw,expected):
    P._require(type(raw) is bytes and len(raw) <= 1 << 20,"schedule bytes exceed metadata budget")
    P._require(isinstance(expected,str) and P.SHA.fullmatch(expected),"external raw schedule pin required")
    got = hashlib.sha256(raw).hexdigest()
    P._require(got==expected,"raw schedule bytes differ from external pin")
    return got


def _unique(pairs):
    result = {}
    for key,value in pairs:
        P._require(key not in result,"duplicate schedule JSON key")
        result[key] = value
    return result


def _object(raw):
    value = json.loads(raw,object_pairs_hook=_unique)
    P._require(isinstance(value,dict),"schedule must be an object")
    P.canonical(value)  # the contract uses safe integer scalar values
    return value


def _ids(ids,count):
    P._require(type(ids) is list and len(ids)==count,"explicit ordered bucket IDs required")
    P._require(all(isinstance(v,str) and v and len(v.encode("utf-8")) <= 256
                   and all(ord(c)>=32 for c in v) for v in ids),"invalid opaque bucket ID")
    P._require(len(set(ids))==len(ids),"duplicate explicit bucket IDs")


def _body(spec,legacy):
    entries,order = spec["buckets"],spec["order"]
    P._require(type(entries) is list and 0 < len(entries) <= 256 and
               type(order) is list and 0 < len(order) <= 4096,"schedule bucket/order bounds")
    field = "path" if legacy else "id"
    for entry in entries:
        P._require(isinstance(entry,dict) and set(entry)=={field,"N","K","S","pin"},
                   "unknown/missing bucket fields")
        P._require(all(type(entry[k]) is int for k in ("N","K","S")) and
                   0 < entry["N"] <= 64 and entry["K"] in (1,2) and 0 < entry["S"] <= 2**31-1,
                   "invalid exact N/K/S")
        P._require(isinstance(entry["pin"],str) and P.SHA.fullmatch(entry["pin"]),"invalid native bucket pin")
        if legacy:
            P._require(isinstance(entry["path"],str) and entry["path"] and "\x00" not in entry["path"],
                       "invalid historical logical path")
    if not legacy:
        _ids([entry["id"] for entry in entries],len(entries))
    P._require(all(type(i) is int and 0 <= i < len(entries) for i in order),"invalid schedule index")


def validate_legacy(raw,*,expected_sha256):
    _sha(raw,expected_sha256)
    spec = _object(raw)
    P._require(LEGACY_FIELDS <= spec.keys() and set(spec) <= LEGACY_FIELDS | LEGACY_OPTIONAL,
               "unknown/missing legacy schedule fields")
    P._require(type(spec["version"]) is int and spec["version"]==1 and
               spec["kind"]=="exact-phase-schedule","unsupported legacy schedule")
    if "purpose" in spec:
        P._require(isinstance(spec["purpose"],str),"legacy purpose is provenance text")
    if "dataset_canonical_sha256" in spec:
        P._require(isinstance(spec["dataset_canonical_sha256"],str) and
                   P.SHA.fullmatch(spec["dataset_canonical_sha256"]),"invalid legacy dataset pin")
    _body(spec,True)
    return spec


def validate_logical(raw,*,expected_sha256):
    _sha(raw,expected_sha256)
    spec = _object(raw)
    P._require(set(spec)==LOGICAL_FIELDS,"unknown/missing logical schedule fields")
    P._require(type(spec["version"]) is int and spec["version"]==2 and
               spec["kind"]=="exact-phase-logical-schedule","unsupported logical schedule")
    P._require(isinstance(spec["dataset_canonical_sha256"],str) and
               P.SHA.fullmatch(spec["dataset_canonical_sha256"]),"explicit dataset identity required")
    _body(spec,False)
    return spec


def check_projection(legacy_raw,logical_raw,*,expected_legacy_sha256,expected_logical_sha256,
                     ordered_bucket_ids):
    """Check only ordered logical identity; this is not a transition receipt."""
    old = validate_legacy(legacy_raw,expected_sha256=expected_legacy_sha256)
    new = validate_logical(logical_raw,expected_sha256=expected_logical_sha256)
    _ids(ordered_bucket_ids,len(old["buckets"]))
    P._require([e["id"] for e in new["buckets"]]==ordered_bucket_ids,"logical IDs differ from explicit transition IDs")
    fields = ("N","K","S","pin")
    P._require([[e[k] for k in fields] for e in old["buckets"]]==
               [[e[k] for k in fields] for e in new["buckets"]] and old["order"]==new["order"],
               "logical projection changes bucket/profile/pin/order")
    P._require(old.get("dataset_canonical_sha256",new["dataset_canonical_sha256"])==new["dataset_canonical_sha256"],
               "logical projection changes dataset identity")
    return dict(format="joint-logical-projection-check-v1",legacy_schedule_sha256=expected_legacy_sha256,
        logical_schedule_sha256=expected_logical_sha256,explicit_ordered_bucket_ids=ordered_bucket_ids,
        bucket_count=len(old["buckets"]),structural_projection_checked=True,dataset_contents_verified=False,
        source_optimizer_state_verified=False,native_transition_verified=False,donor_admission=False)


def make_logical(legacy_raw,*,expected_legacy_sha256,ordered_bucket_ids,dataset_canonical_sha256):
    """Write NEW canonical path-free bytes; never alter the legacy source/pin."""
    old = validate_legacy(legacy_raw,expected_sha256=expected_legacy_sha256)
    _ids(ordered_bucket_ids,len(old["buckets"]))
    new = dict(version=2,kind="exact-phase-logical-schedule",dataset_canonical_sha256=dataset_canonical_sha256,
        buckets=[dict(id=name,**{k:entry[k] for k in ("N","K","S","pin")})
                 for name,entry in zip(ordered_bucket_ids,old["buckets"])],order=old["order"])
    raw = P.canonical(new)
    pin = hashlib.sha256(raw).hexdigest()
    projection = check_projection(legacy_raw,raw,expected_legacy_sha256=expected_legacy_sha256,
        expected_logical_sha256=pin,ordered_bucket_ids=ordered_bucket_ids)
    return raw,projection
