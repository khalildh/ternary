"""External logical schedule producer/projection checks; no native transition.

Implements the path-free logical shape in the numeric owner's 9fb3bc3 proposal.
No paths are opened, model/data arrays read, cursors changed or jobs admitted.
Mapping/transition metadata match committed native profile 94ab7aa; this
external producer never executes the native loader or transition itself.
"""
import hashlib
import json
from pathlib import Path

from crowd import agent_package as P

LOGICAL_FIELDS = {"version","kind","dataset_canonical_sha256","buckets","order"}
LEGACY_FIELDS = {"version","kind","buckets","order"}
LEGACY_OPTIONAL = {"dataset_canonical_sha256","purpose"}
MAPPING_FIELDS = {"version","kind","logical_schedule_sha256","buckets"}
TRANSITION_FIELDS = {"version","kind","legacy_schedule_sha256","logical_schedule_sha256",
                     "source_continuation_sha256","legacy_bucket_ids"}
CONTINUATION_FILES = ("bucket.meta.npy","bucket.cursors.npy","bucket.profiles.npy",
                      "bucket.order.npy","policy.seeds.npy","schedule.pin")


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


def validate_mapping(raw,*,expected_sha256,logical_raw,expected_logical_sha256,root=None):
    """Validate current job mapping; optional containment never reads data bytes.

    Source checkpoint mapping receipts are history, not a fallback locator. This
    function always receives the CURRENT job's independently pinned raw bytes.
    """
    _sha(raw,expected_sha256)
    logical=validate_logical(logical_raw,expected_sha256=expected_logical_sha256)
    spec=_object(raw)
    P._require(set(spec)==MAPPING_FIELDS and type(spec["version"]) is int and spec["version"]==1
               and spec["kind"]=="exact-phase-physical-mapping","unsupported physical mapping schema")
    P._require(spec["logical_schedule_sha256"]==expected_logical_sha256,"physical mapping logical pin differs")
    entries=spec["buckets"]
    P._require(type(entries) is list and len(entries)==len(logical["buckets"]),"physical mapping member count differs")
    ids=[]
    for entry in entries:
        P._require(isinstance(entry,dict) and set(entry)=={"id","path"},"unknown/missing mapping entry fields")
        ids.append(entry["id"])
        P._relative(entry["path"])
    _ids(ids,len(entries))
    P._require(set(ids)=={e["id"] for e in logical["buckets"]},"physical mapping IDs differ")
    if root is not None:
        root=Path(root).resolve(strict=True)
        P._require(root.is_dir(),"explicit mapping root must be a directory")
        for entry in entries:
            directory=root
            for part in entry["path"].split("/"):
                directory=directory / part
                P._require(directory.is_dir() and not directory.is_symlink(),"mapping contains missing/symlinked component")
            P._require(directory.resolve().is_relative_to(root),"mapping escaped explicit root")
            for name in ("tokens.npy","targets.npy","ledger.npy","initial_z.npy",
                         "phase_metadata.jsonl","phase_manifest.json"):
                path=directory / name
                P._require(not path.is_symlink(),"mapping data/optional sidecar is a symlink")
                if name in ("tokens.npy","targets.npy","ledger.npy","initial_z.npy") or path.exists():
                    P._require(path.is_file(),"mapped data/sidecar is missing or nonregular")
    return spec


def make_mapping(logical_raw,*,expected_logical_sha256,locations):
    spec=dict(version=1,kind="exact-phase-physical-mapping",logical_schedule_sha256=expected_logical_sha256,
              buckets=locations)
    raw=P.canonical(spec)
    validate_mapping(raw,expected_sha256=hashlib.sha256(raw).hexdigest(),logical_raw=logical_raw,
                     expected_logical_sha256=expected_logical_sha256)
    return raw


def continuation_pin(source):
    """Exact native fixed-name small inventory; never a full optimizer identity."""
    source=Path(source)
    lines=["phase-continuation-v1\n"]
    for name in CONTINUATION_FILES:
        path=source / name
        P._require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 131072,
                   "small continuation member missing/nonregular/oversized")
        lines.append(f"{name}:{path.stat().st_size}:{P.J.file_sha(path)}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def validate_transition(raw,*,expected_sha256,source,legacy_raw,logical_raw,expected_legacy_sha256,
                        expected_logical_sha256,ordered_bucket_ids):
    """Check explicit transition inputs, not actual dataset/optimizer execution."""
    _sha(raw,expected_sha256)
    value=_object(raw)
    P._require(set(value)==TRANSITION_FIELDS and type(value["version"]) is int and value["version"]==1
               and value["kind"]=="exact-phase-schedule-transition","unsupported transition schema")
    P._require(value["legacy_schedule_sha256"]==expected_legacy_sha256 and
               value["logical_schedule_sha256"]==expected_logical_sha256 and
               value["legacy_bucket_ids"]==ordered_bucket_ids and
               value["source_continuation_sha256"]==continuation_pin(source),"transition source identity differs")
    source=Path(source)
    for name,expected in (("schedule.json",legacy_raw),("schedule.pin",expected_legacy_sha256.encode()+b"\n")):
        path=source / name
        P._require(path.is_file() and not path.is_symlink() and path.stat().st_size==len(expected)
                   and path.read_bytes()==expected,"transition legacy source bytes differ")
    check_projection(legacy_raw,logical_raw,expected_legacy_sha256=expected_legacy_sha256,
                     expected_logical_sha256=expected_logical_sha256,ordered_bucket_ids=ordered_bucket_ids)
    return value


def make_transition(source,*,legacy_raw,logical_raw,expected_legacy_sha256,
                    expected_logical_sha256,ordered_bucket_ids):
    value=dict(version=1,kind="exact-phase-schedule-transition",legacy_schedule_sha256=expected_legacy_sha256,
        logical_schedule_sha256=expected_logical_sha256,source_continuation_sha256=continuation_pin(source),
        legacy_bucket_ids=ordered_bucket_ids)
    raw=P.canonical(value)
    validate_transition(raw,expected_sha256=hashlib.sha256(raw).hexdigest(),source=source,legacy_raw=legacy_raw,
        logical_raw=logical_raw,expected_legacy_sha256=expected_legacy_sha256,
        expected_logical_sha256=expected_logical_sha256,ordered_bucket_ids=ordered_bucket_ids)
    return raw
