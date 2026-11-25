"""Mixed-v4 and teacher mixed-v5 source representations, separate from positive-K/full-v1 admission.

Base parameter payloads are inspected through headers, not loaded or hashed.
The existing latent-v2 inspector checks the bounded latent payload separately.
Nothing here authenticates training history or enables a donor/browser job.
"""
from collections import Counter
import hashlib

import numpy as np
from pathlib import Path

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_schedule as S
from crowd import agent_latent_state as L

ABI = "integer-hybrid-joint-mixed-buckets-v1"
TEACHER_ABI = "integer-hybrid-joint-mixed-teacher-buckets-v1"
GRADIENT = "phase_stride65_global_v1"
CLASSES = ("language_sft", "skill_sft", "actor_phase")
TEACHER_CLASSES = (*CLASSES, "teacher_phase")
MAX_COUNT = 2**53-1
STATIC_FILES = frozenset({"cfg.npy","schedule.json","schedule.pin","schedule.mapping.json",
    "schedule.mapping.pin","dataset.profile.json","dataset.profile.pin","latent_origin.json"})


def _require_keys(value, keys, why):
    P._require(isinstance(value, dict) and set(value)==set(keys), why)


def _pin(value):
    P._require(isinstance(value, str) and P.SHA.fullmatch(value), "invalid mixed hash pin")


def _object(raw):
    P._require(isinstance(raw, bytes) and len(raw)<=1<<20, "bounded mixed JSON bytes required")
    value = S._object(raw)
    P.canonical(value)
    return value


def validate_logical(raw, *, expected_sha256, expected_training_state_abi=ABI):
    _pin(expected_sha256)
    value = _object(raw)
    P._require(hashlib.sha256(raw).hexdigest()==expected_sha256, "mixed logical byte pin differs")
    _require_keys(value, ("version", "kind", "training_profile", "gradient_counter_profile",
                         "dataset_canonical_sha256", "buckets", "order"), "mixed logical fields differ")
    version, abi = value["version"], value["training_profile"]
    P._require(type(version) is int and (version, abi) in ((3, ABI), (4, TEACHER_ABI)) and
        (expected_training_state_abi is None or abi==expected_training_state_abi) and
        value["kind"]=="exact-phase-mixed-schedule" and value["gradient_counter_profile"]==GRADIENT,
        "unsupported mixed logical profile")
    classes = TEACHER_CLASSES if version==4 else CLASSES
    order_bound = 262144 if version==4 else 4096
    _pin(value["dataset_canonical_sha256"])
    entries, order = value["buckets"], value["order"]
    P._require(isinstance(entries, list) and 0<len(entries)<=256 and
        isinstance(order, list) and 0<len(order)<=order_bound, "mixed logical bounds")
    ids = []
    for entry in entries:
        _require_keys(entry, ("id", "class", "state_encoding", "N", "K", "S", "pin"),
                      "mixed bucket fields differ")
        identifier = entry["id"]
        P._require(isinstance(identifier, str) and 0<len(identifier)<=256 and identifier not in ids,
                   "mixed bucket ID missing or duplicated")
        ids.append(identifier)
        P._require(entry["class"] in classes and all(type(entry[k]) is int for k in ("N","K","S")),
                   "mixed bucket class/dimension types")
        actor = entry["class"]=="actor_phase"
        teacher = entry["class"]=="teacher_phase"
        positive = actor or teacher
        P._require(0<entry["S"]<=MAX_COUNT and (5 if teacher else 1)<=entry["N"]<=(64 if positive else 512) and
            (entry["K"] in (1,2) if positive else entry["K"]==0) and
            entry["state_encoding"]==("dense_committed" if actor else "implicit_zero"),
            "mixed bucket class/encoding/N/K/S differs")
        _pin(entry["pin"])
    P._require(all(type(i) is int and 0<=i<len(entries) for i in order), "mixed schedule index bounds")
    return value


def validate_historical_mapping(raw, *, logical, logical_sha256):
    """Check saved mapping bytes/schema only; never open the historical paths."""
    value = _object(raw)
    _require_keys(value, ("version", "kind", "logical_schedule_sha256", "buckets"),
                  "mixed mapping fields differ")
    P._require(type(value["version"]) is int and value["version"]==1 and
        value["kind"]=="exact-phase-physical-mapping" and value["logical_schedule_sha256"]==logical_sha256,
        "mixed mapping logical binding differs")
    entries = value["buckets"]
    P._require(isinstance(entries, list) and len(entries)==len(logical["buckets"]), "mixed mapping size differs")
    ids, paths = [], []
    for entry in entries:
        _require_keys(entry, ("id","path"), "mixed mapping entry fields differ")
        P._require(isinstance(entry["id"], str) and entry["id"] not in ids, "mixed mapping duplicate ID")
        P._relative(entry["path"])
        P._require(entry["path"] not in paths, "mixed mapping duplicate path")
        ids.append(entry["id"]); paths.append(entry["path"])
    P._require(set(ids)=={e["id"] for e in logical["buckets"]}, "mixed mapping IDs differ")
    return value


def _pinned_text(step, name, pin_name):
    raw = C._text(step/name)
    pin = hashlib.sha256(raw).hexdigest()
    P._require(C._text(step/pin_name)==pin.encode()+b"\n", "mixed saved byte pin differs: "+name)
    return raw, pin


def describe_checkpoint(step):
    """Inspect current representation without granting source or job authority.

    Global visits, class counts, latent U, base SRM and embedding U are
    independent domains. The teacher profile separately binds its LR peak.
    """
    step = Path(step)
    cfg, latent, headers, rules, etrit, add = C._base_state(step)
    raw, schedule_sha = _pinned_text(step, "schedule.json", "schedule.pin")
    logical = validate_logical(raw, expected_sha256=schedule_sha, expected_training_state_abi=None)
    teacher = logical["version"]==4
    abi = logical["training_profile"]
    class_names = TEACHER_CLASSES if teacher else CLASSES
    meta_version, meta_width = (5, 12) if teacher else (4, 10)
    mapping_raw, mapping_sha = _pinned_text(step, "schedule.mapping.json", "schedule.mapping.pin")
    validate_historical_mapping(mapping_raw, logical=logical, logical_sha256=schedule_sha)
    profile_raw, profile_sha = _pinned_text(step, "dataset.profile.json", "dataset.profile.pin")
    profile = _object(profile_raw)
    _require_keys(profile, ("version","kind","renderer_sha256","tokenizer_sha256","package_sha256",
                           "runtime_sha256","operator_sha256","latent_think_id"), "mixed data profile fields differ")
    P._require(type(profile["version"]) is int and profile["version"]==1 and
        profile["kind"]=="exact-phase-mixed-data-profile" and type(profile["latent_think_id"]) is int and
        0<=profile["latent_think_id"]<cfg.V, "mixed data profile version/THINK differs")
    for key in ("renderer_sha256","tokenizer_sha256","package_sha256","runtime_sha256","operator_sha256"):
        _pin(profile[key])
    entries, order = logical["buckets"], logical["order"]
    profiles = [[e[k] for k in ("N","K","S")] for e in entries]
    classes = [class_names.index(e["class"]) for e in entries]
    P._require(max(e["K"] for e in entries)<=latent["kmax"], "mixed schedule exceeds latent Kmax")
    order_path = step/"bucket.order.npy"
    # Logical validation bounds v5's longer schedule to 2MiB of int64 payload.
    # Check the exact header and byte length before allowing that read.
    if teacher:
        C._header(order_path,"int64",(len(order),))
        saved_order = np.load(order_path,allow_pickle=False)
    else:
        saved_order = C._small(order_path,"int64",(len(order),))
    P._require(C._small(step/"bucket.profiles.npy","int64",(len(entries),3)).tolist()==profiles and
        saved_order.tolist()==order and C._small(step/"bucket.classes.npy","int64",(len(entries),)).tolist()==classes,
        "mixed saved profiles/order/classes differ")
    meta = C._small(step/"bucket.meta.npy","int64",(meta_width,)).tolist()
    version, global_steps, position, seed, lr, offset, base_seed = meta[:7]
    class_steps = dict(zip(class_names,meta[7:7+len(class_names)]))
    P._require(version==meta_version and all(0<=v<=MAX_COUNT for v in (global_steps,position,*class_steps.values())) and
        global_steps==sum(class_steps.values()) and position<len(order) and lr>=0,
        "mixed global/class/cursor metadata differs")
    latent_steps = offset + class_steps["actor_phase"] + class_steps.get("teacher_phase",0)
    P._require(0<=latent_steps<=MAX_COUNT and latent["optimizer_steps"]==latent_steps,
               "mixed latent/phase offset differs")
    teacher_details = {}
    if teacher:
        peak = meta[11]
        P._require(lr<=peak<2**31 and peak>0, "mixed teacher LR peak differs")
        policy = _object(C._text(step/"policy.json"))
        _require_keys(policy, ("version","kind","training_profile","optimizer_restart","source",
                               "source_inventory_sha256","benefit"), "mixed teacher policy fields differ")
        P._require(type(policy["version"]) is int and policy["version"]==meta_version and
            policy["kind"]=="experimental_mixed_policy" and policy["training_profile"]==abi and
            policy["optimizer_restart"] is False and policy["benefit"]=="unestablished" and
            isinstance(policy["source"],str) and bool(policy["source"]), "mixed teacher policy profile differs")
        _pin(policy["source_inventory_sha256"])
        teacher_details = dict(learning_rate_peak_i64_decimal=str(peak))
    seeds = C._small(step/"policy.seeds.npy","int64",(2,)).tolist()
    P._require(seeds==[base_seed,seed] and
        seed==C._small(step/"latent/train.meta.npy","int64",(8,)).tolist()[2], "mixed seed domains differ")
    cursors = C._small(step/"bucket.cursors.npy","int64",(len(entries),)).tolist()
    P._require(all(0<=c<p[2] for c,p in zip(cursors,profiles)), "mixed record cursor out of bounds")
    if teacher:
        cycles, remainder = divmod(global_steps,len(order))
        whole, tail = Counter(order), Counter(order[:remainder])
        visits = [cycles*whole[i]+tail[i] for i in range(len(entries))]
        expected_classes = dict.fromkeys(class_names,0)
        for name, count in zip((e["class"] for e in entries),visits):
            expected_classes[name] += count
        P._require(position==remainder and cursors==[v%p[2] for v,p in zip(visits,profiles)] and
            class_steps==expected_classes, "mixed teacher schedule replay differs from saved classes/cursors")
    for name, shape, role in (("bucket.meta.npy",(meta_width,),"continuation"),
            ("bucket.cursors.npy",(len(entries),),"continuation"),
            ("bucket.profiles.npy",(len(entries),3),"protected"),
            ("bucket.order.npy",(len(order),),"protected"),
            ("bucket.classes.npy",(len(entries),),"protected"), ("policy.seeds.npy",(2,),"protected")):
        add(name,"int64",shape,role)
    origin = _object(C._text(step/"latent_origin.json"))
    known = set(headers) | {"latent/"+name for name in L.FILES} | STATIC_FILES
    P._require(not any(p.is_symlink() for p in step.rglob("*")), "mixed source requires symlink-free representation")
    actual = {p.relative_to(step).as_posix() for p in step.rglob("*") if p.is_file()}
    return dict(format="mixed-bucket-source-feasibility-v2" if teacher else "mixed-bucket-source-feasibility-v1",
        proposed_training_state_abi=abi,
        gradient_counter_profile=GRADIENT,D=cfg.D,V=cfg.V,layers=cfg.NL,headers=headers,
        header_inventory_sha256=P.digest(headers),base_rule_domains=rules,embedding_u_steps=etrit[0],latent=latent,
        global_steps=global_steps,class_steps=class_steps,latent_offset=offset,
        next_schedule_position=position,bucket_cursors=cursors,seeds_i64_decimal=[str(v) for v in seeds],
        learning_rate_i64_decimal=str(lr),schedule_sha256=schedule_sha,historical_mapping_sha256=mapping_sha,
        data_profile_sha256=profile_sha,fixed_capture_profile=profile,logical_bucket_ids=[e["id"] for e in entries],
        bucket_metadata_version=meta_version,schedule_version=logical["version"],
        native_continuation_profile=f"logical-mixed-v{logical['version']}/bucket-meta-v{meta_version}",
        origin=origin,unclassified_source_files=sorted(actual-known),source_transition_state_verified=False,
        full_weight_hashes_checked=False,base_parameter_values_checked=False,base_parameter_binding_verified=False,
        donor_admission=False,browser_profile_verified=False,quality_established=False, **teacher_details)
