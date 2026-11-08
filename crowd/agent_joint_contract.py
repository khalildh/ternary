"""Source inventory feasibility for a NEW, unbound joint-bucket donor ABI.

No package/job admission, trainer, merger or browser registration is provided.
Large base arrays are inspected through headers only, never loaded/hashed here.
This cannot authenticate base weights or certify a source as a quality donor.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from crowd import agent_latent_state as L
from crowd import agent_package as P
from grow import core as G
from tern import intref_hybrid as H

PROPOSED_ABI = "integer-hybrid-joint-buckets-v1"


def _header(path, dtype, shape):
    P._require(path.is_file() and not path.is_symlink(), "missing/nonregular joint state: " + path.name)
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        P._require(version in ((1,0),(2,0)), "unsupported joint NPY header version")
        reader = np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
        actual, fortran, dt = reader(stream,max_header_size=65536)
        P._require(dt == np.dtype(dtype) and tuple(actual) == tuple(shape) and not fortran,
                   "joint dtype/shape/order mismatch: " + path.name)
        P._require(stream.tell()+math.prod(actual)*dt.itemsize == path.stat().st_size,
                   "joint array has trailing/truncated bytes: " + path.name)
    return dict(dtype=dt.str,shape=list(actual),size=path.stat().st_size)


def _small(path, dtype, shape):
    P._require(path.stat().st_size <= 131072, "joint metadata exceeds small-state bound")
    _header(path,dtype,shape)
    return np.load(path,allow_pickle=False)


def _text(path):
    P._require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1 << 20,
               "joint text metadata missing/oversized")
    return path.read_bytes()


def describe_checkpoint(step):
    """Describe native bucket state without granting NEW or legacy admission.

    Per-file byte hashes of the full base, portable skill assets, dataset receipts
    and the future physical mapping remain required. The header digest below is
    deliberately distinct from a package or full byte-inventory identity.
    """
    step = Path(step)
    P._require(step.is_dir() and not step.is_symlink(), "joint checkpoint directory required")
    P._require(not (step / "lora.npy").exists(), "joint bucket ABI does not admit LoRA")
    cfg_path = step / "cfg.npy"
    P._require(cfg_path.is_file() and not cfg_path.is_symlink() and cfg_path.stat().st_size <= 1024,
               "bounded explicit source cfg required")
    cfg_raw = np.load(cfg_path,allow_pickle=False)
    P._require(cfg_raw.dtype == np.dtype("int64") and cfg_raw.ndim == 1 and 8 <= len(cfg_raw) <= 24,
               "bounded explicit source cfg required")
    _header(cfg_path,"int64",cfg_raw.shape)
    cfg = G.load_cfg(step)
    P._require(cfg.V > 0 and cfg.D > 0 and cfg.NL > 0, "invalid base model dimensions")
    latent = L.inspect_state(step,dmodel=cfg.D,layers=cfg.NL)
    headers, rules = {}, {}

    def add(name,dtype,shape,role):
        headers[name] = dict(_header(step / name,dtype,shape),role=role)

    for name,rows,cols in H.mat_names(cfg):
        add(name+".npy","int16",(rows,cols),"learned")
        add(name+".e.npy","int64",(rows,),"protected" if name=="E" else "learned")
        add(name+".m.npy","int16",(rows,cols),"optimizer")
        for suffix in (".r2hi.npy",".r2lo.npy"):
            add(name+suffix,"int64",(rows,),"optimizer")
        add(name+".ct.npy","int64",(2,),"optimizer")
        ct = _small(step / (name+".ct.npy"),"int64",(2,)).tolist()
        P._require(0 <= ct[0] <= 2**32 and 0 <= ct[1] <= 2**53-1, "base rule metadata out of bounds")
        rules[name] = dict(bias_q32=ct[0],steps=ct[1])
    for name in H.gain_names(cfg):
        add(name+".npy","int64",(cfg.D,),"learned")
        add(name+".m.npy","int16",(1,cfg.D),"optimizer")
        for suffix in (".r2hi.npy",".r2lo.npy"):
            add(name+suffix,"int64",(1,),"optimizer")
        add(name+".ct.npy","int64",(2,),"optimizer")
        ct = _small(step / (name+".ct.npy"),"int64",(2,)).tolist()
        P._require(0 <= ct[0] <= 2**32 and 0 <= ct[1] <= 2**53-1, "gain rule metadata out of bounds")
        rules[name] = dict(bias_q32=ct[0],steps=ct[1])
    add("E.tacc.npy","int8",(cfg.V,cfg.D),"optimizer")
    add("E.tst.npy","int64",(7,),"optimizer")
    for name in ("E.tr2hi.npy","E.tr2lo.npy"):
        add(name,"int64",(1,),"optimizer")
    etrit = _small(step / "E.tst.npy","int64",(7,)).tolist()
    P._require(0 <= etrit[0] <= 2**53-1 and etrit[6]==5,"unsupported E U counter/fraction profile")

    schedule_bytes = _text(step / "schedule.json")
    schedule = json.loads(schedule_bytes)
    P.canonical(schedule)
    P._require(schedule.get("version")==1 and schedule.get("kind")=="exact-phase-schedule",
               "joint source requires native bucket schedule")
    entries, order = schedule["buckets"], schedule["order"]
    P._require(0 < len(entries) <= 256 and 0 < len(order) <= 4096,"joint schedule bounds")
    profiles, paths = [],[]
    for entry in entries:
        profile = [entry[k] for k in ("N","K","S")]
        P._require(all(type(v) is int for v in profile) and 0 < profile[0] <= 64
                   and profile[1] in (1,2) and profile[2] > 0,"joint exact bucket profile bounds")
        path = entry["path"]
        P._require(isinstance(path,str) and path and "\x00" not in path and P.SHA.fullmatch(entry["pin"]),
                   "joint logical path/pin invalid")
        profiles.append(profile);paths.append(path)
    P._require(all(type(v) is int and 0 <= v < len(entries) for v in order),"joint schedule index bounds")
    schedule_sha = hashlib.sha256(schedule_bytes).hexdigest()
    P._require(_text(step / "schedule.pin")==schedule_sha.encode()+b"\n","joint raw schedule pin differs")
    actual_profiles = _small(step / "bucket.profiles.npy","int64",(len(entries),3))
    actual_order = _small(step / "bucket.order.npy","int64",(len(order),))
    P._require(actual_profiles.tolist()==profiles and actual_order.tolist()==order,"joint schedule array binding differs")
    meta = _small(step / "bucket.meta.npy","int64",(7,)).tolist()
    seeds = _small(step / "policy.seeds.npy","int64",(2,)).tolist()
    cursors = _small(step / "bucket.cursors.npy","int64",(len(entries),)).tolist()
    version,phase,position,seed,lr,offset,base_seed = meta
    P._require(version==2 and 0 <= phase <= 2**53-1 and 0 <= position < len(order)
               and 0 <= offset <= 2**53-1 and 0 <= lr < 2**31,"joint continuation metadata invalid")
    P._require(seeds==[base_seed,seed] and str(seed)==str(_small(step / "latent/train.meta.npy","int64",(8,))[2]),
               "joint seed domains differ")
    P._require(latent["optimizer_steps"]==phase+offset,"joint latent/phase offset differs")
    P._require(all(0 <= cursor < profile[2] for cursor,profile in zip(cursors,profiles)),"joint bucket cursor out of bounds")
    for name,dtype,shape,role in (("bucket.meta.npy","int64",(7,),"continuation"),
            ("bucket.cursors.npy","int64",(len(entries),),"continuation"),
            ("bucket.profiles.npy","int64",(len(entries),3),"protected"),
            ("bucket.order.npy","int64",(len(order),),"protected"),
            ("policy.seeds.npy","int64",(2,),"protected")):
        add(name,dtype,shape,role)
    origin = json.loads(_text(step / "latent_origin.json"))
    P.canonical(origin)
    classified = set(headers) | {"cfg.npy","schedule.json","schedule.pin","latent_origin.json"}
    classified |= {"latent/"+n for n in L.FILES}
    actual = {p.relative_to(step).as_posix() for p in step.rglob("*") if p.is_file()}
    P._require(not any(p.is_symlink() for p in step.rglob("*")),"joint source symlink needs explicit materialization")
    return dict(format="joint-bucket-source-feasibility-v1",proposed_training_state_abi=PROPOSED_ABI,
        D=cfg.D,V=cfg.V,layers=cfg.NL,headers=headers,header_inventory_sha256=P.digest(headers),
        base_rule_domains=rules,embedding_u_steps=etrit[0],latent=latent,
        phase_steps=phase,latent_offset=offset,next_schedule_position=position,bucket_cursors=cursors,
        seeds_i64_decimal=[str(v) for v in seeds],schedule_sha256=schedule_sha,
        logical_bucket_paths=paths,absolute_bucket_paths_present=any(p.startswith("/") for p in paths),
        origin=origin,unclassified_source_files=sorted(actual-classified),
        full_weight_hashes_checked=False,base_parameter_values_checked=False,
        base_parameter_binding_verified=False,donor_admission=False,browser_profile_verified=False,
        quality_established=False)
