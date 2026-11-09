"""Byte/schema inspection for exact mixed jobs; producer trust stays external.

Structural zero-state/actor declarations are checked here, never promoted into
evidence of genuine capture. Large collections require the resource owner's
explicit hash/read budget, just like their source packages.
"""
import json
from pathlib import Path

import numpy as np

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_mixed_contract as M
from tfs import ordinary_k0 as O

LOGICAL = "schedule.logical.json"
MAPPING = "schedule.mapping.json"
PROFILE = "dataset.profile.json"
AUX = ("bucket.pin","producer_windows.jsonl","producer_summary.json")


def _json(path):
    P._require(path.stat().st_size<=8388608,"mixed metadata exceeds per-file budget")
    value = json.loads(path.read_text(),object_pairs_hook=J._unique_object)
    P.canonical(value)
    return value


def _array(path, dtype, shape):
    P._require(path.stat().st_size<=8388608,"mixed array exceeds per-file budget")
    C._header(path,dtype,shape)
    with path.open("rb") as stream:
        lead=stream.read(12);offset=10 if lead[6]==1 else 12
        count=int.from_bytes(lead[8:offset],"little")
        P._require(0<count<=2048,"mixed native NPY header bound")
        stream.seek(offset)
        P._require(("'descr': '"+dtype+"'").encode() in stream.read(count),"mixed native NPY dtype encoding")
    return np.load(path,allow_pickle=False,mmap_mode="r")


def source_decoder(source):
    """Mirror the fixed-file defaults used by latent_phase_io.configure."""
    from grow import core as G
    source=Path(source);cfg=G.load_cfg(source)
    def values(name,default):
        path=source/name
        if not path.exists():return default
        return C._small(path,"int64",(len(default),)).tolist()
    q=values("qlevels.npy",[0])[0];rope=values("ropeint.npy",[1])[0]
    yarn=values("rope.npy",[0,0])
    return dict(query_levels=q,rope_int=rope,trained_T0=yarn[0],yarn_length=yarn[1],probability_bits=15,KVQ=cfg.KVQ)


def _decoder(value, expected):
    P._require(isinstance(value,dict) and set(value)==set(expected) and
        all(type(value[k]) is int and value[k]==v for k,v in expected.items()),"mixed decoder profile differs")


def _ordinary(directory, entry, package, profile, decoder, tokens, targets):
    P._require(not any((directory/name).exists() for name in
        ("ledger.npy","initial_z.npy","phase_metadata.jsonl","phase_manifest.json")),
        "ordinary mixed bucket contains dense/actor state")
    manifest=_json(directory/"sft_manifest.json")
    P._require(isinstance(manifest,dict) and set(manifest)==O.MANIFEST_KEYS,"ordinary mixed manifest fields differ")
    expected=dict(version=1,kind="ordinary-zero-state-sft-bucket",split="train",
        **{"class":entry["class"]},N=entry["N"],K=0,S=entry["S"],D=package["profile"]["D"],
        V=package["profile"]["V"],state_encoding="implicit_zero",certified_zero_history=True,
        successful_latent_steps=0,latent_think_id=profile["latent_think_id"])
    for key,value in expected.items():
        P._require(type(manifest[key]) is type(value) and manifest[key]==value,"ordinary mixed manifest binding differs")
    for key in O.FIVE:
        M._pin(manifest[key]);P._require(manifest[key]==profile[key],"mixed capture-profile pin differs")
    M._pin(manifest["source_sha256"]);_decoder(manifest["decoder_profile"],decoder)
    think=profile["latent_think_id"]
    P._require(not np.any(tokens==think) and not np.any(targets==think),"ordinary mixed bucket contains latent THINK")
    sidecar=directory/"sft_metadata.jsonl"
    P._require(sidecar.stat().st_size<=8388608,"ordinary mixed sidecar exceeds per-file budget")
    rows=[json.loads(line,object_pairs_hook=J._unique_object) for line in sidecar.read_text().splitlines() if line.strip()]
    P._require(len(rows)==entry["S"],"ordinary mixed metadata row count differs")
    n=entry["N"]
    for index,row in enumerate(rows):
        P.canonical(row)
        P._require(isinstance(row,dict) and set(row)==O.ROW_KEYS,"ordinary mixed row fields differ")
        P._require(type(row["index"]) is int and row["index"]==index and
            type(row["successful_latent_steps"]) is int and row["successful_latent_steps"]==0 and
            row["initial_state"]=="zero" and isinstance(row["document_id"],str) and row["document_id"],
            "ordinary mixed row state/identity differs")
        M._pin(row["document_sha256"])
        span=row["span"]
        P._require(isinstance(span,list) and len(span)==2 and all(type(v) is int for v in span) and
            span[0]>=0 and span[1]-span[0]==n+1,"ordinary mixed document span differs")
        origins,masks=row["origin"],row["mask"]
        P._require(isinstance(origins,list) and isinstance(masks,list) and len(origins)==len(masks)==n and
            all(v in ("policy","prompt","runtime","tool") for v in origins) and
            all(type(v) is int and v in (0,1) for v in masks),"ordinary mixed origin/mask values differ")
        expected_mask=np.asarray([v=="policy" for v in origins])
        P._require(np.array_equal(expected_mask,np.asarray(masks,dtype=bool)) and
            np.array_equal(expected_mask,targets[index,0]>=0) and np.any(expected_mask),
            "ordinary mixed policy/forced mask differs")
        P._require(np.all((~expected_mask[:-1]) | (targets[index,0,:-1]==tokens[index,1:])),
                   "ordinary mixed next-token alignment differs")


def _actor(directory, entry, package, decoder):
    P._require(not any((directory/name).exists() for name in ("sft_metadata.jsonl","sft_manifest.json")),
               "actor mixed bucket contains ordinary sidecars")
    manifest=_json(directory/"phase_manifest.json")
    P._require(isinstance(manifest,dict),"actor mixed manifest must be an object")
    expected=dict(version=2,kind="actor-authorized-phase-bucket",split="train",N=entry["N"],K=entry["K"],
        S=entry["S"],D=package["profile"]["D"],authorization_captured=True,
        source_profile_hidden_parity=True,full_other_buffer_parity=True)
    P._require(all(type(manifest.get(k)) is type(v) and manifest[k]==v for k,v in expected.items()),
               "actor mixed structural declarations differ")
    _decoder(manifest.get("decoder_profile"),decoder)
    P._require((directory/"phase_metadata.jsonl").is_file(),"actor mixed metadata witness absent")


def inspect_inputs(root, package, *, expected_decoder, max_input_bytes=32<<20):
    """Inspect one unchanged logical schedule under a new physical mapping.

    Returns byte identities and structural checks only. An independently trusted
    producer verifier must establish origin, zero history, authorization and split
    provenance before a job can be admitted even as an experimental candidate.
    """
    root=Path(root);J._size_bound([root],max_input_bytes)
    logical_raw=C._text(root/LOGICAL);logical_pin=P.J.sha256_bytes(logical_raw)
    logical=M.validate_logical(logical_raw,expected_sha256=logical_pin)
    P._require(logical_pin==package["profile"]["schedule_sha256"],"mixed continuation logical schedule changed")
    mapping_raw=C._text(root/MAPPING);mapping_pin=P.J.sha256_bytes(mapping_raw)
    mapping=M.validate_historical_mapping(mapping_raw,logical=logical,logical_sha256=logical_pin)
    profile_raw=C._text(root/PROFILE);profile_pin=P.J.sha256_bytes(profile_raw)
    P._require(profile_pin==package["profile"]["data_profile_sha256"],"mixed data profile changed")
    profile=_json(root/PROFILE)
    P._require(profile==package["profile"]["fixed_capture_profile"],"mixed fixed capture profile differs")
    P._require(profile["tokenizer_sha256"]==package["files"]["tokenizer.json"]["sha256"],
               "mixed capture tokenizer differs from learner tokenizer bytes")
    locations={entry["id"]:entry["path"] for entry in mapping["buckets"]}
    names={LOGICAL,MAPPING,PROFILE};buckets=[]
    d,v=package["profile"]["D"],package["profile"]["V"]
    for entry in logical["buckets"]:
        prefix=locations[entry["id"]];directory=root/prefix
        n,k,s=entry["N"],entry["K"],entry["S"]
        tokens=_array(directory/"tokens.npy","<i8",(s,n))
        targets=_array(directory/"targets.npy","<i8",(s,k+1,n))
        P._require(np.min(tokens)>=0 and np.max(tokens)<v and np.min(targets)>=-1 and np.max(targets)<v and
            np.any(targets>=0),"mixed token/target bounds or all-masked data")
        if entry["class"]=="actor_phase":
            _array(directory/"ledger.npy","<i4",(s,n,d));_array(directory/"initial_z.npy","<i4",(s,d))
            _actor(directory,entry,package,expected_decoder)
        else:_ordinary(directory,entry,package,profile,expected_decoder,tokens,targets)
        for name in O.SLOTS+AUX:
            path=directory/name
            if path.exists():
                P._require(path.stat().st_size<=8388608,"mixed bucket member exceeds per-file budget")
                names.add(prefix+"/"+name)
        pin=O.content_pin(directory,entry["class"],entry["state_encoding"])
        P._require(pin==entry["pin"],"mixed bucket content pin differs")
        if (directory/"bucket.pin").exists():
            P._require((directory/"bucket.pin").read_bytes()==(pin+"\n").encode(),"mixed bucket sidecar pin differs")
        buckets.append(dict(id=entry["id"],**{"class":entry["class"]},N=n,K=k,S=s,pin=pin))
    files=P._files(root)
    P._require(set(files)==names,"mixed inputs contain missing/unrecognized files")
    return dict(logical_schedule_sha256=logical_pin,mapping_sha256=mapping_pin,data_profile_sha256=profile_pin,
        dataset_canonical_sha256=logical["dataset_canonical_sha256"],decoder_profile=expected_decoder,
        buckets=buckets,files=files,inventory_sha256=P.digest(files),
        producer_authorization_verified=False)
