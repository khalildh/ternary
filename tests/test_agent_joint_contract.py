"""Joint inventory corruption fixtures; no training/admission/model-quality proof."""
import hashlib
import json

import numpy as np
import pytest

from crowd import agent_joint_contract as J
from tern import intref_hybrid as H
from test_agent_latent_state import state  # noqa: F401 -- native-v2 corruption fixture


@pytest.fixture
def checkpoint(state):
    c = H.Cfg(8,4,2,1,2,4,1,4)
    np.save(state / "cfg.npy",c.vec())
    for name,rows,cols in H.mat_names(c):
        np.save(state / (name+".npy"),np.zeros((rows,cols),np.int16))
        np.save(state / (name+".e.npy"),np.ones(rows,np.int64))
        np.save(state / (name+".m.npy"),np.zeros((rows,cols),np.int16))
        for suffix in (".r2hi.npy",".r2lo.npy"):
            np.save(state / (name+suffix),np.zeros(rows,np.int64))
        np.save(state / (name+".ct.npy"),np.array([0,0] if name=="E" else [2**32,9],np.int64))
    for name in H.gain_names(c):
        np.save(state / (name+".npy"),np.full(c.D,65536,np.int64))
        np.save(state / (name+".m.npy"),np.zeros((1,c.D),np.int16))
        for suffix in (".r2hi.npy",".r2lo.npy"):
            np.save(state / (name+suffix),np.zeros(1,np.int64))
        np.save(state / (name+".ct.npy"),np.array([2**32,9],np.int64))
    np.save(state / "E.tacc.npy",np.zeros((c.V,c.D),np.int8))
    np.save(state / "E.tst.npy",np.array([9,0,0,0,0,2**32,5],np.int64))
    for name in ("E.tr2hi.npy","E.tr2lo.npy"):
        np.save(state / name,np.zeros(1,np.int64))
    profiles = [[2,1,2],[3,2,1]]
    schedule = dict(version=1,kind="exact-phase-schedule",buckets=[
        dict(path=f"/fixture/source/bucket{i}",N=n,K=k,S=s,pin="a"*64)
        for i,(n,k,s) in enumerate(profiles)],order=[0,1,0])
    raw = (json.dumps(schedule)+"\n").encode()
    (state / "schedule.json").write_bytes(raw)
    (state / "schedule.pin").write_text(hashlib.sha256(raw).hexdigest()+"\n")
    np.save(state / "bucket.profiles.npy",np.array(profiles,np.int64))
    np.save(state / "bucket.order.npy",np.array(schedule["order"],np.int64))
    # A carried phase counter need not equal the new schedule's modulo cursor.
    np.save(state / "bucket.meta.npy",np.array([2,2,1,0,268435,0,7],np.int64))
    np.save(state / "policy.seeds.npy",np.array([7,0],np.int64))
    np.save(state / "bucket.cursors.npy",np.array([1,0],np.int64))
    (state / "latent_origin.json").write_text(json.dumps(dict(version=1,certificate_verified=False,
                                                            benefit="unestablished",source="fixture")))
    (state / "native_bundle.json").write_text('{"version":1,"tool_weights":"/fixture/unresolved"}')
    return state


def test_inventory_keeps_class_specific_counters_and_is_never_admission(checkpoint,monkeypatch):
    load = np.load
    loaded = []
    def bounded_load(path,*args,**kwargs):
        loaded.append(str(path))
        return load(path,*args,**kwargs)
    monkeypatch.setattr(np,"load",bounded_load)
    r = J.describe_checkpoint(checkpoint)
    assert r["base_rule_domains"]["E"]["steps"]==0
    assert r["base_rule_domains"]["gf"]["steps"]==r["embedding_u_steps"]==9
    assert r["latent"]["optimizer_steps"]==r["phase_steps"]==2
    assert r["next_schedule_position"]==1 and r["bucket_cursors"]==[1,0]
    assert r["seeds_i64_decimal"]==["7","0"]
    assert r["absolute_bucket_paths_present"] and "native_bundle.json" in r["unclassified_source_files"]
    assert not any(r[k] for k in ("full_weight_hashes_checked","base_parameter_values_checked",
                                  "base_parameter_binding_verified","donor_admission","browser_profile_verified",
                                  "quality_established"))
    assert str(checkpoint / "E.npy") not in loaded and str(checkpoint / "gf.npy") not in loaded


@pytest.mark.parametrize("change", ["wrong-dtype","trailing","fortran","negative-rule",
                                    "seed","offset","schedule-bytes","profiles","cursor","lora","cfg-parent"])
def test_corrupt_or_unbound_continuation_is_refused(checkpoint,change):
    if change=="wrong-dtype":
        np.save(checkpoint / "E.tacc.npy",np.zeros((8,4),np.int16))
    elif change=="trailing":
        with (checkpoint / "E.npy").open("ab") as stream:
            stream.write(b"unmodeled state")
    elif change=="fortran":
        path=checkpoint / "0.qkv.m.npy"
        np.save(path,np.asfortranarray(np.load(path)))
    elif change=="negative-rule":
        np.save(checkpoint / "gf.ct.npy",np.array([0,-1],np.int64))
    elif change=="seed":
        np.save(checkpoint / "policy.seeds.npy",np.array([7,1],np.int64))
    elif change=="offset":
        meta=np.load(checkpoint / "bucket.meta.npy");meta[5]=1
        np.save(checkpoint / "bucket.meta.npy",meta)
    elif change=="schedule-bytes":
        with (checkpoint / "schedule.json").open("ab") as stream:
            stream.write(b" ")
    elif change=="profiles":
        profiles=np.load(checkpoint / "bucket.profiles.npy");profiles[0,0]=3
        np.save(checkpoint / "bucket.profiles.npy",profiles)
    elif change=="cursor":
        np.save(checkpoint / "bucket.cursors.npy",np.array([2,0],np.int64))
    elif change=="lora":
        np.save(checkpoint / "lora.npy",np.zeros(1,np.int64))
    else:
        (checkpoint / "cfg.npy").rename(checkpoint.parent / "cfg.npy")
    with pytest.raises((ValueError,FileNotFoundError)):
        J.describe_checkpoint(checkpoint)


def test_header_digest_is_not_a_parameter_byte_identity(checkpoint):
    before=J.describe_checkpoint(checkpoint)
    value=np.load(checkpoint / "E.npy");value[0,0]=256
    np.save(checkpoint / "E.npy",value)
    after=J.describe_checkpoint(checkpoint)
    assert after["header_inventory_sha256"]==before["header_inventory_sha256"]
    assert not after["full_weight_hashes_checked"] and not after["base_parameter_binding_verified"]
    assert not after["donor_admission"]
