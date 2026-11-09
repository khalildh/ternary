"""Tiny mixed-v4 representation fixtures; no training, browser or admission proof."""
import hashlib
import json

import numpy as np
import pytest

from crowd import agent_joint_contract as C
from crowd import agent_mixed_contract as M
from crowd import agent_package as P
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


def pinned(path, value, pin_name):
    raw = P.canonical(value)+b"\n"
    path.write_bytes(raw)
    (path.parent/pin_name).write_text(hashlib.sha256(raw).hexdigest()+"\n")


@pytest.fixture
def mixed(checkpoint):
    profiles = [[4,0,2],[3,0,1],[2,1,2]]
    entries = [dict(id=f"bucket-{i}", **{"class":name}, state_encoding=("dense_committed" if i==2 else "implicit_zero"),
                    N=n,K=k,S=s,pin="a"*64)
               for i, (name,(n,k,s)) in enumerate(zip(M.CLASSES,profiles))]
    logical = dict(version=3,kind="exact-phase-mixed-schedule",training_profile=M.ABI,
        gradient_counter_profile=M.GRADIENT,dataset_canonical_sha256="b"*64,buckets=entries,order=[0,1,2,0])
    pinned(checkpoint/"schedule.json",logical,"schedule.pin")
    mapping = dict(version=1,kind="exact-phase-physical-mapping",
        logical_schedule_sha256=(checkpoint/"schedule.pin").read_text().strip(),
        buckets=[dict(id=e["id"],path=f"historical-unavailable/{i}") for i,e in enumerate(entries)])
    pinned(checkpoint/"schedule.mapping.json",mapping,"schedule.mapping.pin")
    data = dict(version=1,kind="exact-phase-mixed-data-profile",renderer_sha256="1"*64,
        tokenizer_sha256="2"*64,package_sha256="3"*64,runtime_sha256="4"*64,operator_sha256="5"*64,
        latent_think_id=7)
    pinned(checkpoint/"dataset.profile.json",data,"dataset.profile.pin")
    np.save(checkpoint/"bucket.profiles.npy",np.array(profiles,np.int64))
    np.save(checkpoint/"bucket.classes.npy",np.array([0,1,2],np.int64))
    np.save(checkpoint/"bucket.order.npy",np.array(logical["order"],np.int64))
    np.save(checkpoint/"bucket.meta.npy",np.array([4,5,1,0,268435,0,7,2,1,2],np.int64))
    np.save(checkpoint/"bucket.cursors.npy",np.array([1,0,1],np.int64))
    return checkpoint


def test_mixed_domains_are_distinct_and_no_historical_data_is_opened(mixed,monkeypatch):
    original = np.load
    loaded = []
    def observe(path,*args,**kwargs):
        loaded.append(str(path))
        return original(path,*args,**kwargs)
    monkeypatch.setattr(np,"load",observe)
    result = M.describe_checkpoint(mixed)
    assert result["global_steps"]==5 and result["latent"]["optimizer_steps"]==2
    assert result["class_steps"]==dict(language_sft=2,skill_sft=1,actor_phase=2)
    assert result["embedding_u_steps"]==9 and result["base_rule_domains"]["E"]["steps"]==0
    assert result["base_rule_domains"]["gf"]["steps"]==9
    assert result["next_schedule_position"]==1 and result["bucket_cursors"]==[1,0,1]
    assert result["fixed_capture_profile"]["package_sha256"]=="3"*64
    assert result["gradient_counter_profile"]==M.GRADIENT
    assert str(mixed/"E.npy") not in loaded and str(mixed/"gf.npy") not in loaded
    assert not any("historical-unavailable" in path for path in loaded)
    for key in ("source_transition_state_verified","full_weight_hashes_checked","base_parameter_values_checked",
                "base_parameter_binding_verified","donor_admission","browser_profile_verified","quality_established"):
        assert result[key] is False


def test_current_and_positive_only_contracts_do_not_acquire_each_others_profile(mixed,checkpoint):
    with pytest.raises(ValueError):
        C.describe_checkpoint(mixed)
    raw = (mixed/"schedule.json").read_bytes()
    logical = json.loads(raw);logical["version"]=2
    pinned(mixed/"schedule.json",logical,"schedule.pin")
    with pytest.raises(ValueError,match="unsupported mixed logical profile"):
        M.describe_checkpoint(mixed)


def test_ordinary_class_visits_retain_a_carried_latent_offset(mixed):
    before = P._files(mixed/"latent")
    np.save(mixed/"bucket.meta.npy",np.array([4,5,1,0,268435,2,7,3,2,0],np.int64))
    result = M.describe_checkpoint(mixed)
    assert result["latent_offset"]==2 and result["class_steps"]["actor_phase"]==0
    assert result["latent"]["optimizer_steps"]==2 and P._files(mixed/"latent")==before


def make_ordinary_zero_latent(source):
    """Synthetic fixture only; metadata edits never certify a native transition."""
    logical=json.loads((source/"schedule.json").read_text())
    logical["buckets"][2].update({"class":"skill_sft","K":0,"state_encoding":"implicit_zero"})
    pinned(source/"schedule.json",logical,"schedule.pin")
    mapping=json.loads((source/"schedule.mapping.json").read_text())
    mapping["logical_schedule_sha256"]=(source/"schedule.pin").read_text().strip()
    pinned(source/"schedule.mapping.json",mapping,"schedule.mapping.pin")
    np.save(source/"bucket.profiles.npy",np.array([[4,0,2],[3,0,1],[2,0,2]],np.int64))
    np.save(source/"bucket.classes.npy",np.array([0,1,1],np.int64))
    np.save(source/"bucket.meta.npy",np.array([4,5,1,0,268435,0,7,3,2,0],np.int64))
    latent=source/"latent";meta=np.load(latent/"meta.npy");meta[[3,6,7]]=0
    np.save(latent/"meta.npy",meta)
    np.save(latent/"trit.meta.npy",np.array([0,0,0,0,0,0,5,0,0,0],np.int64))
    np.save(latent/"train.meta.npy",np.array([2,0,0,0,0,0,1,1],np.int64))
    description=json.loads((latent/"latent.json").read_text())
    description.update(trained=False,training_steps=0,effective_updates=0)
    (latent/"latent.json").write_text(json.dumps(description))


def test_all_K0_schedule_with_zero_latent_updates_is_supported(mixed):
    make_ordinary_zero_latent(mixed)
    before=P._files(mixed/"latent")
    description=M.describe_checkpoint(mixed)
    assert description["global_steps"]==5 and description["class_steps"]==dict(language_sft=3,skill_sft=2,actor_phase=0)
    assert description["latent"]["optimizer_steps"]==description["latent_offset"]==0
    assert description["embedding_u_steps"]==9 and P._files(mixed/"latent")==before


@pytest.mark.parametrize("fault",["global-sum","negative-class","latent-offset","cursor","classes","profiles",
                                  "seeds","meta-shape","stale-logical","stale-profile","gradient","K0-actor",
                                  "mapping-duplicate","mapping-parent","mapping-logical","THINK","unknown-profile"])
def test_malformed_or_mismatched_mixed_source_is_rejected(mixed,fault):
    if fault in ("global-sum","negative-class","latent-offset","meta-shape"):
        meta=np.load(mixed/"bucket.meta.npy")
        if fault=="global-sum":meta[1]+=1
        elif fault=="negative-class":meta[7]=-1
        elif fault=="latent-offset":meta[5]+=1
        else:meta=meta[:-1]
        np.save(mixed/"bucket.meta.npy",meta)
    elif fault=="cursor":np.save(mixed/"bucket.cursors.npy",np.array([2,0,1],np.int64))
    elif fault=="classes":np.save(mixed/"bucket.classes.npy",np.array([0,2,1],np.int64))
    elif fault=="profiles":np.save(mixed/"bucket.profiles.npy",np.array([[4,0,2],[3,0,1],[3,1,2]],np.int64))
    elif fault=="seeds":np.save(mixed/"policy.seeds.npy",np.array([7,1],np.int64))
    elif fault.startswith("stale-"):
        name="schedule.json" if fault=="stale-logical" else "dataset.profile.json"
        with (mixed/name).open("ab") as stream:stream.write(b" ")
    elif fault in ("gradient","K0-actor"):
        value=json.loads((mixed/"schedule.json").read_text())
        if fault=="gradient":value["gradient_counter_profile"]="ordinary_hybrid_session_v1"
        else:value["buckets"][2]["K"]=0
        pinned(mixed/"schedule.json",value,"schedule.pin")
    elif fault.startswith("mapping-"):
        value=json.loads((mixed/"schedule.mapping.json").read_text())
        if fault=="mapping-duplicate":value["buckets"][1]=value["buckets"][0].copy()
        elif fault=="mapping-parent":value["buckets"][0]["path"]="../borrowed"
        else:value["logical_schedule_sha256"]="f"*64
        pinned(mixed/"schedule.mapping.json",value,"schedule.mapping.pin")
    else:
        value=json.loads((mixed/"dataset.profile.json").read_text())
        if fault=="THINK":value["latent_think_id"]=8
        else:value["serving_authority"]=True
        pinned(mixed/"dataset.profile.json",value,"dataset.profile.pin")
    with pytest.raises(ValueError):
        M.describe_checkpoint(mixed)


def test_base_header_identity_is_separate_from_weight_and_source_identity(mixed):
    before = M.describe_checkpoint(mixed)
    value = np.load(mixed/"E.npy");value[0,0]=256
    np.save(mixed/"E.npy",value)
    after = M.describe_checkpoint(mixed)
    assert before["header_inventory_sha256"]==after["header_inventory_sha256"]
    assert after["full_weight_hashes_checked"] is False


def test_positive_only_source_is_not_a_mixed_source(checkpoint):
    with pytest.raises(ValueError):
        M.describe_checkpoint(checkpoint)


def make_teacher_profile(source, *, long_order=False):
    logical = json.loads((source/"schedule.json").read_bytes())
    logical.update(version=4, training_profile=M.TEACHER_ABI)
    logical["buckets"].append(dict(id="teacher-first", **{"class":"teacher_phase"},
        state_encoding="implicit_zero", N=5, K=2, S=3, pin="c"*64))
    logical["order"] = [3,1,3,0] + ([0,2] * 100173 if long_order else [2])
    pinned(source/"schedule.json",logical,"schedule.pin")
    mapping = json.loads((source/"schedule.mapping.json").read_bytes())
    mapping["logical_schedule_sha256"] = (source/"schedule.pin").read_text().strip()
    mapping["buckets"].append(dict(id="teacher-first",path="historical-unavailable/teacher"))
    pinned(source/"schedule.mapping.json",mapping,"schedule.mapping.pin")
    np.save(source/"bucket.profiles.npy",np.array([[e[k] for k in ("N","K","S")] for e in logical["buckets"]],np.int64))
    np.save(source/"bucket.order.npy",np.array(logical["order"],np.int64))
    np.save(source/"bucket.classes.npy",np.array([0,1,2,3],np.int64))
    np.save(source/"bucket.meta.npy",np.array([5,4,4,0,34635,0,7,1,1,0,2,268435],np.int64))
    np.save(source/"bucket.cursors.npy",np.array([1,0,0,2],np.int64))
    (source/"policy.json").write_text(json.dumps(dict(version=5,kind="experimental_mixed_policy",
        training_profile=M.TEACHER_ABI,optimizer_restart=False,source="/unavailable/learner",
        source_inventory_sha256="d"*64,benefit="unestablished")))


def test_teacher_representation_exact_long_order_and_independent_clocks(mixed):
    make_teacher_profile(mixed,long_order=True)
    raw = (mixed/"schedule.json").read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError,match="unsupported mixed logical profile"):
        M.validate_logical(raw,expected_sha256=pin)
    assert len(M.validate_logical(raw,expected_sha256=pin,
        expected_training_state_abi=M.TEACHER_ABI)["order"])==200350
    before = P._files(mixed)
    result = M.describe_checkpoint(mixed)
    assert result["schedule_sha256"]==pin
    assert result["schedule_version"]==4 and result["bucket_metadata_version"]==5
    assert result["proposed_training_state_abi"]==M.TEACHER_ABI
    assert result["learning_rate_i64_decimal"]=="34635" and result["learning_rate_peak_i64_decimal"]=="268435"
    assert result["class_steps"]==dict(language_sft=1,skill_sft=1,actor_phase=0,teacher_phase=2)
    assert result["latent"]["optimizer_steps"]==2 and result["embedding_u_steps"]==9
    assert result["base_rule_domains"]["E"]["steps"]==0
    assert result["headers"]["bucket.order.npy"]["shape"]==[200350]
    assert not any(result[k] for k in ("donor_admission","browser_profile_verified","quality_established"))
    assert P._files(mixed)==before


@pytest.mark.parametrize("fault",["wrong-version","v4-width","teacher-class","teacher-cursor","teacher-position",
                                  "teacher-encoding","teacher-n","teacher-k","lr-peak","policy-abi"])
def test_teacher_representation_rejects_cross_version_and_inconsistent_carry(mixed,fault):
    make_teacher_profile(mixed)
    if fault in ("teacher-encoding","teacher-n","teacher-k"):
        path=mixed/"schedule.json";logical=json.loads(path.read_bytes())
        key,value={"teacher-encoding":("state_encoding","dense_committed"),"teacher-n":("N",4),"teacher-k":("K",0)}[fault]
        logical["buckets"][-1][key]=value
        pinned(path,logical,"schedule.pin")
    elif fault=="policy-abi":
        path=mixed/"policy.json";policy=json.loads(path.read_bytes())
        policy["training_profile"]=M.ABI;path.write_text(json.dumps(policy))
    elif fault=="teacher-cursor":
        np.save(mixed/"bucket.cursors.npy",np.array([1,0,0,1],np.int64))
    else:
        path=mixed/"bucket.meta.npy";meta=np.load(path)
        if fault=="wrong-version":meta[0]=4
        if fault=="v4-width":meta=meta[:10]
        if fault=="teacher-class":meta[9],meta[10]=1,1  # preserves both global and total U
        if fault=="teacher-position":meta[2]=3
        if fault=="lr-peak":meta[11]=34634
        np.save(path,meta)
    with pytest.raises(ValueError):
        M.describe_checkpoint(mixed)
