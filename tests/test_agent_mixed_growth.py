"""Tiny reference growth fixtures; no native binding or capacity claim."""
import json
import shutil

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_mixed_contract as C
from crowd import agent_mixed_growth as M
from crowd import agent_mixed_jobs as W
from crowd import agent_mixed_package as S
from grow import core as G
from tern import intref_hybrid as H
from test_agent_mixed_package import inputs  # noqa: F401
from test_agent_mixed_jobs import job_case  # noqa: F401
from test_agent_mixed_contract import mixed, pinned  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


def package_raw(raw,out,options):
    return S.create_source_package(raw,out,expected_source_inventory_sha256=P.digest(P._files(raw)),
        protected_source_files=C.describe_checkpoint(raw)["unclassified_source_files"],**options)


@pytest.fixture
def growth_case(inputs,tmp_path):
    raw,options=inputs
    cfg=H.Cfg(8,4,2,1,2,4,1,4,127,0,4,2)
    np.save(raw/"cfg.npy",cfg.vec())
    np.save(raw/"groups.npy",np.repeat(np.arange(2,dtype=np.int64),4))
    np.save(raw/"window.npy",np.array([1,2,3],np.int64))
    emb=np.array([[1,1,0,-1],[1,0,-1,1],[-1,1,0,1],[0,-1,1,1],
                  [1,-1,1,0],[-1,0,1,-1],[0,1,-1,1],[1,1,1,1]],np.int16)*256
    np.save(raw/"E.npy",emb);np.save(raw/"E.e.npy",np.full(8,1<<26,np.int64))
    G.write(str(raw),"grp",G.Ten(emb[:2],np.full(2,1<<26,np.int64)).fresh())
    for name in ("0.qkv","1.qkv","0.xy","1.xy","0.o","1.o","0.C","1.C"):
        path=raw/(name+".npy");value=np.load(path)
        value[:,0]=256;np.save(path,value)
        scale=raw/(name+".e.npy");np.save(scale,np.full(value.shape[0],1<<16,np.int64))
    source=tmp_path/"source-package"
    opts={k:v for k,v in options.items() if k not in ("protected_source_files","expected_source_inventory_sha256")}
    a=package_raw(raw,source,opts)
    probes=dict(tokens=[[0,1,2,3],[1,4,5,0]],reason_steps_after=[[1,0,2,1],[0,1,0,2]])
    receipt=dict(evidence_class="fixture",agent_id="selected-sort-specialist",source_package_id=a["package_id"],
        workload_sha256="d"*64,verifier_sha256="e"*64,hypothesis="tiny append-only capacity fixture",
        routing_control_sha256="1"*64,data_coverage_sha256="2"*64,invocation_control_sha256="3"*64)
    plan=M.make_plan(agent_id=receipt["agent_id"],source_package_id=a["package_id"],workload_sha256=receipt["workload_sha256"],
        probes_sha256=P.digest(probes),additional_layers=1,matched_updates=2,
        capacity_receipt_sha256=P.digest(receipt),capacity_verifier_sha256=receipt["verifier_sha256"])
    return source,a,plan,receipt,probes


def create(case,out):
    source,_,plan,receipt,_=case
    return M.create_candidate(source,out,plan,expected_plan_id=plan["plan_id"],capacity_receipt=receipt,
                              capacity_verifier=lambda _p,r:r==receipt)


def test_append_keeps_every_old_state_byte_and_exact_grouped_latent_probes(growth_case,tmp_path):
    source,a,plan,_,probes=growth_case;candidate=tmp_path/"grown";before=P._files(source)
    b,receipt=create(growth_case,candidate)
    assert receipt["source_layers"]==2 and receipt["candidate_layers"]==3
    assert receipt["structural_changes"]==["cfg.npy","window.npy"] and receipt["capacity_evidence_class"]=="fixture"
    assert receipt["carried_mixed_state_preserved"] and receipt["protected_interfaces_preserved"]
    assert not receipt["native_rebind_verified"] and not receipt["serving_authority"]
    for name in set(a["files"])-{"cfg.npy","window.npy"}:
        assert b["files"][name]==a["files"][name]
        assert (source/name).read_bytes()==(candidate/name).read_bytes()
    assert np.load(candidate/"window.npy").tolist()==[1,2,3,3]
    assert not np.any(np.load(candidate/"2.o.npy")) and not np.any(np.load(candidate/"2.C.npy"))
    assert np.any(np.load(candidate/"2.qkv.npy")) and np.load(candidate/"2.o.ct.npy").tolist()==[0,0]
    assert b["continuation"]["latent_u_steps"]==2 and b["continuation"]["embedding_u_steps"]==9
    assert b["continuation"]["bucket_cursors"]==a["continuation"]["bucket_cursors"]
    words,groups=G.scores(source,np.asarray(probes["tokens"],np.int64))
    assert np.any(words) and np.any(groups)
    checked=M.verify_reference_probes(source,candidate,plan,probes,expected_plan_id=plan["plan_id"],expected_candidate_id=b["package_id"])
    assert checked["initial_reference_probes_verified"] and checked["grouped_scores_checked"] and checked["original_layer_cache_checked"]
    assert checked["nonzero_latent_state_observed"]
    assert checked["probe_tokens"]==8 and checked["supplied_reason_steps"]==7 and not checked["learned_actions_verified"]
    assert not checked["quality_promoted"] and not checked["capacity_benefit_measured"]
    assert P._files(source)==before


@pytest.mark.parametrize("fault",["not-verified","wrong-plan","missing-routing","out-exists"])
def test_predeclared_controls_and_owned_destination_are_required(growth_case,tmp_path,fault):
    source,_,plan,receipt,_=growth_case;out=tmp_path/"refused";expected=plan["plan_id"];verifier=lambda *_:True
    if fault=="not-verified":verifier=lambda *_:False
    elif fault=="wrong-plan":expected="f"*64
    elif fault=="missing-routing":receipt={k:v for k,v in receipt.items() if k!="routing_control_sha256"}
    else:out.mkdir();(out/"preserve").write_text('existing')
    with pytest.raises(ValueError):
        M.create_candidate(source,out,plan,expected_plan_id=expected,capacity_receipt=receipt,capacity_verifier=verifier)
    if fault=="out-exists":assert (out/"preserve").read_text()=='existing'
    else:assert not out.exists()


@pytest.mark.parametrize("fault",["latent","cursor","window","old-clock","new-clock","new-output","runtime"])
def test_valid_rehashed_candidate_cannot_change_growth_protected_state(growth_case,tmp_path,fault):
    source,a,plan,_,_=growth_case;candidate=tmp_path/"grown"
    b,_=create(growth_case,candidate)
    raw=tmp_path/"modified-raw";shutil.copytree(candidate,raw,ignore=shutil.ignore_patterns(P.MANIFEST))
    caps=json.loads(json.dumps(b["capabilities"]))
    if fault=="latent":name,index,value="latent/lat.npy",(0,1),-256
    elif fault=="cursor":name,index,value="bucket.cursors.npy",0,0
    elif fault=="window":name,index,value="window.npy",1,3
    elif fault=="old-clock":name,index,value="0.o.ct.npy",1,10
    elif fault=="new-clock":name,index,value="2.o.ct.npy",1,1
    elif fault=="new-output":name,index,value="2.o.npy",(0,0),256
    else:
        name=None;path=raw/"runtime/actor.bin";path.write_bytes(b"other runtime")
        caps["asset_pins"]["runtime/actor.bin"]=P.J.file_sha(path)
    if name is not None:
        path=raw/name;arr=np.load(path);arr[index]=value;np.save(path,arr)
    other=tmp_path/"repinned"
    manifest=package_raw(raw,other,dict(capabilities=caps,replay_pins=a["replay_pins"],evaluation_pins=a["evaluation_pins"]))
    with pytest.raises(ValueError,match="growth|appended layer"):
        M.validate_structure(source,other,plan,expected_plan_id=plan["plan_id"],expected_candidate_id=manifest["package_id"])


def test_probe_content_cannot_be_swapped_after_growth(growth_case,tmp_path):
    source,_,plan,_,probes=growth_case;candidate=tmp_path/"grown";b,_=create(growth_case,candidate)
    altered=dict(tokens=probes["tokens"],reason_steps_after=[[0]*4,[0]*4])
    with pytest.raises(ValueError,match="frozen pin"):
        M.verify_reference_probes(source,candidate,plan,altered,expected_plan_id=plan["plan_id"],expected_candidate_id=b["package_id"])


def test_matched_jobs_preserve_exact_training_visits_and_refuse_budget_mismatch(job_case,tmp_path):
    source,data,_,a,opts,baseline_job=job_case
    capacity=dict(evidence_class="fixture",agent_id="growth-pair-fixture",source_package_id=a["package_id"],
        workload_sha256="d"*64,verifier_sha256="e"*64,hypothesis="fixture matched growth pair",
        routing_control_sha256="1"*64,data_coverage_sha256="2"*64,invocation_control_sha256="3"*64)
    plan=M.make_plan(agent_id=capacity["agent_id"],source_package_id=a["package_id"],workload_sha256=capacity["workload_sha256"],
        probes_sha256="a"*64,additional_layers=1,matched_updates=2,capacity_receipt_sha256=P.digest(capacity),
        capacity_verifier_sha256=capacity["verifier_sha256"])
    candidate=tmp_path/"grown"
    b,_=M.create_candidate(source,candidate,plan,expected_plan_id=plan["plan_id"],capacity_receipt=capacity,
                           capacity_verifier=lambda _plan,r:r==capacity)
    receipt=opts["receipt"]|{"source_package_id":b["package_id"],
        "source_profile_sha256":P.digest(dict(profile=b["profile"],capabilities=b["capabilities"]))}
    grown_opts=opts|dict(expected_package_id=b["package_id"],receipt=receipt,receipt_verifier=lambda _p,_d,r:r==receipt)
    grown=W.make_job(candidate,data,**grown_opts)
    pair_options=dict(expected_plan_id=plan["plan_id"],expected_candidate_id=b["package_id"],
                      expected_baseline_job_sha256=baseline_job["job_sha256"],opted_in=True)
    compared=M.validate_matched_jobs(source,candidate,data,plan,baseline_job,grown,
        expected_grown_job_sha256=grown["job_sha256"],**pair_options)
    assert compared["visits"]==[dict(bucket="bucket-1",**{"class":"skill_sft"},record=0,N=3,K=0),
                                dict(bucket="bucket-2",**{"class":"actor_phase"},record=1,N=2,K=1)]
    assert compared["matched_updates"]==2 and compared["matched_input_positions"]==5 and compared["matched_target_cells"]==7
    assert compared["next_schedule_position"]==3 and compared["next_bucket_cursors"]==[1,0,0]
    assert not compared["execution_measured"] and not compared["capacity_benefit_measured"]
    shorter=W.make_job(candidate,data,**(grown_opts|{"steps":1}))
    with pytest.raises(ValueError,match="frozen inputs/update budget"):
        M.validate_matched_jobs(source,candidate,data,plan,baseline_job,shorter,
            expected_grown_job_sha256=shorter["job_sha256"],**pair_options)
