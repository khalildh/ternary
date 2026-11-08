"""Synthetic serializer/rejection fixtures; no numerical replay is executed."""
import copy
import json
import shutil

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_joint_replay as R
from test_agent_joint_jobs import job_case  # noqa: F401
from test_agent_joint_package import inputs  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


@pytest.fixture
def result_case(job_case,tmp_path):
    source,data,_,m,_,job=job_case
    donor=tmp_path / "donor";shutil.copytree(source,donor)
    (donor / P.MANIFEST).unlink()
    for name,raw in R._expected_schedule(source,data,job).items():(donor / name).write_bytes(raw)
    # Artificial serializer-only continuation. This NEVER certifies optimizer
    # arithmetic, a native invocation or data provenance.
    for name,index in (("latent/meta.npy",6),("latent/trit.meta.npy",0),("latent/train.meta.npy",1)):
        path=donor / name;arr=np.load(path);arr[index]+=1;np.save(path,arr)
    path=donor / "latent/latent.json";value=json.loads(path.read_bytes());value["training_steps"]+=1
    path.write_bytes(P.canonical(value))
    path=donor / "bucket.meta.npy";arr=np.load(path);arr[0]=3;arr[1]+=1;arr[2]=2;np.save(path,arr)
    # The current bucket has S=1, so its cursor correctly wraps to zero.
    path=donor / "0.qkv.m.npy";arr=np.load(path);arr.flat[0]=23;np.save(path,arr)
    policy=dict(version=3,kind="same_position_bucket_policy",encoded_think_inputs=False,
                optimizer_restart=False,benefit="unestablished",source="/donor/private-parent",
                schedule="/donor/private-inputs/schedule.logical.json")
    (donor / "policy.json").write_bytes(P.canonical(policy))
    (donor / "native_bundle.json").write_text('{"version":1,"tool_weights":"/must/never/be/followed"}')
    replay=tmp_path / "replay";shutil.copytree(donor,replay)
    policy["source"]="/replay/private-parent";policy["schedule"]="/replay/private-inputs/schedule.logical.json"
    (replay / "policy.json").write_bytes(P.canonical(policy))
    (replay / "native_bundle.json").write_text('{"version":1,"tool_weights":"/another/nonexistent/locator"}')
    return job_case,donor,replay


def compare(case):
    (source,data,_,m,_,job),donor,replay=case
    return R.compare_results(job,source,data,donor,replay,expected_job_sha256=job["job_sha256"],
                              current_package_id=m["package_id"],opted_in=True)


def test_exact_comparison_records_provenance_without_claiming_native_run(result_case):
    receipt=compare(result_case)
    assert receipt["exact_state_files"]>60 and receipt["donor_evidence_class"]=="fixture"
    assert receipt["donor_inventory_sha256"]!=receipt["replay_inventory_sha256"]
    assert receipt["native_replay_executed"] is False and receipt["quality_promotion"] is False


@pytest.mark.parametrize("change",["optimizer","learned","counter","protected-scale","protected-circuit",
                                   "cursor","phase","schedule","history","policy","extra"])
def test_matching_or_plausible_donor_cannot_hide_mutation(result_case,change):
    _,donor,replay=result_case
    if change in ("optimizer","learned","counter","protected-scale","protected-circuit","cursor","phase"):
        name,index={"optimizer":("0.qkv.m.npy",(0,0)),"learned":("E.npy",(0,0)),
            "counter":("gf.ct.npy",1),"protected-scale":("E.e.npy",0),
            "protected-circuit":("component/fixed.npy",0),"cursor":("bucket.cursors.npy",0),
            "phase":("bucket.meta.npy",1)}[change]
        path=donor / name;arr=np.load(path);arr[index]+=1;np.save(path,arr)
        # Both submitted copies agreeing does not permit changing immutable
        # graph bytes, schedule cursor semantics or total phase count.
        if change in ("protected-scale","protected-circuit","cursor","phase"):
            shutil.copyfile(path,replay / name)
    elif change in ("schedule","history"):
        name="schedule.mapping.json" if change=="schedule" else "schedule.legacy.pin"
        with (donor / name).open("ab") as stream:stream.write(b"\n")
    elif change=="policy":
        path=donor / "policy.json";value=json.loads(path.read_bytes());value["optimizer_restart"]=True
        path.write_bytes(P.canonical(value))
    else:(donor / "active-actor-state.npy").write_bytes(b"unrecognized")
    with pytest.raises(ValueError):compare(result_case)


def test_selected_candidate_preserves_every_protected_asset_and_mutable_byte(result_case,tmp_path):
    (source,data,_,parent,_,job),donor,replay=result_case
    before=P._files(source),P._files(data),P._files(donor),P._files(replay)
    out=tmp_path / "candidate"
    candidate,receipt=R.materialize_candidate(job,source,data,donor,replay,out,
        expected_job_sha256=job["job_sha256"],current_package_id=parent["package_id"],opted_in=True)
    assert J.check_source_package(out,candidate["package_id"])==candidate
    assert candidate["qualification"]=="unqualified-source-snapshot" and candidate["kind"]==J.PORTABLE_KIND
    assert not receipt["native_replay_executed"] and not receipt["quality_promotion"]
    assert candidate["capabilities"]==parent["capabilities"] and candidate["evaluation_pins"]==parent["evaluation_pins"]
    expected=R._expected_schedule(source,data,job)
    for name,entry in parent["files"].items():
        if entry["role"]=="protected" and name not in expected:
            assert candidate["files"][name]==entry
        elif entry["role"] in ("learned","optimizer","continuation"):
            assert (out / name).read_bytes()==(donor / name).read_bytes()
    assert (out / "0.qkv.m.npy").read_bytes()!=(source / "0.qkv.m.npy").read_bytes()
    assert not (out / "native_bundle.json").exists()
    assert before==(P._files(source),P._files(data),P._files(donor),P._files(replay))
    assert candidate["continuation"]["embedding_u_steps"]==9  # no uniform-counter synthesis
    assert C.describe_checkpoint(out)["phase_steps"]==3


def test_same_directory_cannot_be_its_own_replay(result_case):
    (source,data,_,m,_,job),donor,_=result_case
    with pytest.raises(ValueError):
        R.compare_results(job,source,data,donor,donor,expected_job_sha256=job["job_sha256"],
                          current_package_id=m["package_id"],opted_in=True)
