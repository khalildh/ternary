"""Opt-in tiny native GPU donor/CPU replay proof, never full-model certification.

Run only inside an externally granted, process-tree/memory guarded compute lease.
The retained numeric fixture parent and data are read-only; all additions occur
in a fresh owned output. No frozen quality judge or peer actor policy runs here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_joint_jobs as W
from crowd import agent_joint_replay as R
from crowd import agent_joint_schedule as S


def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--expected-source-inventory-sha256",required=True)
    parser.add_argument("--data-root",type=Path,required=True,
                        help="retained numeric fixture root containing asset0 and asset1")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--trainer",type=Path)
    parser.add_argument("--opt-in",action="store_true")
    a=parser.parse_args()
    P._require(a.opt_in and os.environ.get("TERN_NO_GPU")!="1","explicit GPU compute lease/opt-in required")
    root=Path(__file__).resolve().parents[1]
    source,data,out=a.source.resolve(),a.data_root.resolve(),a.out.resolve()
    P._require(not out.exists(),"fresh tiny mechanics evidence output required")
    P._disjoint(source,out);P._disjoint(data,out)
    J._size_bound([source,data],8<<20)
    before=P._files(source);data_before=P._files(data)
    P._require(P.digest(before)==a.expected_source_inventory_sha256,"retained source differs from trusted fixture pin")
    description=C.describe_checkpoint(source)
    P._require((description["D"],description["V"],description["layers"])==(32,70,2)
               and description["schedule_version"]==1 and description["phase_steps"]>0,
               "this proof is restricted to the retained nonzero D32/V70/L2 numeric fixture")
    out.mkdir()
    started=time.monotonic()
    trainer=a.trainer.resolve() if a.trainer else out / "latent-buckets"
    if a.trainer is None:
        command=[sys.executable,"-m","tern.compiler",str(root / "examples/latent_bucket_train.tern"),"-o",str(trainer)]
        result=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=35)
        (out / "compile.stdout.log").write_text(result.stdout)
        (out / "compile.stderr.log").write_text(result.stderr)
        P._require(result.returncode==0,"native fixture trainer compilation failed")
    trainer_sha=P.J.file_sha(trainer)
    raw=out / "raw-parent";shutil.copytree(source,raw)
    P._require(not (raw / P.MANIFEST).exists(),"raw native fixture expected")
    if not (raw / "tokenizer.json").exists():
        write(raw / "tokenizer.json",dict(scope="numeric-fixture-only",not_a_full_model_tokenizer=True))
    fixed=raw / "fixture_fixed_contract.json"
    write(fixed,dict(scope="fixture-protected-metadata",compiled_skill_execution=False))
    self_pin=P.J.file_sha(Path(__file__))
    caps=dict(abi_version="fixture-native-joint-mechanics-v1",asset_paths=[fixed.name],
              asset_pins={fixed.name:P.J.file_sha(fixed)})
    package_dir=out / "parent-package"
    package=J.create_source_package(raw,package_dir,expected_source_inventory_sha256=P.digest(P._files(raw)),
        protected_source_files=C.describe_checkpoint(raw)["unclassified_source_files"],capabilities=caps,
        replay_pins=dict(joint_trainer_sha256=trainer_sha,fixture_runner_sha256=self_pin),
        evaluation_pins=dict(fixture_scope_sha256=hashlib.sha256(b"no frozen quality judge executed").hexdigest()))
    inputs=out / "inputs";inputs.mkdir()
    legacy=(package_dir / "schedule.json").read_bytes()
    entries=S.validate_legacy(legacy,expected_sha256=package["profile"]["schedule_sha256"])["buckets"]
    P._require(len(entries)==2,"two retained numeric fixture buckets required")
    ids=["explicit-bucket-0","explicit-bucket-1"]
    for i in range(2):shutil.copytree(data / f"asset{i}",inputs / f"asset{i}")
    logical,_=S.make_logical(legacy,expected_legacy_sha256=package["profile"]["schedule_sha256"],
                             ordered_bucket_ids=ids,dataset_canonical_sha256="a"*64)
    logical_sha=P.J.sha256_bytes(logical)
    mapping=S.make_mapping(logical,expected_logical_sha256=logical_sha,
                           locations=[dict(id=name,path=f"asset{i}") for i,name in enumerate(ids)])
    transition=S.make_transition(package_dir,legacy_raw=legacy,logical_raw=logical,
        expected_legacy_sha256=package["profile"]["schedule_sha256"],expected_logical_sha256=logical_sha,
        ordered_bucket_ids=ids)
    for name,value in ((W.LOGICAL,logical),(W.MAPPING,mapping),(W.TRANSITION,transition)):
        (inputs / name).write_bytes(value)
    inventory=W.inspect_inputs(inputs,package)
    data_receipt=dict(evidence_class="fixture",source_package_id=package["package_id"],
        inputs_sha256=inventory["inventory_sha256"],verifier_sha256=self_pin,
        source_profile_sha256=P.digest(dict(profile=package["profile"],capabilities=package["capabilities"])))
    job=W.make_job(package_dir,inputs,expected_package_id=package["package_id"],steps=1,trainer=trainer,
        receipt=data_receipt,receipt_verifier=lambda p,d,r:r==data_receipt,
        expected_receipt_verifier_sha256=self_pin,opted_in=True,ckpt_every=0)
    write(out / "job.json",job)
    parent_before=P._files(package_dir);inputs_before=P._files(inputs)
    donor,execution=W.execute_native(job,package_dir,inputs,out / "gpu-donor",trainer=trainer,
        expected_job_sha256=job["job_sha256"],current_package_id=package["package_id"],opted_in=True,device="gpu",timeout=35)
    write(out / "donor-execution.json",execution)
    replay,receipt=R.verify_with_native(job,package_dir,inputs,donor,out / "cpu-replay",trainer=trainer,
        expected_job_sha256=job["job_sha256"],current_package_id=package["package_id"],opted_in=True,device="cpu",timeout=35)
    write(out / "replay-execution.json",receipt)
    candidate,comparison=R.materialize_candidate(job,package_dir,inputs,donor,replay,out / "candidate",
        expected_job_sha256=job["job_sha256"],current_package_id=package["package_id"],opted_in=True)
    write(out / "candidate-selection.json",comparison)
    gpu_lines=[s for s in execution["stderr"].splitlines() if re.match(r"gpu: kernel .* (queued|GPU )",s)]
    P._require(gpu_lines,"GPU request did not produce logged native kernel dispatch evidence; enable TERN_GPU_LOG=1")
    P._require(P._files(source)==before and P._files(data)==data_before
               and P._files(package_dir)==parent_before and P._files(inputs)==inputs_before,
               "read-only retained parent/input bytes changed")
    changed={role:sum(name in candidate["files"] and entry["sha256"]!=candidate["files"][name]["sha256"]
        for name,entry in package["files"].items() if entry["role"]==role)
        for role in ("learned","optimizer","continuation","protected")}
    # Authorized schedule transition bytes are protected in the source archive,
    # and are counted separately from frozen runtime/circuit metadata.
    frozen=[n for n,e in package["files"].items() if e["role"]=="protected" and n not in R.SCHEDULE and n not in R.HISTORY]
    P._require(all(candidate["files"].get(n)==package["files"][n] for n in frozen),"frozen source assets changed")
    P._require(changed["optimizer"]>0,"native training produced no changed optimizer files")
    summary=dict(scope="tiny-native-joint-mechanics-fixture",source_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=root,text=True).strip(),runner_sha256=self_pin,trainer_sha256=trainer_sha,
        retained_source_inventory_sha256=a.expected_source_inventory_sha256,
        parent_package_id=package["package_id"],job_sha256=job["job_sha256"],
        candidate_package_id=candidate["package_id"],logical_schedule_sha256=logical_sha,
        mapping_sha256=job["inputs"]["mapping_sha256"],input_inventory_sha256=inventory["inventory_sha256"],
        exact_state_inventory_sha256=receipt["exact_state_inventory_sha256"],
        exact_state_files=receipt["exact_state_files"],native_replay_executed=receipt["native_replay_executed"],
        observed_gpu_kernel_dispatches=len(gpu_lines),gpu_dispatch_examples=gpu_lines[:3],
        device_log_lines=[s for s in execution["stderr"].splitlines() if s.startswith(("gpu: Apple","tern: metal ready"))],
        changed_file_counts=changed,frozen_parent_files_preserved=len(frozen),
        source_continuation=package["continuation"],candidate_continuation=candidate["continuation"],
        seconds=time.monotonic()-started,read_only_inputs_preserved=True,
        qualification=candidate["qualification"],full_model=False,compiled_skills_executed=False,
        model_peer_network_executed=False,frozen_quality_judge_executed=False,quality_promotion=False,
        browser_profile_verified=False)
    write(out / "receipt.json",summary)
    print(json.dumps({k:summary[k] for k in ("scope","job_sha256","exact_state_files",
        "observed_gpu_kernel_dispatches","changed_file_counts","seconds","quality_promotion")}),flush=True)


if __name__=="__main__":main()
