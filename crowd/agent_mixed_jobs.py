"""Pinned mixed-v4 native mechanics jobs; no browser or serving admission.

The caller supplies trusted producer verification and owns the exclusive process,
memory and GPU lease. Constructing or importing a job starts no computation.
"""
import copy
import os
from pathlib import Path
import subprocess

import numpy as np

from crowd import agent_package as P
from crowd import agent_joint_jobs as J
from crowd import agent_mixed_contract as C
from crowd import agent_mixed_data as D
from crowd import agent_mixed_package as M

FORMAT = "tern-agent-mixed-native-mechanics-job-v1"
EXECUTOR = "native-exact-mixed-v4-continuation-v1"
FIELDS = {"format","training_state_abi","gradient_counter_profile","executor_profile","source_package_id",
    "source_profile","source_continuation","source_state_inventory_sha256","inputs","trainer_sha256",
    "steps","ckpt_every","receipt","receipt_sha256","max_package_bytes","max_input_bytes","purpose",
    "browser_profile_verified","quality_promotion","job_sha256"}


def _bounded_counts(steps, cadence):
    P._require(type(steps) is int and 0<steps<=100 and type(cadence) is int and 0<=cadence<=10000,
               "bounded mixed job steps/cadence required")


def _native_profile(source, package, steps):
    profile,continuation=package["profile"],package["continuation"]
    files=package["files"]
    P._require("E.tset.txt" in files,"mixed carry requires saved embedding optimizer settings")
    P._require("ttrit.txt" not in files and not any("/" not in name and not name.startswith("E.") and
        name.endswith((".tacc.npy",".tst.npy",".tr2hi.npy",".tr2lo.npy")) for name in files),
        "mixed non-embedding trit rules require a separately reviewed serializer")
    P._require(continuation["global_steps"]+steps<=C.MAX_COUNT and
        continuation["latent_u_steps"]+steps<=C.MAX_COUNT and
        continuation["embedding_u_steps"]+steps<=C.MAX_COUNT and
        all(rule["steps"]+steps<=C.MAX_COUNT for name,rule in continuation["base_rule_domains"].items() if name!="E"),
        "mixed continuation would exceed counter bounds")
    for value in profile["seeds_i64_decimal"]:
        P._require(isinstance(value,str) and str(int(value))==value and
            abs(int(value))<=6078832729528464400,"mixed native seed range/encoding")
    lr=profile["learning_rate_i64_decimal"]
    P._require(isinstance(lr,str) and str(int(lr))==lr and 0<=int(lr)<2**31,"mixed native learning-rate range")
    # Carrying E-U may never silently ternarize a nontrit saved embedding.
    embedding=np.load(Path(source)/"E.npy",allow_pickle=False,mmap_mode="r")
    stride=max(1,(1<<20)//(profile["D"]*2))
    for start in range(0,profile["V"],stride):
        block=embedding[start:start+stride]
        P._require(np.all((block==-256)|(block==0)|(block==256)),"mixed continuation forbids implicit E ternarization")
    J._no_ambient_fallback(source,package)


def _state_pin(source, package):
    """The already checked bytes plus the raw manifest used by this invocation."""
    files={name:{key:entry[key] for key in ("size","sha256")} for name,entry in package["files"].items()}
    path=Path(source)/P.MANIFEST
    files[P.MANIFEST]=dict(size=path.stat().st_size,sha256=P.J.file_sha(path))
    return P.digest(files)


def _receipt(receipt, package, inputs, verifier_sha256):
    C._pin(verifier_sha256)
    P._require(isinstance(receipt,dict) and receipt.get("evidence_class") in ("fixture","native-certified-data") and
        receipt.get("source_package_id")==package["package_id"] and
        receipt.get("inputs_sha256")==inputs["inventory_sha256"] and
        receipt.get("source_profile_sha256")==P.digest(dict(profile=package["profile"],capabilities=package["capabilities"])) and
        receipt.get("verifier_sha256")==verifier_sha256,"mixed producer receipt identity/scope differs")
    P.canonical(receipt)


def make_job(source, inputs, *, expected_package_id, steps, trainer, receipt, receipt_verifier,
             expected_receipt_verifier_sha256, opted_in, ckpt_every=100,
             max_package_bytes=64<<20, max_input_bytes=32<<20):
    """Bind one unchanged logical objective to verified producer data and code.

    A supplied actor/zero-history flag is never its own verification. The trusted
    callback receives detached snapshots; fixture evidence stays fixture scope.
    These jobs authorize only an unpromoted native mechanics candidate.
    """
    P._require(opted_in is True,"explicit mixed compute opt-in required")
    _bounded_counts(steps,ckpt_every)
    source,inputs=Path(source),Path(inputs);P._disjoint(source,inputs)
    package=M.check_source_package(source,expected_package_id,max_package_bytes=max_package_bytes)
    _native_profile(source,package,steps)
    trainer=Path(trainer)
    P._require(trainer.is_file() and not trainer.is_symlink(),"regular pinned mixed trainer required")
    trainer_sha=P.J.file_sha(trainer)
    P._require(package["replay_pins"].get("mixed_trainer_sha256")==trainer_sha,
               "mixed trainer differs from source replay pin")
    description=D.inspect_inputs(inputs,package,expected_decoder=D.source_decoder(source),max_input_bytes=max_input_bytes)
    receipt=copy.deepcopy(receipt)
    _receipt(receipt,package,description,expected_receipt_verifier_sha256)
    P._require(callable(receipt_verifier) and
        receipt_verifier(copy.deepcopy(package),copy.deepcopy(description),copy.deepcopy(receipt)) is True,
        "mixed producer receipt lacks trusted external verification")
    body=dict(format=FORMAT,training_state_abi=C.ABI,gradient_counter_profile=C.GRADIENT,executor_profile=EXECUTOR,
        source_package_id=expected_package_id,source_profile=package["profile"],source_continuation=package["continuation"],
        source_state_inventory_sha256=_state_pin(source,package),inputs=description,trainer_sha256=trainer_sha,
        steps=steps,ckpt_every=ckpt_every,receipt=receipt,receipt_sha256=P.digest(receipt),
        max_package_bytes=max_package_bytes,max_input_bytes=max_input_bytes,
        purpose="native-mechanics-unpromoted-candidate",browser_profile_verified=False,quality_promotion=False)
    return body | {"job_sha256":P.digest(body)}


def validate_job(job, source, inputs, *, expected_job_sha256, current_package_id, opted_in):
    P._require(opted_in is True,"explicit mixed compute opt-in required")
    P._require(isinstance(job,dict) and set(job)==FIELDS,"mixed job fields differ")
    P._require(job["format"]==FORMAT and job["executor_profile"]==EXECUTOR and job["training_state_abi"]==C.ABI and
        job["gradient_counter_profile"]==C.GRADIENT and job["purpose"]=="native-mechanics-unpromoted-candidate" and
        job["browser_profile_verified"] is False and job["quality_promotion"] is False and
        job["job_sha256"]==expected_job_sha256==P.digest({k:v for k,v in job.items() if k!="job_sha256"}),
        "mixed job identity/profile differs")
    _bounded_counts(job["steps"],job["ckpt_every"])
    P._require(all(type(job[key]) is int and job[key]>0 for key in ("max_package_bytes","max_input_bytes")),
               "positive mixed byte budgets required")
    P._require(job["source_package_id"]==current_package_id,"mixed source package is stale")
    P._disjoint(source,inputs)
    package=M.check_source_package(source,current_package_id,max_package_bytes=job["max_package_bytes"])
    _native_profile(source,package,job["steps"])
    P._require(package["profile"]==job["source_profile"] and package["continuation"]==job["source_continuation"] and
        _state_pin(source,package)==job["source_state_inventory_sha256"],"mixed source continuation/bytes differ")
    P._require(package["replay_pins"].get("mixed_trainer_sha256")==job["trainer_sha256"],"mixed trainer source pin differs")
    description=D.inspect_inputs(inputs,package,expected_decoder=D.source_decoder(source),max_input_bytes=job["max_input_bytes"])
    P._require(description==job["inputs"] and P.digest(job["receipt"])==job["receipt_sha256"],
               "mixed input/receipt bytes differ")
    P._require(isinstance(job["receipt"],dict),"mixed producer receipt must be an object")
    _receipt(job["receipt"],package,description,job["receipt"].get("verifier_sha256"))
    return package


def training_args(job, source, inputs, out):
    """Fixed native dispatch; callers validate job identity before executing."""
    P._require(job.get("format")==FORMAT and job.get("executor_profile")==EXECUTOR and
        job.get("training_state_abi")==C.ABI and job.get("gradient_counter_profile")==C.GRADIENT,
        "unsupported mixed argument profile")
    _bounded_counts(job["steps"],job["ckpt_every"])
    source,inputs,out=Path(source),Path(inputs),Path(out)
    profile=job["source_profile"];seeds=profile["seeds_i64_decimal"]
    return ["latent-mixed-experimental",str(source),str(inputs/D.LOGICAL),str(inputs/D.MAPPING),str(out),str(job["steps"]),
        "enable_mixed=1","from_opt=1","profile="+str(inputs/D.PROFILE),
        "source_inventory_sha256="+job["source_state_inventory_sha256"],"etrit=1",
        "base_seed="+seeds[0],"seed="+seeds[1],"lr="+profile["learning_rate_i64_decimal"],
        "ckpt_every="+str(job["ckpt_every"]),"attn=recompute","attn_chunk=128","layer_recompute=1"]


def execute_native(job, source, inputs, out, *, trainer, expected_job_sha256, current_package_id,
                   opted_in, device="gpu", timeout=120):
    """Explicit process entry; external owner guards the full process/memory lease."""
    P._require(device in ("cpu","gpu") and (device!="gpu" or os.environ.get("TERN_NO_GPU")!="1"),
               "mixed GPU execution unavailable or disabled")
    P._require(type(timeout) is int and 0<timeout<=120,"bounded mixed execution timeout required")
    source,inputs,out=Path(source).resolve(),Path(inputs).resolve(),Path(out)
    P._require(not out.exists() and not out.is_symlink(),"fresh mixed output required")
    P._disjoint(source,out);P._disjoint(inputs,out)
    validate_job(job,source,inputs,expected_job_sha256=expected_job_sha256,
                 current_package_id=current_package_id,opted_in=opted_in)
    trainer=Path(trainer)
    P._require(trainer.is_file() and not trainer.is_symlink(),"regular pinned mixed trainer required")
    P._require(P.J.file_sha(trainer)==job["trainer_sha256"],"mixed executable changed")
    command=[str(Path(trainer).resolve()),*training_args(job,source,inputs,out.resolve())]
    result=subprocess.run(command,capture_output=True,text=True,timeout=timeout,
        env={**os.environ,"TERN_DEVICE":device,"TERN_THREADS":"1","TERN_GC_MAX_MB":"256","TERN_GC_GROWTH":"2"})
    P._require(result.returncode==0,"native mixed job failed: "+(result.stdout+result.stderr)[-4000:])
    final=out/("step_"+str(job["source_continuation"]["global_steps"]+job["steps"]))
    P._require(final.is_dir(),"mixed job omitted cumulative final checkpoint")
    return final,dict(job_sha256=expected_job_sha256,source_package_id=current_package_id,device_requested=device,
        gpu_execution_certified=False,donor_evidence_class=job["receipt"]["evidence_class"],
        stdout=result.stdout,stderr=result.stderr,quality_promotion=False)
