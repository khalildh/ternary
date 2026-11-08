"""Pinned native joint mechanics jobs, not a browser/serving admission path.

The trusted caller supplies/authenticates data receipts and owns resource leases.
All numerical training remains in the pinned native bucket trainer. This module
preflights bytes/geometry, serializes arguments and invokes an explicit program.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_joint_schedule as S

FORMAT = "tern-agent-joint-native-mechanics-job-v1"
EXECUTOR = "native-exact-bucket-continuation-v1"
ARRAYS = ("tokens.npy","targets.npy","ledger.npy","initial_z.npy")
SIDECARS = ("phase_metadata.jsonl","phase_manifest.json")
LOGICAL = "schedule.logical.json"
MAPPING = "schedule.mapping.json"
TRANSITION = "schedule.transition.json"
FIELDS = {"format","training_state_abi","executor_profile","source_package_id","source_profile",
    "source_continuation","inputs","trainer_sha256","steps","ckpt_every","receipt","receipt_sha256",
    "max_package_bytes","max_input_bytes","purpose","browser_profile_verified","quality_promotion","job_sha256"}
RUNTIME_FALLBACKS=("groups.npy","qlevels.npy","ropeint.npy","rope.npy","rope_glob.npy","window.npy",
                   "rot.npy","codegate.npy","tokenizer.json","etrit.txt","ttrit.txt")


def _raw(path):
    return C._text(path)


def _native_profile(package,source,steps):
    P._require(not any("/" not in n and n.endswith((".tacc.npy",".tst.npy")) and not n.startswith("E.")
                       for n in package["files"]),"other trit-rule families need their own reviewed serializer")
    continuation=package["continuation"]
    P._require(continuation["phase_steps"]+steps <= 2**53-1 and continuation["latent_u_steps"]+steps <= 2**53-1,
               "joint continuation would exceed serialized counter bounds")
    # HT.setup_etrit otherwise silently ternarizes a nontrit saved E before
    # carrying its U state. That is a fresh conversion, not exact continuation.
    # Scan bounded slices after full package authentication; full-model calls
    # already require the operator's explicit large-source resource lease.
    embedding=np.load(Path(source) / "E.npy",allow_pickle=False,mmap_mode="r")
    rows=max(1,(1<<20)//package["profile"]["D"])
    for start in range(0,package["profile"]["V"],rows):
        block=embedding[start:start+rows]
        P._require(np.all((block==-256)|(block==0)|(block==256)),
                   "exact embedding-U continuation forbids implicit E ternarization")


def _no_ambient_fallback(source,package):
    # HT.run_file historically searches the run directory when a checkpoint
    # lacks optional metadata. A package job must not borrow unpinned siblings.
    source=Path(source).resolve()
    P._require(not any(name not in package["files"] and (source.parent / name).exists()
                       for name in RUNTIME_FALLBACKS),"native joint package would borrow ambient run metadata")


def inspect_inputs(root, package, *, max_input_bytes=32<<20):
    """Recompute native phase-bucket byte pins; receipts still own authorization."""
    root=Path(root)
    J._size_bound([root],max_input_bytes)
    logical_raw,mapping_raw = _raw(root / LOGICAL),_raw(root / MAPPING)
    logical_pin,mapping_pin = P.J.sha256_bytes(logical_raw),P.J.sha256_bytes(mapping_raw)
    logical=S.validate_logical(logical_raw,expected_sha256=logical_pin)
    mapping=S.validate_mapping(mapping_raw,expected_sha256=mapping_pin,logical_raw=logical_raw,
                               expected_logical_sha256=logical_pin,root=root)
    locations={e["id"]:e["path"] for e in mapping["buckets"]}
    names={LOGICAL,MAPPING}
    buckets = []
    d,v=package["profile"]["D"],package["profile"]["V"]
    for entry in logical["buckets"]:
        prefix=locations[entry["id"]]
        directory=root / prefix
        n,k,s=entry["N"],entry["K"],entry["S"]
        shapes=((s,n),(s,k+1,n),(s,n,d),(s,d))
        inventory="phase-bucket-v1\n"
        for name,dtype,shape in zip(ARRAYS,("<i8","<i8","<i4","<i4"),shapes):
            path=directory / name
            P._require(path.stat().st_size <= 8388608,"native phase file exceeds 8MiB pin bound")
            C._header(path,dtype,shape)
            # Match the native dtype/header preflight as well as NumPy's parsed
            # descriptor. No shape or token conversion passes through floats.
            with path.open("rb") as stream:
                lead=stream.read(12)
                offset=10 if lead[6]==1 else 12
                length=int.from_bytes(lead[8:offset],"little")
                P._require(0 < length <= 2048,"native phase header bounds")
                stream.seek(offset)
                P._require(("'descr': '"+dtype+"'").encode() in stream.read(length),"native phase dtype encoding")
            if name in ("tokens.npy","targets.npy"):
                values=np.load(path,allow_pickle=False)
                P._require(values.min() >= (-1 if name=="targets.npy" else 0) and values.max()<v,
                           "phase token/target outside package vocabulary")
            inventory+=f"{name}:{dtype}:{json.dumps(list(shape))}:{path.stat().st_size}:{P.J.file_sha(path)}\n"
            names.add(prefix+"/"+name)
        for name in SIDECARS:
            path=directory / name
            if path.exists():
                P._require(path.stat().st_size <= 8388608,"native phase sidecar exceeds pin bound")
                inventory+=f"{name}:utf8:-:{path.stat().st_size}:{P.J.file_sha(path)}\n"
                names.add(prefix+"/"+name)
            else:
                inventory+=name+":absent\n"
        pin=hashlib.sha256(inventory.encode()).hexdigest()
        P._require(pin==entry["pin"],"mapped native bucket byte pin differs")
        buckets.append(dict(id=entry["id"],N=n,K=k,S=s,pin=pin))
    if package["kind"]==J.KIND:
        transition_raw=_raw(root / TRANSITION)
        names.add(TRANSITION)
        transition_pin=P.J.sha256_bytes(transition_raw)
    else:
        P._require(not (root / TRANSITION).exists(),"logical resume cannot request a legacy transition")
        P._require(package["profile"]["schedule_sha256"]==logical_pin,"logical resume schedule identity differs")
        transition_pin=None
    files=P._files(root)
    P._require(set(files)==names,"joint job inputs contain missing/unrecognized files")
    return dict(logical_schedule_sha256=logical_pin,mapping_sha256=mapping_pin,
        transition_sha256=transition_pin,dataset_canonical_sha256=logical["dataset_canonical_sha256"],
        buckets=buckets,files=files,inventory_sha256=P.digest(files))


def _check_transition(source,inputs,package,description):
    if package["kind"]==J.KIND:
        S.validate_transition(_raw(inputs / TRANSITION),expected_sha256=description["transition_sha256"],
            source=source,legacy_raw=_raw(source / "schedule.json"),logical_raw=_raw(inputs / LOGICAL),
            expected_legacy_sha256=package["profile"]["schedule_sha256"],
            expected_logical_sha256=description["logical_schedule_sha256"],
            ordered_bucket_ids=[e["id"] for e in description["buckets"]])


def make_job(source,inputs,*,expected_package_id,steps,trainer,receipt,receipt_verifier,
             expected_receipt_verifier_sha256,opted_in,ckpt_every=100,max_package_bytes=64<<20,
             max_input_bytes=32<<20):
    """Create an opted-in native mechanics job from authenticated caller inputs.

    A fixture receipt stays fixture scope. A native-certified-data receipt must
    be checked by the trusted external verifier; no verifier or judge is created
    here. These jobs never authorize serving, browser donation or promotion.
    """
    P._require(opted_in is True,"explicit joint compute donation opt-in required")
    P._require(type(steps) is int and 0 < steps <= 100 and type(ckpt_every) is int and ckpt_every >= 0,
               "invalid bounded native mechanics steps/cadence")
    source,inputs=Path(source),Path(inputs)
    P._disjoint(source,inputs)
    package=J.check_source_package(source,expected_package_id,max_package_bytes=max_package_bytes)
    _native_profile(package,source,steps)
    _no_ambient_fallback(source,package)
    trainer_sha=P.J.file_sha(trainer)
    P._require(package["replay_pins"].get("joint_trainer_sha256")==trainer_sha,
               "joint native executable differs from source replay pin")
    description=inspect_inputs(inputs,package,max_input_bytes=max_input_bytes)
    _check_transition(source,inputs,package,description)
    P._require(isinstance(receipt,dict) and receipt.get("evidence_class") in ("fixture","native-certified-data")
               and receipt.get("source_package_id")==expected_package_id
               and receipt.get("inputs_sha256")==description["inventory_sha256"]
               and receipt.get("source_profile_sha256")==P.digest(dict(profile=package["profile"],capabilities=package["capabilities"]))
               and receipt.get("verifier_sha256")==expected_receipt_verifier_sha256
               and isinstance(expected_receipt_verifier_sha256,str) and P.SHA.fullmatch(expected_receipt_verifier_sha256),
               "joint data receipt identity/scope differs")
    P._require(callable(receipt_verifier) and receipt_verifier(package,description,receipt) is True,
               "joint data receipt lacks trusted external verification")
    body=dict(format=FORMAT,training_state_abi=C.PROPOSED_ABI,executor_profile=EXECUTOR,
        source_package_id=expected_package_id,source_profile=package["profile"],
        source_continuation=package["continuation"],inputs=description,trainer_sha256=trainer_sha,
        steps=steps,ckpt_every=ckpt_every,receipt=copy.deepcopy(receipt),
        receipt_sha256=P.digest(receipt),max_package_bytes=max_package_bytes,max_input_bytes=max_input_bytes,
        purpose="native-mechanics-unpromoted-candidate",browser_profile_verified=False,quality_promotion=False)
    body["job_sha256"]=P.digest(body)
    return body


def validate_job(job,source,inputs,*,expected_job_sha256,current_package_id,opted_in):
    P._require(opted_in is True,"explicit joint compute donation opt-in required")
    P._require(isinstance(job,dict) and set(job)==FIELDS,"unknown/missing joint job fields")
    P._require(job.get("format")==FORMAT and job.get("executor_profile")==EXECUTOR and
               job.get("training_state_abi")==C.PROPOSED_ABI and
               job.get("purpose")=="native-mechanics-unpromoted-candidate" and
               job.get("browser_profile_verified") is False and job.get("quality_promotion") is False and
               job.get("job_sha256")==expected_job_sha256==P.digest({k:v for k,v in job.items() if k!="job_sha256"}),
               "joint job identity/profile differs")
    P._require(type(job["steps"]) is int and 0 < job["steps"] <= 100 and
               type(job["ckpt_every"]) is int and job["ckpt_every"] >= 0,"invalid joint steps/cadence")
    P._require(all(type(job[k]) is int and job[k]>0 for k in ("max_package_bytes","max_input_bytes")),
               "positive explicit joint byte budgets required")
    P._disjoint(source,inputs)
    P._require(current_package_id==job["source_package_id"],"joint source package is stale")
    package=J.check_source_package(source,current_package_id,max_package_bytes=job["max_package_bytes"])
    _native_profile(package,source,job["steps"])
    _no_ambient_fallback(source,package)
    P._require(package["profile"]==job["source_profile"] and package["continuation"]==job["source_continuation"],
               "joint source continuation differs")
    P._require(package["replay_pins"].get("joint_trainer_sha256")==job["trainer_sha256"],
               "joint executable differs from source replay pin")
    description=inspect_inputs(inputs,package,max_input_bytes=job["max_input_bytes"])
    P._require(description==job["inputs"] and P.digest(job["receipt"])==job["receipt_sha256"],
               "joint input/receipt bytes differ")
    P._require(isinstance(job["receipt"],dict) and
               isinstance(job["receipt"].get("verifier_sha256"),str) and
               P.SHA.fullmatch(job["receipt"]["verifier_sha256"]) and
               job["receipt"].get("evidence_class") in ("fixture","native-certified-data") and
               job["receipt"].get("source_package_id")==current_package_id and
               job["receipt"].get("inputs_sha256")==description["inventory_sha256"] and
               job["receipt"].get("source_profile_sha256")==P.digest(dict(profile=package["profile"],capabilities=package["capabilities"])),
               "joint receipt source/scope differs")
    _check_transition(Path(source),Path(inputs),package,description)
    return package


def training_args(job,source,inputs,out):
    """One fixed native carry dispatch; no mutable optimizer/path options."""
    source,inputs,out=Path(source),Path(inputs),Path(out)
    seeds=job["source_profile"]["seeds_i64_decimal"]
    args=["latent-buckets",str(source),str(source),str(inputs / LOGICAL),str(out),str(job["steps"]),
        "from_opt=1","etrit=1","base_seed="+seeds[0],"seed="+seeds[1],
        "lr="+str(job["source_profile"]["lr"]),"ckpt_every="+str(job["ckpt_every"]),
        "mapping="+str(inputs / MAPPING)]
    if job["inputs"]["transition_sha256"] is not None:
        args.append("transition="+str(inputs / TRANSITION))
    if job["receipt"]["evidence_class"]=="fixture":
        args.append("allow_synthetic=1")
    return args


def execute_native(job,source,inputs,out,*,trainer,expected_job_sha256,current_package_id,
                   opted_in,device="cpu",timeout=120):
    """Explicit native run; external owner must guard process tree/memory/lease."""
    source,inputs,out=Path(source).resolve(),Path(inputs).resolve(),Path(out)
    validate_job(job,source,inputs,expected_job_sha256=expected_job_sha256,
                 current_package_id=current_package_id,opted_in=opted_in)
    P._require(P.J.file_sha(trainer)==job["trainer_sha256"],"joint executable pin changed")
    P._require(device in ("cpu","gpu") and (device!="gpu" or os.environ.get("TERN_NO_GPU")!="1"),
               "GPU execution unavailable or disabled")
    P._require(type(timeout) is int and 0 < timeout <= 120 and not out.exists(),"fresh bounded native output required")
    P._disjoint(source,out);P._disjoint(inputs,out)
    command=[str(Path(trainer).resolve()),*training_args(job,source,inputs,out.resolve())]
    result=subprocess.run(command,capture_output=True,text=True,timeout=timeout,
        env={**os.environ,"TERN_DEVICE":device,"TERN_THREADS":"1","TERN_GC_MAX_MB":"256","TERN_GC_GROWTH":"2"})
    P._require(result.returncode==0,"native joint job failed: "+(result.stdout+result.stderr)[-4000:])
    final=out / ("step_"+str(job["source_continuation"]["phase_steps"]+job["steps"]))
    P._require(final.is_dir(),"native joint job omitted cumulative final checkpoint")
    # A requested backend is descriptive; separate observations own GPU proof.
    return final,dict(job_sha256=expected_job_sha256,source_package_id=current_package_id,
        device_requested=device,gpu_execution_certified=False,donor_evidence_class=job["receipt"]["evidence_class"],
        stdout=result.stdout,stderr=result.stderr,quality_promotion=False)
