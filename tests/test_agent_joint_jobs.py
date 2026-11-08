"""Pinned job/data preflight only; fixtures are never native replay evidence."""
import copy
import hashlib
import json

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_joint_schedule as S
from crowd import agent_joint_jobs as W
from test_agent_joint_package import inputs  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


def native_pin(directory):
    inventory="phase-bucket-v1\n"
    for name in W.ARRAYS:
        path=directory / name;array=np.load(path,allow_pickle=False)
        inventory+=f"{name}:{array.dtype.str}:{json.dumps(list(array.shape))}:{path.stat().st_size}:{P.J.file_sha(path)}\n"
    for name in W.SIDECARS:
        path=directory / name
        inventory+=(f"{name}:utf8:-:{path.stat().st_size}:{P.J.file_sha(path)}\n" if path.exists() else name+":absent\n")
    return hashlib.sha256(inventory.encode()).hexdigest()


@pytest.fixture
def job_case(inputs,tmp_path):
    source,options=inputs
    trainer=tmp_path / "trainer.fixture";trainer.write_bytes(b"not-a-native-executable-fixture")
    options=copy.deepcopy(options)
    options["replay_pins"]["joint_trainer_sha256"]=P.J.file_sha(trainer)
    data=tmp_path / "job-inputs";data.mkdir()
    legacy=json.loads((source / "schedule.json").read_bytes())
    ids=[];locations=[]
    for i,entry in enumerate(legacy["buckets"]):
        name=f"bucket-{i}";ids.append(name);locations.append(dict(id=name,path=f"data/{name}"))
        directory=data / "data" / name;directory.mkdir(parents=True)
        n,k,s=[entry[key] for key in ("N","K","S")]
        for file,dtype,shape in zip(W.ARRAYS,(np.int64,np.int64,np.int32,np.int32),
                                  ((s,n),(s,k+1,n),(s,n,4),(s,4))):
            np.save(directory / file,np.zeros(shape,dtype))
        if i==0:
            (directory / "phase_manifest.json").write_text('{"fixture":true}\n')
        entry["pin"]=native_pin(directory)
    raw=P.canonical(legacy)
    (source / "schedule.json").write_bytes(raw)
    (source / "schedule.pin").write_text(P.J.sha256_bytes(raw)+"\n")
    options["expected_source_inventory_sha256"]=P.digest(P._files(source))
    options["protected_source_files"]=C.describe_checkpoint(source)["unclassified_source_files"]
    package=tmp_path / "source-package"
    m=J.create_source_package(source,package,**options)
    logical,_=S.make_logical(raw,expected_legacy_sha256=P.J.sha256_bytes(raw),ordered_bucket_ids=ids,
                             dataset_canonical_sha256="d"*64)
    mapping=S.make_mapping(logical,expected_logical_sha256=P.J.sha256_bytes(logical),locations=locations)
    transition=S.make_transition(package,legacy_raw=raw,logical_raw=logical,
        expected_legacy_sha256=P.J.sha256_bytes(raw),expected_logical_sha256=P.J.sha256_bytes(logical),
        ordered_bucket_ids=ids)
    for name,value in ((W.LOGICAL,logical),(W.MAPPING,mapping),(W.TRANSITION,transition)):
        (data / name).write_bytes(value)
    description=W.inspect_inputs(data,m)
    receipt=dict(evidence_class="fixture",source_package_id=m["package_id"],
        source_profile_sha256=P.digest(dict(profile=m["profile"],capabilities=m["capabilities"])),
        inputs_sha256=description["inventory_sha256"],verifier_sha256="c"*64)
    options=dict(expected_package_id=m["package_id"],steps=1,trainer=trainer,receipt=receipt,
                 receipt_verifier=lambda *args:True,expected_receipt_verifier_sha256="c"*64,opted_in=True)
    job=W.make_job(package,data,**options)
    return package,data,trainer,m,options,job


def validate(case,job=None,**changes):
    package,data,_,m,_,original=case
    selected=original if job is None else job
    args=dict(expected_job_sha256=original["job_sha256"],current_package_id=m["package_id"],opted_in=True)
    args.update(changes)
    return W.validate_job(selected,package,data,**args)


def test_exact_job_identity_and_fixed_native_carry_arguments(job_case,tmp_path):
    package,data,trainer,m,_,job=job_case
    before=P._files(package),P._files(data)
    assert validate(job_case)==m
    args=W.training_args(job,package,data,tmp_path / "output")
    assert args[:3]==["latent-buckets",str(package),str(package)]
    assert "from_opt=1" in args and "etrit=1" in args and "allow_synthetic=1" in args
    assert "base_seed=7" in args and "seed=0" in args
    assert "transition="+str(data / W.TRANSITION) in args
    assert not any("momentum" in x or "egamma" in x for x in args)
    assert job["receipt"]["evidence_class"]=="fixture" and not job["quality_promotion"]
    assert before==(P._files(package),P._files(data))


@pytest.mark.parametrize("change",["opt-out","stale-parent","no-verifier","false-verifier","receipt-scope",
                                   "receipt-pin","trainer-pin","steps-bool","steps-zero","steps-over"])
def test_job_creation_requires_exact_pins_and_explicit_authority(job_case,change):
    package,data,_,_,options,_=job_case;options=copy.deepcopy(options)
    if change=="opt-out":options["opted_in"]=False
    elif change=="stale-parent":options["expected_package_id"]="f"*64
    elif change=="no-verifier":options["receipt_verifier"]=None
    elif change=="false-verifier":options["receipt_verifier"]=lambda *args:1
    elif change=="receipt-scope":options["receipt"]["source_profile_sha256"]="f"*64
    elif change=="receipt-pin":options["expected_receipt_verifier_sha256"]="f"*64
    elif change=="trainer-pin":options["trainer"].write_bytes(b"changed trainer")
    else:options["steps"]={"steps-bool":True,"steps-zero":0,"steps-over":101}[change]
    with pytest.raises(ValueError):W.make_job(package,data,**options)


@pytest.mark.parametrize("change",["token-range","target-range","data-byte","sidecar-byte","extra-file",
                                   "symlink","wrong-shape","trailing-byte","map-byte","transition-byte"])
def test_job_revalidation_detects_input_changes(job_case,change):
    _,data,_,_,_,_=job_case
    first=data / "data/bucket-0"
    if change in ("token-range","target-range","data-byte"):
        file="targets.npy" if change=="target-range" else "tokens.npy"
        path=first / file;arr=np.load(path);arr.flat[0]=9 if change!="data-byte" else 1;np.save(path,arr)
    elif change=="sidecar-byte":(first / "phase_manifest.json").write_text("{}")
    elif change=="extra-file":(data / "unlisted").write_bytes(b"ignored?")
    elif change=="symlink":
        path=first / "tokens.npy";saved=path.with_suffix(".saved");path.rename(saved);path.symlink_to(saved)
    elif change=="wrong-shape":np.save(first / "ledger.npy",np.zeros((2,2,5),np.int32))
    elif change=="trailing-byte":
        with (first / "ledger.npy").open("ab") as stream:stream.write(b"extra")
    elif change=="map-byte":
        with (data / W.MAPPING).open("ab") as stream:stream.write(b"\n")
    else:
        value=json.loads((data / W.TRANSITION).read_bytes());value["source_continuation_sha256"]="f"*64
        (data / W.TRANSITION).write_bytes(P.canonical(value))
    with pytest.raises(ValueError):validate(job_case)


@pytest.mark.parametrize("change",["added-admission","quality","browser","steps-bool","bad-budget","receipt",
                                   "executable","counter"])
def test_self_rehashed_job_still_requires_external_job_identity(job_case,change):
    job=copy.deepcopy(job_case[-1])
    if change=="added-admission":job["admission"]=True
    elif change=="quality":job["quality_promotion"]=True
    elif change=="browser":job["browser_profile_verified"]=True
    elif change=="steps-bool":job["steps"]=True
    elif change=="bad-budget":job["max_input_bytes"]=False
    elif change=="receipt":job["receipt"]["evidence_class"]="native-certified-data"
    elif change=="executable":job["trainer_sha256"]="e"*64
    else:job["source_continuation"]["embedding_u_steps"]=0
    job["job_sha256"]=P.digest({k:v for k,v in job.items() if k!="job_sha256"})
    with pytest.raises(ValueError):validate(job_case,job)


def test_run_rejects_gpu_under_cpu_lease_before_process_dispatch(job_case,tmp_path,monkeypatch):
    package,data,trainer,m,_,job=job_case
    monkeypatch.setenv("TERN_NO_GPU","1")
    monkeypatch.setattr(W.subprocess,"run",lambda *a,**kw:pytest.fail("unexpected process dispatch"))
    with pytest.raises(ValueError,match="GPU execution"):
        W.execute_native(job,package,data,tmp_path / "out",trainer=trainer,
            expected_job_sha256=job["job_sha256"],current_package_id=m["package_id"],opted_in=True,device="gpu")


def test_native_run_cannot_borrow_unpinned_optional_metadata_from_parent(job_case):
    package=job_case[0]
    np.save(package.parent / "qlevels.npy",np.ones(1,np.int64))
    with pytest.raises(ValueError,match="ambient run metadata"):validate(job_case)


def test_authenticated_unqualified_source_cannot_trigger_implicit_embedding_conversion(job_case):
    package,data,_,m,_,job=job_case
    # A publisher may authenticate an archival snapshot that is not an eligible
    # exact continuation. Rehashing it does not authorize native initialization.
    path=package / "E.npy";array=np.load(path);array[0,0]=255;np.save(path,array)
    entry=dict(size=path.stat().st_size,sha256=P.J.file_sha(path))
    m["files"]["E.npy"].update(entry);m["source_files"]["E.npy"]=entry
    m["source_inventory_sha256"]=P.digest(m["source_files"])
    m=P._write_manifest(package,m)
    assert J.check_source_package(package,m["package_id"])==m
    job=copy.deepcopy(job);job["source_package_id"]=m["package_id"]
    job["receipt"]["source_package_id"]=m["package_id"]
    job["receipt_sha256"]=P.digest(job["receipt"])
    job["job_sha256"]=P.digest({k:v for k,v in job.items() if k!="job_sha256"})
    with pytest.raises(ValueError,match="implicit E ternarization"):
        W.validate_job(job,package,data,expected_job_sha256=job["job_sha256"],
                       current_package_id=m["package_id"],opted_in=True)
