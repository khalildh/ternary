"""Exact single-donor selection using a separately executed native replay.

No optimizer averaging, zeroing, serving switch, browser registration or quality
promotion occurs here. The operator owns data authorization and resource leases.
The checked candidate remains an unqualified source snapshot for a frozen judge.
"""
from pathlib import Path
import shutil
import tempfile

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from crowd import agent_joint_jobs as W
from crowd import agent_joint_schedule as S

HISTORY=("schedule.transition.json","schedule.legacy.json","schedule.legacy.pin")
SCHEDULE=("schedule.json","schedule.pin","schedule.mapping.json","schedule.mapping.pin")
PROVENANCE={"policy.json","native_bundle.json"}


def _expected_schedule(source,inputs,job):
    logical=(inputs / W.LOGICAL).read_bytes();mapping=(inputs / W.MAPPING).read_bytes()
    expected=dict(zip(SCHEDULE,(logical,job["inputs"]["logical_schedule_sha256"].encode()+b"\n",
                               mapping,job["inputs"]["mapping_sha256"].encode()+b"\n")))
    if job["inputs"]["transition_sha256"] is not None:
        expected.update(zip(HISTORY,((inputs / W.TRANSITION).read_bytes(),
                                    (source / "schedule.json").read_bytes(),
                                    (source / "schedule.pin").read_bytes())))
    else:
        for name in HISTORY:
            if (source / name).exists():expected[name]=(source / name).read_bytes()
    return expected


def _provenance(directory):
    """Validate metadata without following either saved filesystem locator."""
    policy=S._object(C._text(directory / "policy.json"))
    P._require(set(policy)=={"version","kind","encoded_think_inputs","optimizer_restart","benefit","source","schedule"}
        and type(policy["version"]) is int and policy["version"]==3
        and policy["kind"]=="same_position_bucket_policy" and policy["encoded_think_inputs"] is False
        and policy["optimizer_restart"] is False and policy["benefit"]=="unestablished"
        and isinstance(policy["source"],str) and isinstance(policy["schedule"],str),
        "native output policy is not exact optimizer continuation")
    if (directory / "native_bundle.json").exists():
        bundle=S._object(C._text(directory / "native_bundle.json"))
        P._require(set(bundle)=={"version","tool_weights"} and type(bundle["version"]) is int
            and bundle["version"]==1 and isinstance(bundle["tool_weights"],str),"invalid native output locator")
    return {k:v for k,v in policy.items() if k not in ("source","schedule")}


def inspect_result(directory,source,inputs,job,package):
    """Validate one complete native serialization; this alone proves no run."""
    directory,source,inputs=Path(directory),Path(source),Path(inputs)
    J._size_bound([directory],job["max_package_bytes"])
    description=C.describe_checkpoint(directory)
    files=P._files(directory)
    expected=_expected_schedule(source,inputs,job)
    required=set(description["headers"]) | {"latent/"+n for n in J.LATENT_ROLES}
    required |= {"cfg.npy","latent_origin.json","policy.json"} | set(expected)
    optional={n for n,e in package["files"].items() if e["role"]=="protected"} | {"native_bundle.json"}
    P._require(required <= files.keys() and files.keys() <= required | optional,
               "native candidate has missing/unrecognized serialized files")
    for name,raw in expected.items():
        P._require((directory / name).read_bytes()==raw,"native candidate schedule/history differs: "+name)
    for name in ("cfg.npy","latent_origin.json"):
        P._require((directory / name).read_bytes()==(source / name).read_bytes(),
                   "native candidate changed fixed source metadata: "+name)
    for name in files:
        parent=package["files"].get(name)
        if parent and parent["role"]=="protected" and name not in expected and name not in PROVENANCE:
            P._require(files[name]=={k:parent[k] for k in ("size","sha256")},
                       "native candidate changed protected parent asset: "+name)
    profile=J._profile(directory,description)
    old=package["profile"]
    allowed={"native_source_profile","schedule_sha256"}
    P._require({k:v for k,v in profile.items() if k not in allowed}=={k:v for k,v in old.items() if k not in allowed},
               "native candidate changed fixed training profile")
    P._require(profile["native_source_profile"]=="logical-schedule-v2/bucket-meta-v3" and
               profile["schedule_sha256"]==job["inputs"]["logical_schedule_sha256"],"native candidate logical identity differs")
    continuation=package["continuation"]
    P._require(description["phase_steps"]==continuation["phase_steps"]+job["steps"] and
               description["latent_offset"]==continuation["latent_offset"] and
               description["latent"]["optimizer_steps"]==continuation["latent_u_steps"]+job["steps"],
               "native candidate phase/latent counters differ")
    logical=S.validate_logical((inputs / W.LOGICAL).read_bytes(),
                              expected_sha256=job["inputs"]["logical_schedule_sha256"])
    position=continuation["next_schedule_position"];cursors=list(continuation["bucket_cursors"])
    for _ in range(job["steps"]):
        bucket=logical["order"][position]
        cursors[bucket]=(cursors[bucket]+1)%logical["buckets"][bucket]["S"]
        position=(position+1)%len(logical["order"])
    P._require(description["next_schedule_position"]==position and description["bucket_cursors"]==cursors,
               "native candidate did not advance exact schedule cursors")
    # E-U, every SRM domain and mean-square limbs are compared by exact replay,
    # never inferred from phase count or replaced with uniform counter values.
    return dict(files=files,inventory_sha256=P.digest(files),profile=profile,
                continuation=J._continuation(description),policy=_provenance(directory))


def compare_results(job,source,inputs,donor,replay,*,expected_job_sha256,current_package_id,opted_in):
    """Compare independently supplied bytes; does NOT claim replay execution."""
    paths=list(map(Path,(source,inputs,donor,replay)))
    for i,path in enumerate(paths):
        for other in paths[i+1:]:P._disjoint(path,other)
    package=W.validate_job(job,paths[0],paths[1],expected_job_sha256=expected_job_sha256,
                           current_package_id=current_package_id,opted_in=opted_in)
    d=inspect_result(paths[2],paths[0],paths[1],job,package)
    r=inspect_result(paths[3],paths[0],paths[1],job,package)
    P._require(d["policy"]==r["policy"] and d["profile"]==r["profile"] and d["continuation"]==r["continuation"],
               "donor/native replay profile differs")
    exact=lambda value:{n:e for n,e in value["files"].items() if n not in PROVENANCE}
    P._require(exact(d)==exact(r),"donor differs from independent native replay bytes")
    return dict(job_sha256=expected_job_sha256,source_package_id=current_package_id,
        donor_inventory_sha256=d["inventory_sha256"],replay_inventory_sha256=r["inventory_sha256"],
        exact_state_inventory_sha256=P.digest(exact(d)),exact_state_files=len(exact(d)),
        donor_evidence_class=job["receipt"]["evidence_class"],native_replay_executed=False,
        quality_promotion=False,browser_profile_verified=False)


def verify_with_native(job,source,inputs,donor,replay_out,*,trainer,expected_job_sha256,
                       current_package_id,opted_in,device="cpu",timeout=120):
    """Actually invoke the pinned native replay before comparing all state."""
    P._disjoint(donor,replay_out)
    replay,execution=W.execute_native(job,source,inputs,replay_out,trainer=trainer,
        expected_job_sha256=expected_job_sha256,current_package_id=current_package_id,
        opted_in=opted_in,device=device,timeout=timeout)
    receipt=compare_results(job,source,inputs,donor,replay,expected_job_sha256=expected_job_sha256,
                            current_package_id=current_package_id,opted_in=opted_in)
    return replay,receipt | dict(native_replay_executed=True,native_execution=execution)


def materialize_candidate(job,source,inputs,donor,replay,out,*,expected_job_sha256,current_package_id,
                          opted_in):
    """Keep trusted protected assets and select verified donor state exactly.

    File comparison is sufficient for this unqualified archive only. The actual
    native execution receipt and frozen quality gate remain separate evidence.
    """
    source,inputs,donor,replay,out=map(Path,(source,inputs,donor,replay,out))
    P._require(not out.exists(),"fresh candidate output required")
    for path in (source,inputs,donor,replay):P._disjoint(path,out)
    comparison=compare_results(job,source,inputs,donor,replay,expected_job_sha256=expected_job_sha256,
                              current_package_id=current_package_id,opted_in=opted_in)
    parent=J.check_source_package(source,current_package_id,max_package_bytes=job["max_package_bytes"])
    expected=_expected_schedule(source,inputs,job)
    with tempfile.TemporaryDirectory(prefix="joint-candidate-",dir=out.parent) as temp:
        raw=Path(temp) / "source"
        shutil.copytree(source,raw)
        (raw / P.MANIFEST).unlink()
        mutable={n for n,e in parent["files"].items() if e["role"] in ("learned","optimizer","continuation")}
        for name in mutable:
            P._require((donor / name).is_file(),"donor omitted mutable source member")
            shutil.copyfile(donor / name,raw / name)
        for name,value in expected.items():(raw / name).write_bytes(value)
        description=C.describe_checkpoint(raw)
        candidate=J.create_source_package(raw,out,expected_source_inventory_sha256=P.digest(P._files(raw)),
            protected_source_files=description["unclassified_source_files"],capabilities=parent["capabilities"],
            replay_pins=parent["replay_pins"],evaluation_pins=parent["evaluation_pins"],
            max_source_bytes=job["max_package_bytes"],max_package_bytes=job["max_package_bytes"])
    try:
        for name,entry in parent["files"].items():
            if entry["role"]=="protected" and name not in expected:
                P._require(candidate["files"].get(name)==entry,"candidate changed protected parent bytes")
    except Exception:
        shutil.rmtree(out)
        raise
    return candidate,comparison
