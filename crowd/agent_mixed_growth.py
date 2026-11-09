"""Append-only capacity candidates for complete mixed-v4 source packages.

Model byte work/reference probes require the external resource owner's lease.
This does not issue a native runtime binding, authorize serving, or establish
that capacity caused a failure or that the larger candidate improves quality.
"""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_jobs as J
from crowd import agent_mixed_contract as M
from crowd import agent_mixed_package as S
from grow import core as G
from tern import intref_hybrid_decode as HD
from tern import intref_latent as L

PLAN = "tern-mixed-append-depth-plan-v1"
PLAN_FIELDS = {"format","agent_id","source_package_id","workload_sha256","probes_sha256","additional_layers",
               "matched_updates","capacity_receipt_sha256","capacity_verifier_sha256","plan_id"}
CONTROLS = {"routing_control_sha256","data_coverage_sha256","invocation_control_sha256"}


def _plan_fields(plan):
    P._require(isinstance(plan,dict) and set(plan)==PLAN_FIELDS and plan["format"]==PLAN,
               "unsupported mixed growth plan")
    P._require(isinstance(plan["agent_id"],str) and 0<len(plan["agent_id"])<=128,"selected growth agent required")
    for key in ("source_package_id","workload_sha256","probes_sha256","capacity_receipt_sha256","capacity_verifier_sha256"):
        M._pin(plan[key])
    P._require(type(plan["additional_layers"]) is int and 1<=plan["additional_layers"]<=4 and
        type(plan["matched_updates"]) is int and 1<=plan["matched_updates"]<=100,"bounded selective growth/updates required")


def make_plan(*, agent_id, source_package_id, workload_sha256, probes_sha256, additional_layers,
              matched_updates, capacity_receipt_sha256, capacity_verifier_sha256):
    """Freeze the selected agent, evidence/probes and equal update budget first."""
    body=dict(format=PLAN,agent_id=agent_id,source_package_id=source_package_id,workload_sha256=workload_sha256,
        probes_sha256=probes_sha256,additional_layers=additional_layers,matched_updates=matched_updates,
        capacity_receipt_sha256=capacity_receipt_sha256,capacity_verifier_sha256=capacity_verifier_sha256)
    plan=body | {"plan_id":P.digest(body)}
    _plan_fields(plan)
    return plan


def check_plan(plan, expected_plan_id):
    _plan_fields(plan)
    P._require(plan["plan_id"]==expected_plan_id==P.digest({k:v for k,v in plan.items() if k!="plan_id"}),
               "mixed growth plan differs from external pin")


def _authorize(plan, receipt, verifier):
    keys={"evidence_class","agent_id","source_package_id","workload_sha256","verifier_sha256","hypothesis"}|CONTROLS
    P._require(isinstance(receipt,dict) and set(receipt)==keys and
        receipt["evidence_class"] in ("fixture","observed-capacity-hypothesis") and
        isinstance(receipt["hypothesis"],str) and 0<len(receipt["hypothesis"])<=2048 and
        all(receipt[k]==plan[k] for k in ("agent_id","source_package_id","workload_sha256")) and
        receipt["verifier_sha256"]==plan["capacity_verifier_sha256"] and
        P.digest(receipt)==plan["capacity_receipt_sha256"],"mixed growth capacity witness binding differs")
    for name in CONTROLS:M._pin(receipt[name])
    P._require(callable(verifier) and verifier(deepcopy(plan),deepcopy(receipt)) is True,
               "independent routing, data and invocation controls required for growth")


def _raw_cfg(directory):
    path=Path(directory)/"cfg.npy"
    P._require(path.stat().st_size<=1024,"bounded explicit growth cfg required")
    return np.load(path,allow_pickle=False)


def _window(source, cfg, count):
    path=Path(source)/"window.npy"
    if not path.exists():return None
    raw=C._small(path,"int64",(1+cfg.NL*cfg.H,))
    P._require(np.all(raw>=0),"invalid source window layout")
    return np.concatenate((raw,np.tile(raw[-cfg.H:],count)))


def _blueprint(source, cfg):
    """Reuse the existing exact residual-identity initialization."""
    return G.new_layer(G.read_layer(str(source),cfg.NL-1,False),cfg.F,cfg.F,"copy",np.random.default_rng(0))


def _new_names(cfg, count, blueprint):
    names=set()
    for layer in range(cfg.NL,cfg.NL+count):
        for kind,value in blueprint.items():
            prefix=f"{layer}.{kind}"
            names.update(prefix+suffix for suffix in (".npy",".m.npy",".r2hi.npy",".r2lo.npy",".ct.npy"))
            if not value.gain:names.add(prefix+".e.npy")
    return names


def _structure(source, candidate, a, b, plan):
    count=plan["additional_layers"];cfg=G.load_cfg(source)
    expected=_raw_cfg(source).copy();expected[2]+=count
    P._require(np.array_equal(_raw_cfg(candidate),expected),"mixed growth may change only appended depth")
    window=_window(source,cfg,count);candidate_window=Path(candidate)/"window.npy"
    if window is None:P._require(not candidate_window.exists(),"growth added a window override")
    else:
        actual=C._small(candidate_window,"int64",window.shape)
        P._require(np.array_equal(actual,window),"growth changed existing window rows or new-layer template")
    for key in ("capabilities","replay_pins","evaluation_pins"):
        P._require(a[key]==b[key],"mixed growth changed protected "+key)
    P._require(b["profile"]==(a["profile"]|{"layers":cfg.NL+count}),"mixed growth changed continuation profile")
    exceptions={"cfg.npy"}|({"window.npy"} if window is not None else set())
    for name,entry in a["files"].items():
        if name not in exceptions:
            P._require(b["files"].get(name)==entry,"growth changed existing bytes or role: "+name)
    blueprint=_blueprint(source,cfg)
    P._require(set(b["files"])-set(a["files"])==_new_names(cfg,count,blueprint),"unexpected appended layer inventory")
    continuation=deepcopy(a["continuation"])
    for layer in range(cfg.NL,cfg.NL+count):
        actual=G.read_layer(str(candidate),layer,True)
        P._require(actual.keys()==blueprint.keys(),"appended layer tensor families differ")
        for name,expected in blueprint.items():
            value=actual[name]
            P._require(np.array_equal(value.P,expected.P) and np.array_equal(value.e,expected.e) and
                value.c==value.t==0 and not any(value.r2) and not np.any(value.m),
                "appended layer is not the pinned zero-residual/fresh-optimizer template")
            continuation["base_rule_domains"][f"{layer}.{name}"]=dict(bias_q32=0,steps=0)
    P._require(b["continuation"]==continuation,"mixed growth changed carried counters, schedule cursors or latent state")
    return dict(format="mixed-append-depth-rebind-staging-v1",plan_id=plan["plan_id"],agent_id=plan["agent_id"],
        source_package_id=a["package_id"],candidate_package_id=b["package_id"],source_layers=cfg.NL,
        candidate_layers=cfg.NL+count,structural_changes=sorted(exceptions),
        existing_files_preserved=len(a["files"])-len(exceptions),new_layer_files=len(_new_names(cfg,count,blueprint)),
        protected_interfaces_preserved=True,carried_mixed_state_preserved=True,initial_reference_probes_verified=False,
        native_rebind_required=True,native_rebind_verified=False,serving_authority=False,
        capacity_benefit_measured=False,quality_promoted=False)


def create_candidate(source, out, plan, *, expected_plan_id, capacity_receipt, capacity_verifier,
                     max_source_bytes=64<<20,max_candidate_bytes=64<<20):
    """Materialize an unqualified package; old bytes are linked only in staging.

    All writes land in fresh candidate paths. The source's cfg/window are never
    hardlinked into a path written by the growth operation. Same-volume staging
    avoids an extra full copy before the portable serializer copies the package.
    """
    plan=deepcopy(plan);check_plan(plan,expected_plan_id)
    receipt=deepcopy(capacity_receipt);_authorize(plan,receipt,capacity_verifier)
    source,out=Path(source),Path(out);P._disjoint(source,out)
    P._require(not out.exists() and not out.is_symlink() and out.parent.is_dir(),"fresh mixed growth destination required")
    a=S.check_source_package(source,plan["source_package_id"],max_package_bytes=max_source_bytes)
    J._no_ambient_fallback(source,a)
    P._require(source.stat().st_dev==out.parent.stat().st_dev,"mixed growth staging must share the source volume")
    cfg=G.load_cfg(source);count=plan["additional_layers"]
    P._require(cfg.NL+count<=31,"mixed growth exceeds native depth bound")
    blueprint=_blueprint(source,cfg);new=_new_names(cfg,count,blueprint)
    P._require(not new&set(a["files"]),"appended layer files already exist in source")
    with tempfile.TemporaryDirectory(prefix="mixed-growth-stage-",dir=out.parent) as temporary:
        stage=Path(temporary)
        for name in a["files"]:
            if name in ("cfg.npy","window.npy"):continue
            target=stage/name;target.parent.mkdir(parents=True,exist_ok=True)
            os.link(source/name,target)
        vector=_raw_cfg(source).copy();vector[2]+=count;np.save(stage/"cfg.npy",vector)
        window=_window(source,cfg,count)
        if window is not None:np.save(stage/"window.npy",window)
        for layer in range(cfg.NL,cfg.NL+count):
            for name,value in blueprint.items():G.write(str(stage),f"{layer}.{name}",value)
        description=M.describe_checkpoint(stage)
        b=S.create_source_package(stage,out,expected_source_inventory_sha256=P.digest(P._files(stage)),
            protected_source_files=description["unclassified_source_files"],capabilities=a["capabilities"],
            replay_pins=a["replay_pins"],evaluation_pins=a["evaluation_pins"],
            max_source_bytes=max_candidate_bytes,max_package_bytes=max_candidate_bytes)
    result=validate_structure(source,out,plan,expected_plan_id=expected_plan_id,expected_candidate_id=b["package_id"],
        max_source_bytes=max_source_bytes,max_candidate_bytes=max_candidate_bytes)
    result["capacity_evidence_class"]=receipt["evidence_class"]
    return b,result


def validate_structure(source, candidate, plan, *, expected_plan_id, expected_candidate_id,
                       max_source_bytes=64<<20,max_candidate_bytes=64<<20):
    check_plan(plan,expected_plan_id);P._disjoint(source,candidate)
    a=S.check_source_package(source,plan["source_package_id"],max_package_bytes=max_source_bytes)
    b=S.check_source_package(candidate,expected_candidate_id,max_package_bytes=max_candidate_bytes)
    J._no_ambient_fallback(source,a);J._no_ambient_fallback(candidate,b)
    return _structure(source,candidate,a,b,plan)


def _probe_arrays(probes, expected_sha256, cfg, kmax):
    P._require(isinstance(probes,dict) and set(probes)=={"tokens","reason_steps_after"} and
        P.digest(probes)==expected_sha256,"mixed growth probes differ from frozen pin")
    rows,actions=probes["tokens"],probes["reason_steps_after"]
    P._require(isinstance(rows,list) and isinstance(actions,list) and 0<len(rows)==len(actions)<=8,
               "bounded growth probe row count required")
    size=len(rows[0]) if isinstance(rows[0],list) else 0
    P._require(0<size and size*len(rows)<=64 and all(isinstance(row,list) and len(row)==size and
        all(type(v) is int and 0<=v<cfg.V for v in row) for row in rows),"bounded rectangular growth token probes required")
    P._require(all(isinstance(row,list) and len(row)==size and all(type(v) is int and 0<=v<=kmax for v in row)
        for row in actions),"invalid supplied growth reason-step schedule")
    return np.asarray(rows,dtype=np.int64),actions


def _array_pin(value):
    if value is None:return None
    a=np.ascontiguousarray(value)
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())


def _probes(directory, tokens, actions, original_layers):
    words,groups=G.scores(directory,tokens)
    forward=dict(words=_array_pin(words),groups=_array_pin(groups));del words,groups
    cfg,params=HD.load_params(str(directory),cfg=G.load_cfg(directory))
    latent=L.load(directory,cfg);rows=[];nonzero_latent=False
    for row,counts in zip(tokens,actions):
        dec=HD.Decoder(cfg,params,rows=1,tmax=len(row),qlevels=HD.qlevels_of(directory),window=HD.window_of(directory))
        state=L.new_state(cfg,total_max=64*max(1,latent.kmax));positions=[]
        def record(scores):
            positions.append(dict(words=_array_pin(scores),groups=_array_pin(getattr(dec,"gl",None)),
                z=_array_pin(state.z),k=state.k,total=state.total,position=dec.pos))
        for token,count in zip(row,counts):
            L.commit(state);L.apply(dec,latent,state);record(dec.step([token]))
            for _ in range(count):
                record(L.reason_step(dec,latent,state))
                nonzero_latent=nonzero_latent or bool(np.any(state.z))
        rows.append(dict(positions=positions,old_cache=[_array_pin(getattr(dec,name)[:original_layers])
            for name in ("KT","VT","KS","VS")]))
    return dict(forward=forward,incremental=rows,nonzero_latent_state_observed=nonzero_latent)


def verify_reference_probes(source,candidate,plan,probes,*,expected_plan_id,expected_candidate_id,
                            max_source_bytes=64<<20,max_candidate_bytes=64<<20):
    """Reference-only exact word/group/latent/cache evidence on frozen probes."""
    result=validate_structure(source,candidate,plan,expected_plan_id=expected_plan_id,
        expected_candidate_id=expected_candidate_id,max_source_bytes=max_source_bytes,max_candidate_bytes=max_candidate_bytes)
    cfg=G.load_cfg(source);latent=L.load(source,cfg)
    tokens,actions=_probe_arrays(probes,plan["probes_sha256"],cfg,latent.kmax)
    a=_probes(source,tokens,actions,cfg.NL);b=_probes(candidate,tokens,actions,cfg.NL)
    P._require(a==b,"mixed growth changed a frozen word/group/latent/cache probe")
    result.update(initial_reference_probes_verified=True,probes_sha256=plan["probes_sha256"],
        output_digest=P.digest(a),probe_tokens=int(tokens.size),supplied_reason_steps=sum(map(sum,actions)),
        grouped_scores_checked=bool(cfg.NG),original_layer_cache_checked=True,
        nonzero_latent_state_observed=a["nonzero_latent_state_observed"],learned_actions_verified=False)
    return result


def validate_matched_jobs(source,candidate,inputs,plan,baseline_job,grown_job,*,expected_plan_id,
                          expected_candidate_id,expected_baseline_job_sha256,expected_grown_job_sha256,opted_in):
    """Authenticate equal continuation visits; execution and quality stay separate."""
    from crowd import agent_mixed_data as D
    from crowd import agent_mixed_jobs as W
    P._require(opted_in is True,"explicit matched growth compute opt-in required")
    check_plan(plan,expected_plan_id)
    a=W.validate_job(baseline_job,source,inputs,expected_job_sha256=expected_baseline_job_sha256,
        current_package_id=plan["source_package_id"],opted_in=opted_in)
    b=W.validate_job(grown_job,candidate,inputs,expected_job_sha256=expected_grown_job_sha256,
        current_package_id=expected_candidate_id,opted_in=opted_in)
    P._disjoint(source,candidate)
    structure=_structure(source,candidate,a,b,plan)
    P._require(baseline_job["steps"]==grown_job["steps"]==plan["matched_updates"] and
        all(baseline_job[key]==grown_job[key] for key in ("trainer_sha256","ckpt_every","inputs","executor_profile")) and
        all(baseline_job["receipt"][key]==grown_job["receipt"][key] for key in ("evidence_class","verifier_sha256")),
        "growth and original-size jobs do not share the frozen inputs/update budget")
    raw=C._text(Path(inputs)/D.LOGICAL)
    logical=M.validate_logical(raw,expected_sha256=baseline_job["inputs"]["logical_schedule_sha256"])
    cursors=list(a["continuation"]["bucket_cursors"]);position=a["continuation"]["next_schedule_position"]
    visits=[]
    for _ in range(plan["matched_updates"]):
        index=logical["order"][position];entry=logical["buckets"][index]
        visits.append(dict(bucket=entry["id"],**{"class":entry["class"]},record=cursors[index],N=entry["N"],K=entry["K"]))
        cursors[index]=(cursors[index]+1)%entry["S"]
        position=(position+1)%len(logical["order"])
    body=dict(format="mixed-matched-growth-jobs-v1",plan_id=expected_plan_id,agent_id=plan["agent_id"],
        baseline_job_sha256=expected_baseline_job_sha256,grown_job_sha256=expected_grown_job_sha256,
        source_package_id=a["package_id"],candidate_package_id=b["package_id"],growth_structure_sha256=P.digest(structure),
        workload_sha256=plan["workload_sha256"],evaluation_pins=a["evaluation_pins"],visits=visits,
        matched_updates=len(visits),matched_input_positions=sum(v["N"] for v in visits),
        matched_target_cells=sum(v["N"]*(v["K"]+1) for v in visits),target_cells_include_masked=True,
        next_schedule_position=position,next_bucket_cursors=cursors,
        source_training_evidence_class=baseline_job["receipt"]["evidence_class"],
        execution_measured=False,capacity_benefit_measured=False,quality_promoted=False)
    return body|{"pair_sha256":P.digest(body)}
