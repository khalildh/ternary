"""Matched workload dispatch with independent per-case run authentication.

Adapters are supplied by the resource owner. This runner grants no GPU lease,
contains no router, and never passes the judge's answer into an executor.
"""
from copy import deepcopy
from dataclasses import dataclass

from . import lifecycle_measure as M
from . import lifecycle_network as L

BINDING = "tern-lifecycle-arm-binding-v1"
RUN = "tern-lifecycle-bound-run-v1"
LEARNED = "learned-specialist-delegation"
BASELINE = "single-agent-local-tools"
ORIGINS = {BASELINE:("native-local-model","native-model-actor"),
           "scripted-network-routing":("scripted-network-routing",),LEARNED:("native-model-actor",)}


def _need(ok,why):
    if not ok:raise ValueError(why)


def _pin(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _check_plan(plan,expected):
    _need(plan.get("plan_id")==expected==L.digest({k:v for k,v in plan.items() if k!="plan_id"}),
          "workload differs from external plan pin")
    cases=plan["cases"];budget=plan["budget"]
    _need(plan["judge"]=="exact-integer-v1" and 0<len(cases)<=128 and len(plan["arms"])==len(set(plan["arms"])) and
        all(arm in ORIGINS for arm in plan["arms"]) and BASELINE in plan["arms"] and
        type(plan["seed"]) is int and 0<=plan["seed"]<2**32 and set(budget)=={"calls","tokens"} and
        all(type(v) is int and v>0 for v in budget.values()),"unsupported matched workload profile")
    _need(all(isinstance(c.get("case_id"),str) and c["case_id"] and isinstance(c.get("question"),str) and
        c["question"] and type(c.get("answer")) is int for c in cases) and
        len({c["case_id"] for c in cases})==len(cases),"workload requires unique natural cases and integer judges")


def _check_binding(binding,plan,expected):
    fields={"format","plan_id","arm","scope","package_ids","descriptor_ids","verifier_sha256",
        "actor_abi_sha256","actor_abi_file_sha256","deployment","binding_sha256"}
    _need(isinstance(binding,dict) and set(binding)==fields and binding["format"]==BINDING and
        binding["plan_id"]==plan["plan_id"] and binding["arm"] in plan["arms"] and
        binding["binding_sha256"]==expected==L.digest({k:v for k,v in binding.items() if k!="binding_sha256"}),
        "arm binding differs from external pin")
    package_ids,descriptor_ids=binding["package_ids"],binding["descriptor_ids"]
    _need(isinstance(package_ids,list) and isinstance(descriptor_ids,list) and 0<len(package_ids)==len(descriptor_ids)<=16 and
        all(_pin(v) for v in package_ids+descriptor_ids) and _pin(binding["verifier_sha256"]),"invalid bound run identities")
    scope=binding["scope"];actor=(binding["actor_abi_sha256"],binding["actor_abi_file_sha256"])
    _need(scope in ("fixture","observed") and (all(_pin(v) for v in actor) or actor==(None,None)) and
        (binding["arm"]!=LEARNED or (scope=="observed" and all(_pin(v) for v in actor))),
        "learned arm requires observed scope and both actor ABI pins")
    deployment=binding["deployment"]
    _need(isinstance(deployment,dict) and set(deployment)=={"physical_hosts","gpu_serialized","delay_profile_sha256"} and
        type(deployment["physical_hosts"]) is int and 1<=deployment["physical_hosts"]<=16 and
        type(deployment["gpu_serialized"]) is bool and
        (deployment["delay_profile_sha256"] is None or _pin(deployment["delay_profile_sha256"])) and
        (scope!="fixture" or deployment["physical_hosts"]==1),"unsupported matched deployment declaration")


def make_binding(plan, *, expected_plan_id, arm, scope, package_ids, descriptor_ids, verifier_sha256, deployment,
                 actor_abi_sha256=None,actor_abi_file_sha256=None):
    _check_plan(plan,expected_plan_id)
    body=dict(format=BINDING,plan_id=expected_plan_id,arm=arm,scope=scope,package_ids=list(package_ids),
        descriptor_ids=list(descriptor_ids),verifier_sha256=verifier_sha256,actor_abi_sha256=actor_abi_sha256,
        actor_abi_file_sha256=actor_abi_file_sha256,deployment=deepcopy(deployment))
    result=body|{"binding_sha256":L.digest(body)}
    _check_binding(result,plan,result["binding_sha256"])
    return result


@dataclass(frozen=True)
class TrialRequest:
    plan_id: str
    arm: str
    case_id: str
    question: str
    seed: int
    call_budget: int
    token_budget: int
    package_ids: tuple[str,...]
    descriptor_ids: tuple[str,...]


@dataclass(frozen=True)
class CaseObservation:
    answer: int | None
    measurements: dict
    witness: object


def _matches_origin(origin,binding):
    return isinstance(origin,str) and (origin.startswith("fixture-") if binding["scope"]=="fixture"
                                      else origin in ORIGINS[binding["arm"]])


def run_arm(plan,binding,*,expected_plan_id,expected_binding_sha256,execute_case,verify_run,opted_in):
    """Run every case through a caller-supplied, resource-owned adapter.

    Expected failures return a witnessed CaseObservation with answer=None;
    unwitnessed exceptions are not converted into invented measurements.
    """
    _need(opted_in is True and callable(execute_case) and callable(verify_run),
          "explicit benchmark opt-in, executor and independent verifier required")
    plan,binding=deepcopy(plan),deepcopy(binding)
    _check_plan(plan,expected_plan_id);_check_binding(binding,plan,expected_binding_sha256)
    packages,descriptors=tuple(binding["package_ids"]),tuple(binding["descriptor_ids"])
    requests={c["case_id"]:TrialRequest(expected_plan_id,binding["arm"],c["case_id"],c["question"],plan["seed"],
        plan["budget"]["calls"],plan["budget"]["tokens"],packages,descriptors) for c in plan["cases"]}
    nonces=set()

    def authenticate(case,row,witness):
        answered=row["answer"] is not None
        auth=verify_run(requests[case["case_id"]],case,row,witness)
        _need(isinstance(auth,M.RunAuthentication) and auth.package_ids==packages and auth.descriptor_ids==descriptors and
            _pin(auth.action_trace_sha256) and _matches_origin(auth.origin,binding) and auth.actor_abi_sha256==binding["actor_abi_sha256"] and
            auth.actor_abi_file_sha256==binding["actor_abi_file_sha256"],"verified run identity/origin differs from arm binding")
        if binding["arm"]==LEARNED:
            _need(M._valid_actor_correlation(auth.run_nonce,auth.actor_ticket_ids,auth.actor_request_ids,
                auth.ttl_envelope_ids,answered),"learned run correlation is incomplete")
            nonce=tuple(auth.run_nonce)
            _need(nonce not in nonces,"learned workload reused a RunContext nonce")
            nonces.add(nonce)
        return auth

    recorder=M.TrialRecorder(plan,binding["arm"],expected_plan_id=expected_plan_id,verifier=authenticate,
        expected_verifier_sha256=binding["verifier_sha256"],actor_abi_sha256=binding["actor_abi_sha256"],
        actor_abi_file_sha256=binding["actor_abi_file_sha256"])
    for case in plan["cases"]:
        observation=execute_case(requests[case["case_id"]])
        _need(isinstance(observation,CaseObservation) and observation.witness is not None,
              "every workload case requires a witnessed observation")
        recorder.record(case["case_id"],observation.answer,observation.measurements,observation.witness)
    body=dict(format=RUN,binding=binding,report=recorder.finish())
    return body|{"run_sha256":L.digest(body)}


def _check_rows(report,binding,plan):
    rows,authentication=report["rows"],report["authentication"]
    _need(len(rows)==len(authentication)==len(plan["cases"]),"matched run omitted cases")
    nonces=set()
    for row,auth,case in zip(rows,authentication,plan["cases"]):
        answer=row["answer"];measures=row["measurements"]
        _need(row["case_id"]==case["case_id"] and row["case_sha256"]==L.digest(case) and row["plan_id"]==plan["plan_id"] and
            (answer is None or type(answer) is int) and row["exact_success"] is (answer is not None and answer==case["answer"]) and
            set(measures)==set(M.FIELDS) and all(v is None or (type(v) is int and v>=0) for v in measures.values()),
            "run row differs from matched case, judge or measurement schema")
        _need(all(measures[k] is None or measures[k]<=plan["budget"][b] for k,b in (("calls","calls"),("model_tokens","tokens"))),
              "run row exceeds pinned workload budget")
        _need(auth["row_sha256"]==L.digest(row) and list(auth["package_ids"])==binding["package_ids"] and
            list(auth["descriptor_ids"])==binding["descriptor_ids"] and _matches_origin(auth["origin"],binding) and
            _pin(auth["action_trace_sha256"]) and auth["verifier_sha256"]==binding["verifier_sha256"] and
            auth["actor_abi_sha256"]==binding["actor_abi_sha256"] and auth["actor_abi_file_sha256"]==binding["actor_abi_file_sha256"],
            "run row authentication differs")
        if binding["arm"]==LEARNED:
            _need(M._valid_actor_correlation(auth["run_nonce"],auth["actor_ticket_ids"],auth["actor_request_ids"],
                auth["ttl_envelope_ids"],answer is not None),"learned run correlation is incomplete")
            nonce=tuple(auth["run_nonce"]);_need(nonce not in nonces,"learned workload reused a RunContext nonce")
            nonces.add(nonce)
    missing=[key for key in M.FIELDS if any(r["measurements"][key] is None for r in rows)]
    totals={key:None if key in missing else (max if key=="peak_memory_bytes" else sum)(r["measurements"][key] for r in rows)
            for key in M.FIELDS}
    _need(report["totals"]==totals and report["unmeasured"]==missing and
          report["exact_successes"]==sum(r["exact_success"] for r in rows),"run summary differs from authenticated rows")


def compare_runs(plan,runs,*,expected_plan_id,expected_run_sha256s,authenticate_run):
    """Report paired observed differences without assuming a specialization gain."""
    plan,runs,expected_run_sha256s=deepcopy(plan),deepcopy(runs),deepcopy(expected_run_sha256s)
    _check_plan(plan,expected_plan_id);_need(callable(authenticate_run),"independent run authentication required")
    by_arm={};context=None
    for run in runs:
        _need(set(run)=={"format","binding","report","run_sha256"} and run["format"]==RUN,"unknown benchmark run format")
        binding=run["binding"];_check_binding(binding,plan,binding["binding_sha256"])
        arm=binding["arm"]
        _need(arm not in by_arm and run["run_sha256"]==expected_run_sha256s.get(arm)==
            L.digest({k:v for k,v in run.items() if k!="run_sha256"}),"duplicate or unpinned benchmark run")
        _need(authenticate_run(deepcopy(run)) is True,"benchmark run lacks independent authentication")
        key=(binding["scope"],binding["deployment"])
        _need(context is None or context==key,"benchmark evidence scope/deployment differs")
        context=key;report=run["report"]
        _need(report["arm"]==arm and report.get("specialization_improvement_established") is False,
              "benchmark report arm or claim differs")
        _check_rows(report,binding,plan);by_arm[arm]=report
    _need(set(expected_run_sha256s)==set(by_arm),"run pins differ from supplied arm set")
    trusted={report["report_sha256"] for report in by_arm.values()}
    result=M.compare_reports(plan,list(by_arm.values()),expected_plan_id=expected_plan_id,
                             authenticate_report=lambda report:report["report_sha256"] in trusted)
    paired={};base=by_arm.get(BASELINE)
    if base:
        for arm,other in by_arm.items():
            if arm==BASELINE:continue
            outcome=list(zip((r["exact_success"] for r in base["rows"]),(r["exact_success"] for r in other["rows"])))
            paired[arm]=dict(gained=sum(not a and b for a,b in outcome),lost=sum(a and not b for a,b in outcome),
                totals_delta={key:None if base["totals"][key] is None or other["totals"][key] is None else
                    other["totals"][key]-base["totals"][key] for key in M.FIELDS})
    return result|dict(paired_vs_local=paired,declared_scope=context[0] if context else None,
                       declared_deployment=context[1] if context else None)
