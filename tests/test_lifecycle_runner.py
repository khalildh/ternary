"""Bound runner schema fixtures; no model, actor, network or measured cost evidence."""
import copy

import pytest

from tfs import lifecycle_measure as M
from tfs import lifecycle_network as L
from tfs import lifecycle_runner as R


def binding(plan,arm,*,scope="fixture",serialized=True):
    actor=dict(actor_abi_sha256="d"*64,actor_abi_file_sha256="e"*64) if arm==R.LEARNED else {}
    return R.make_binding(plan,expected_plan_id=plan["plan_id"],arm=arm,scope=scope,
        package_ids=("a"*64,),descriptor_ids=("b"*64,),verifier_sha256="c"*64,
        deployment=dict(physical_hosts=1,gpu_serialized=serialized,delay_profile_sha256=None),**actor)


def run_fixture(plan,bound,*,execute=None,verify=None,opted_in=True,binding_pin=None):
    answers={c["case_id"]:c["answer"] for c in plan["cases"]}
    baseline=bound["arm"]==R.BASELINE
    def executor(request):
        assert isinstance(request,R.TrialRequest) and not hasattr(request,"answer")
        assert request.seed==7 and request.call_budget==8 and request.token_budget==512
        assert request.question==next(c["question"] for c in plan["cases"] if c["case_id"]==request.case_id)
        answer=answers[request.case_id]
        if baseline and request.case_id=="chain-07":answer=None
        if not baseline and request.case_id=="chain-00":answer=-1
        measures=dict.fromkeys(M.FIELDS)
        measures.update(calls=1 if baseline else 2,latency_us=100 if baseline else 120,
                        peak_memory_bytes=(1000 if baseline else 1100)+int(request.case_id[-1]))
        if not baseline:measures["model_tokens"]=0
        return R.CaseObservation(answer,measures,dict(fixture_case=request.case_id,scope="synthetic"))
    def verifier(request,case,row,witness):
        assert witness["fixture_case"]==request.case_id==case["case_id"]
        return M.RunAuthentication(L.digest(row),L.digest(witness),"fixture-script",None,
                                   request.package_ids,request.descriptor_ids,"c"*64)
    return R.run_arm(plan,bound,expected_plan_id=plan["plan_id"],
        expected_binding_sha256=binding_pin or bound["binding_sha256"],
        execute_case=execute or executor,verify_run=verify or verifier,opted_in=opted_in)


def compare(plan,runs,*,verify=lambda _:True,pins=None):
    pins={r["binding"]["arm"]:r["run_sha256"] for r in runs} if pins is None else pins
    return R.compare_runs(plan,runs,expected_plan_id=plan["plan_id"],expected_run_sha256s=pins,authenticate_run=verify)


def test_dispatch_keeps_zero_distinct_from_absent_and_compares_matched_costs():
    plan=M.workload_plan();baseline=run_fixture(plan,binding(plan,plan["arms"][0]));other=run_fixture(plan,binding(plan,plan["arms"][1]))
    assert baseline["report"]["rows"][-1]["answer"] is None and not baseline["report"]["rows"][-1]["exact_success"]
    assert other["report"]["rows"][-1]["answer"]==0 and other["report"]["rows"][-1]["exact_success"]
    result=compare(plan,[baseline,other]);paired=result["paired_vs_local"][plan["arms"][1]]
    assert paired["gained"]==paired["lost"]==1
    assert paired["totals_delta"]["calls"]==8 and paired["totals_delta"]["latency_us"]==160
    assert paired["totals_delta"]["peak_memory_bytes"]==100 and paired["totals_delta"]["model_tokens"] is None
    assert result["pending_arms"]==[R.LEARNED] and result["declared_scope"]=="fixture"
    assert not result["specialization_improvement_established"]


@pytest.mark.parametrize("fault",["opt-out","stale-binding","unwitnessed","identity","verifier-boolean"])
def test_runner_requires_opt_in_bound_execution_and_independent_observation(fault):
    plan=M.workload_plan();bound=binding(plan,R.BASELINE)
    kwargs={}
    if fault=="opt-out":kwargs.update(opted_in=False,execute=lambda _:pytest.fail('no executor'))
    elif fault=="stale-binding":kwargs.update(binding_pin="f"*64,execute=lambda _:pytest.fail('no executor'))
    elif fault=="unwitnessed":kwargs["execute"]=lambda _:R.CaseObservation(None,dict.fromkeys(M.FIELDS),None)
    elif fault=="verifier-boolean":kwargs["verify"]=lambda *_:True
    else:
        kwargs["verify"]=lambda req,_c,row,w:M.RunAuthentication(L.digest(row),L.digest(w),"fixture-script",None,
                                      ("f"*64,),req.descriptor_ids,"c"*64)
    with pytest.raises(ValueError):run_fixture(plan,bound,**kwargs)


def synthetic_learned(plan,*,fault=None):
    """Tests the observed schema with stubs, never attests a real observed run."""
    bound=binding(plan,R.LEARNED,scope="observed")
    answers={c["case_id"]:c["answer"] for c in plan["cases"]}
    def executor(req):
        answer=None if req.case_id=="chain-07" else answers[req.case_id]
        return R.CaseObservation(answer,dict.fromkeys(M.FIELDS),dict(synthetic_case=req.case_id))
    def verifier(req,_case,row,witness):
        i=int(req.case_id[-1])+1
        nonce=(1 if fault=="reuse-nonce" else i,2,3,4)
        ids=() if row["answer"] is None or fault=="no-correlation" else (1,)
        return M.RunAuthentication(L.digest(row),L.digest(witness),
            "fixture-script" if fault=="wrong-origin" else "native-model-actor","d"*64,req.package_ids,
            req.descriptor_ids,"c"*64,actor_abi_file_sha256="e"*64,run_nonce=nonce,
            actor_ticket_ids=ids,actor_request_ids=ids,ttl_envelope_ids=(f"{i:032x}",) if ids else ())
    return run_fixture(plan,bound,execute=executor,verify=verifier)


def test_learned_no_answer_stays_failure_even_without_a_remote_request():
    plan=M.workload_plan();run=synthetic_learned(plan);report=run["report"]
    assert report["exact_successes"]==7 and report["rows"][-1]["answer"] is None
    assert not report["rows"][-1]["exact_success"] and report["authentication"][-1]["ttl_envelope_ids"]==()
    assert not compare(plan,[run])["specialization_improvement_established"]


@pytest.mark.parametrize("fault",["no-correlation","wrong-origin","reuse-nonce"])
def test_learned_qualified_rows_cannot_use_fixture_origin_or_replay(fault):
    with pytest.raises(ValueError):synthetic_learned(M.workload_plan(),fault=fault)


def test_fixture_deployment_cannot_advertise_learned_arm():
    with pytest.raises(ValueError,match="observed scope"):binding(M.workload_plan(),R.LEARNED)


def test_comparison_rejects_changed_summary_even_with_new_outer_hash():
    plan=M.workload_plan();run=run_fixture(plan,binding(plan,R.BASELINE));run=copy.deepcopy(run)
    report=run["report"];report["totals"]["calls"]+=1
    report["report_sha256"]=L.digest({k:v for k,v in report.items() if k!="report_sha256"})
    run["run_sha256"]=L.digest({k:v for k,v in run.items() if k!="run_sha256"})
    with pytest.raises(ValueError,match="summary differs"):compare(plan,[run])


def test_comparison_requires_externally_pinned_scope_and_deployment():
    plan=M.workload_plan();first=run_fixture(plan,binding(plan,R.BASELINE));other=run_fixture(plan,binding(plan,plan["arms"][1],serialized=False))
    with pytest.raises(ValueError,match="deployment differs"):compare(plan,[first,other])
    with pytest.raises(ValueError,match="authentication"):compare(plan,[first],verify=lambda _:False)
    with pytest.raises(ValueError,match="unpinned"):compare(plan,[first],pins={R.BASELINE:"f"*64})
