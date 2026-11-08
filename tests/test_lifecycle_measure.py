"""Receipt schema/negative gates only; no timings or model measurements invented."""

import copy

import pytest

from tfs import lifecycle_measure as M
from tfs import lifecycle_network as L


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("TERN_NO_GPU", "1")


def fixture_verifier(case, row, witness):
    assert witness == "explicit schema fixture"
    return M.RunAuthentication(L.digest(row), L.digest(case), "fixture-script", None,
                               ("a" * 64,), ("b" * 64,), "c" * 64)


def test_fixed_workload_missing_costs_remain_unmeasured():
    plan = M.workload_plan()
    assert len(plan["cases"]) == 8 and plan["seed"] == 7
    reports = []
    for arm in plan["arms"][:2]:
        recorder = M.TrialRecorder(plan, arm, expected_plan_id=plan["plan_id"],
                                    verifier=fixture_verifier, expected_verifier_sha256="c" * 64)
        for case in plan["cases"]:
            recorder.record(case["case_id"], case["answer"], dict.fromkeys(M.FIELDS), "explicit schema fixture")
        report = recorder.finish()
        assert report["exact_successes"] == 8
        assert report["unmeasured"] == list(M.FIELDS)
        assert all(v is None for v in report["totals"].values())
        reports.append(report)
    # The test's explicit trust callback authenticates only these local fixture
    # artifacts. A self-computed report hash is not an authentication mechanism.
    known = {r["report_sha256"] for r in reports}
    compared = M.compare_reports(plan, reports, expected_plan_id=plan["plan_id"],
                                  authenticate_report=lambda r: r["report_sha256"] in known)
    assert compared["pending_arms"] == ["learned-specialist-delegation"]
    assert not compared["specialization_improvement_established"]
    forged = copy.deepcopy(reports[0])
    forged["arm"] = "learned-specialist-delegation"
    forged["report_sha256"] = L.digest({k: v for k, v in forged.items() if k != "report_sha256"})
    with pytest.raises(ValueError, match="not authenticated"):
        M.compare_reports(plan, [forged], expected_plan_id=plan["plan_id"],
                            authenticate_report=lambda r: r["report_sha256"] in known)


def test_actor_abi_and_native_origin_are_required_for_learned_arm():
    plan = M.workload_plan()
    with pytest.raises(ValueError, match="compiled actor ABI"):
        M.TrialRecorder(plan, plan["arms"][2], expected_plan_id=plan["plan_id"],
                          verifier=fixture_verifier, expected_verifier_sha256="c" * 64)
    recorder = M.TrialRecorder(plan, plan["arms"][2], expected_plan_id=plan["plan_id"], verifier=fixture_verifier,
                              expected_verifier_sha256="c" * 64, actor_abi_sha256="d" * 64,
                              actor_abi_file_sha256="e" * 64)
    with pytest.raises(ValueError, match="cannot establish learned"):
        recorder.record("chain-00", 49, dict.fromkeys(M.FIELDS), "explicit schema fixture")


def test_case_drop_budget_overrun_and_boolean_verifier_fail_closed():
    plan = M.workload_plan()
    recorder = M.TrialRecorder(plan, plan["arms"][0], expected_plan_id=plan["plan_id"],
                                verifier=fixture_verifier, expected_verifier_sha256="c" * 64)
    with pytest.raises(ValueError, match="incomplete"):
        recorder.finish()
    measurements = dict.fromkeys(M.FIELDS)
    measurements["calls"] = 9
    with pytest.raises(ValueError, match="budget exceeded"):
        recorder.record("chain-00", 49, measurements, "explicit schema fixture")
    recorder.verifier = lambda *_: True
    with pytest.raises(ValueError, match="authenticated row"):
        recorder.record("chain-00", 49, dict.fromkeys(M.FIELDS), "explicit schema fixture")


def test_model_origin_label_without_actor_and_transport_correlation_is_insufficient():
    plan = M.workload_plan()

    def synthetic_origin(_case, row, _witness):
        return M.RunAuthentication(L.digest(row), "f" * 64, "native-model-actor", "d" * 64,
                                   ("a" * 64,), ("b" * 64,), "c" * 64, actor_abi_file_sha256="e" * 64)

    recorder = M.TrialRecorder(plan, plan["arms"][2], expected_plan_id=plan["plan_id"],
        verifier=synthetic_origin, expected_verifier_sha256="c" * 64,
        actor_abi_sha256="d" * 64, actor_abi_file_sha256="e" * 64)
    with pytest.raises(ValueError, match="remain distinct"):
        recorder.record("chain-00", 49, dict.fromkeys(M.FIELDS), "synthetic metadata; no actual model origin")


def populated_recorder(*, verifier=fixture_verifier):
    plan = M.workload_plan()
    recorder = M.TrialRecorder(plan, plan["arms"][0], expected_plan_id=plan["plan_id"],
        verifier=verifier, expected_verifier_sha256="c" * 64)
    measurements = dict.fromkeys(M.FIELDS)
    measurements["calls"] = 1
    for case in plan["cases"]:
        recorder.record(case["case_id"], case["answer"], measurements, "explicit schema fixture")
    return recorder, plan, measurements


def test_caller_metrics_cannot_change_verified_costs_or_exceed_budget_after_record():
    recorder, plan, measurements = populated_recorder()
    measurements["calls"] = 99
    measurements["latency_us"] = 0
    report = recorder.finish()
    assert report["totals"]["calls"] == len(plan["cases"])
    assert report["totals"]["latency_us"] is None
    for row, auth in zip(report["rows"], report["authentication"]):
        assert row["measurements"]["calls"] == 1
        assert auth["row_sha256"] == L.digest(row)


def test_constructor_owns_the_pinned_plan_and_preserves_original_budgets():
    plan = M.workload_plan()
    original = copy.deepcopy(plan)
    recorder = M.TrialRecorder(plan, plan["arms"][0], expected_plan_id=plan["plan_id"],
        verifier=fixture_verifier, expected_verifier_sha256="c" * 64)
    plan["budget"]["calls"] = 99
    plan["cases"][0]["answer"] = -1
    measurements = dict.fromkeys(M.FIELDS)
    measurements["calls"] = 9
    with pytest.raises(ValueError, match="budget exceeded"):
        recorder.record("chain-00", 49, measurements, "explicit schema fixture")
    for case in original["cases"]:
        recorder.record(case["case_id"], case["answer"], dict.fromkeys(M.FIELDS), "explicit schema fixture")
    report = recorder.finish()
    assert report["plan_id"] == original["plan_id"] and report["exact_successes"] == 8


def test_verifier_cannot_mutate_accepted_rows_or_the_frozen_case():
    retained = []

    def verifier(case, row, witness):
        auth = fixture_verifier(case, row, witness)
        retained.append((case, row))
        row["measurements"]["calls"] = 99
        case["answer"] = -1
        return auth

    recorder, plan, _ = populated_recorder(verifier=verifier)
    retained[0][1]["answer"] = -1
    report = recorder.finish()
    assert report["exact_successes"] == 8 and report["totals"]["calls"] == 8
    assert report["rows"][0]["case_sha256"] == L.digest(plan["cases"][0])


def test_verification_must_authenticate_the_original_validated_row():
    def verifier(case, row, witness):
        row["measurements"]["calls"] = 99
        return fixture_verifier(case, row, witness)

    with pytest.raises(ValueError, match="authenticated row"):
        populated_recorder(verifier=verifier)


def test_finished_report_is_detached_and_internal_row_tampering_fails_closed():
    recorder, _, _ = populated_recorder()
    first = recorder.finish()
    pin = first["report_sha256"]
    first["rows"][0]["measurements"]["calls"] = 99
    first["authentication"][0]["row_sha256"] = "0" * 64
    second = recorder.finish()
    assert second["report_sha256"] == pin and second["totals"]["calls"] == 8
    recorder.rows["chain-00"]["measurements"]["calls"] = 99
    with pytest.raises(ValueError, match="changed after verification"):
        recorder.finish()


def test_internal_plan_changes_are_rejected_before_record_and_finish():
    recorder, _, _ = populated_recorder()
    recorder.plan["budget"]["calls"] = 99
    with pytest.raises(ValueError, match="plan changed"):
        recorder.finish()
    with pytest.raises(ValueError, match="plan changed"):
        recorder.record("unknown", 0, dict.fromkeys(M.FIELDS), "explicit schema fixture")


def test_report_authentication_and_caller_mutations_cannot_change_comparison():
    recorder, plan, _ = populated_recorder()
    report = recorder.finish()
    original = copy.deepcopy(report)

    def authenticate(candidate):
        accepted = candidate == original
        candidate["rows"][0]["measurements"]["calls"] = 99
        candidate["exact_successes"] = 0
        return accepted

    comparison = M.compare_reports(plan, [report], expected_plan_id=plan["plan_id"],
        authenticate_report=authenticate)
    assert report == original and comparison["reports"] == [original]
    report["rows"][0]["measurements"]["calls"] = 99
    assert comparison["reports"][0] == original
    assert comparison["specialization_improvement_established"] is False
