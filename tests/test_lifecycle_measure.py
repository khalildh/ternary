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
