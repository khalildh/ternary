"""Passive matched-workload receipts. No router, actor actions or model execution."""

from copy import deepcopy
from dataclasses import asdict, dataclass

from . import lifecycle_network as L

FIELDS = ("calls", "model_tokens", "model_compute", "circuit_steps", "peak_memory_bytes", "latency_us",
          "bytes", "retries", "failure_cost", "verification_us", "donation_us")


def workload_plan():
    # Expected answers are frozen constants, not outputs of the subject router.
    tasks = [([9, 2, 5], 7, 49), ([8, 1, 3], 4, 16), ([7, 7, 2], 3, 27), ([0, 4, 9], 8, 32),
             ([6, 3], 5, 45), ([9, 1, 1, 8], 6, 12), ([2, 4, 5, 8, 1], 9, 27), ([0, 0, 9], 2, 0)]
    cases = [{"case_id": f"chain-{j:02d}", "values": values, "factor": factor, "answer": answer,
              "question": f"Sort {values}, add the two smallest, multiply by {factor}"}
             for j, (values, factor, answer) in enumerate(tasks)]
    return L.experiment_plan(cases, seed=7, calls=8, tokens=512)


@dataclass(frozen=True)
class RunAuthentication:
    """Returned by trusted verifier code; never deserialized from a subject's flags."""
    row_sha256: str
    action_trace_sha256: str
    origin: str
    actor_abi_sha256: str | None
    package_ids: tuple[str, ...]
    descriptor_ids: tuple[str, ...]
    verifier_sha256: str
    actor_abi_file_sha256: str | None = None
    run_nonce: tuple[int, ...] | None = None
    actor_ticket_ids: tuple[int, ...] = ()
    actor_request_ids: tuple[int, ...] = ()
    ttl_envelope_ids: tuple[str, ...] = ()


def _valid_actor_correlation(nonce,tickets,requests,envelopes,answered):
    def u32s(values):
        return isinstance(values,(list,tuple)) and all(type(v) is int and 0<=v<2**32 for v in values)
    return (u32s(nonce) and len(nonce)==4 and u32s(tickets) and u32s(requests) and
            isinstance(envelopes,(list,tuple)) and all(isinstance(v,str) and len(v)==32 for v in envelopes) and
            (not answered or bool(tickets and requests and envelopes)))


class TrialRecorder:
    def __init__(self, plan, arm, *, expected_plan_id, verifier, expected_verifier_sha256,
                 actor_abi_sha256=None, actor_abi_file_sha256=None):
        plan = deepcopy(plan)
        if (plan.get("plan_id") != expected_plan_id or
                L.digest({k: v for k, v in plan.items() if k != "plan_id"}) != expected_plan_id):
            raise ValueError("experiment plan changed")
        if arm not in plan["arms"] or not callable(verifier) or not expected_verifier_sha256:
            raise ValueError("declared arm and pinned independent run verifier required")
        if arm == "learned-specialist-delegation" and (not actor_abi_sha256 or not actor_abi_file_sha256):
            raise ValueError("learned arm requires the pinned compiled actor ABI")
        self.plan, self.arm, self.verifier = plan, arm, verifier
        self.plan_id = expected_plan_id
        self.verifier_pin, self.actor_pin = expected_verifier_sha256, actor_abi_sha256
        self.actor_file_pin = actor_abi_file_sha256
        self.rows, self.authentication = {}, {}

    def _check_plan(self):
        if (self.plan.get("plan_id") != self.plan_id or
                L.digest({k: v for k, v in self.plan.items() if k != "plan_id"}) != self.plan_id):
            raise ValueError("experiment plan changed")

    def record(self, case_id, answer, measurements, witness):
        self._check_plan()
        case = next((c for c in self.plan["cases"] if c["case_id"] == case_id), None)
        if case is None or case_id in self.rows:
            raise ValueError("unknown or duplicate workload case")
        if (answer is not None and type(answer) is not int) or set(measurements) != set(FIELDS):
            raise ValueError("integer or absent answer and complete measurements required (null for unmeasured)")
        if any(v is not None and (type(v) is not int or v < 0) for v in measurements.values()):
            raise ValueError("measurement units are nonnegative integers; timing is microseconds")
        for name, cap in (("calls", "calls"), ("model_tokens", "tokens")):
            if measurements[name] is not None and measurements[name] > self.plan["budget"][cap]:
                raise ValueError("matched task budget exceeded")
        row = {"case_id": case_id, "case_sha256": L.digest(case), "plan_id": self.plan["plan_id"],
               "answer": answer, "exact_success": answer is not None and answer == case["answer"],
               "measurements": deepcopy(measurements)}
        row_sha256 = L.digest(row)
        auth = self.verifier(deepcopy(case), deepcopy(row), witness)
        if (not isinstance(auth, RunAuthentication) or auth.row_sha256 != row_sha256 or
                auth.verifier_sha256 != self.verifier_pin or not auth.action_trace_sha256 or
                not auth.package_ids or not auth.descriptor_ids):
            raise ValueError("independently authenticated row/trace/package/descriptor binding required")
        if self.arm == "learned-specialist-delegation" and (
                auth.origin != "native-model-actor" or auth.actor_abi_sha256 != self.actor_pin or
                auth.actor_abi_file_sha256 != self.actor_file_pin):
            raise ValueError("fixture or typed RPC origin cannot establish learned routing")
        if self.arm == "learned-specialist-delegation" and not _valid_actor_correlation(
                auth.run_nonce,auth.actor_ticket_ids,auth.actor_request_ids,auth.ttl_envelope_ids,answer is not None):
            raise ValueError("run nonce, actor logical/physical IDs and TTL envelope IDs must remain distinct")
        self.rows[case_id], self.authentication[case_id] = row, asdict(auth)

    def finish(self):
        self._check_plan()
        order = [c["case_id"] for c in self.plan["cases"]]
        if set(self.rows) != set(order) or set(self.authentication) != set(order):
            raise ValueError("workload incomplete; cases cannot be silently dropped")
        for key in order:
            if self.authentication[key]["row_sha256"] != L.digest(self.rows[key]):
                raise ValueError("authenticated row changed after verification")
        rows = deepcopy([self.rows[k] for k in order])
        missing = [name for name in FIELDS if any(r["measurements"][name] is None for r in rows)]
        total = {name: None if name in missing else sum(r["measurements"][name] for r in rows)
                 for name in FIELDS if name != "peak_memory_bytes"}
        total["peak_memory_bytes"] = None if "peak_memory_bytes" in missing else max(
            r["measurements"]["peak_memory_bytes"] for r in rows)
        body = {"plan_id": self.plan["plan_id"], "arm": self.arm, "rows": rows,
                "authentication": deepcopy([self.authentication[k] for k in order]), "totals": total,
                "exact_successes": sum(r["exact_success"] for r in rows), "unmeasured": missing,
                "memory_scope": "aggregate host peak only if measured; per-process RSS belongs in separate evidence",
                "compute_scope": "model_compute is estimated integer operations; circuit_steps observed; latency_us wall time",
                "specialization_improvement_established": False}
        return {**body, "report_sha256": L.digest(body)}


def compare_reports(plan, reports, *, expected_plan_id, authenticate_report):
    plan, reports = deepcopy(plan), deepcopy(reports)
    if (plan.get("plan_id") != expected_plan_id or
            L.digest({k: v for k, v in plan.items() if k != "plan_id"}) != expected_plan_id):
        raise ValueError("externally pinned workload plan differs")
    if not callable(authenticate_report):
        raise ValueError("independent report authentication required")
    if len({r["arm"] for r in reports}) != len(reports):
        raise ValueError("duplicate arm report")
    for report in reports:
        if (report["plan_id"] != plan["plan_id"] or report["arm"] not in plan["arms"] or
                L.digest({k: v for k, v in report.items() if k != "report_sha256"}) != report["report_sha256"]):
            raise ValueError("unmatched or changed report")
        if authenticate_report(deepcopy(report)) is not True:
            raise ValueError("report is not authenticated by the trusted coordinator")
    return {"plan_id": plan["plan_id"], "reports": reports,
            "pending_arms": [a for a in plan["arms"] if a not in {r["arm"] for r in reports}],
            "specialization_improvement_established": False,
            "scope": "matched observations only; no frontier equivalence or cost advantage inferred"}
