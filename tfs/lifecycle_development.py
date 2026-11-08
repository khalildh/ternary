"""Bounded local package lifecycle development run; never browser/learned evidence."""

import shutil
import time
from pathlib import Path

from crowd import agent_package as A
from . import lifecycle_boundary as B
from . import lifecycle_network as L
from . import msg_rt as MR
from . import native_capability as NC

EXT = "dev.ternary/local-package-cycle/v1"


def local_package_cycle(package, data, job, network_receipt, *, trusted_cards, expected_package_id,
                        trainer, tool, output, opted_in, sign_receipt):
    """Exercise real tiny CPU donor/replay/merge, negative replay, rollback, serve.

    Curriculum records are separately verified development fixtures. Network
    envelope events are linked for provenance and are not converted to token SFT.
    No independent judge is installed here, so the candidate cannot be promoted.
    """
    L.require_cpu_fixture()
    package, data, output = Path(package), Path(data), Path(output)
    manifest = A.check_package(package, expected_package_id)
    if sum(e["size"] for e in manifest["files"].values()) > 1024 * 1024:
        raise ValueError("local development cycle limited to packages under 1 MiB")
    if job["steps"] > 2 or job["seq"] > 8:
        raise ValueError("local development cycle limited to two steps of eight tokens")
    verified_trace = B.verify_package_fixture(network_receipt, package, expected_package_id=expected_package_id,
                                               trusted_cards=trusted_cards)
    options = dict(expected_job_sha256=job["job_sha256"], current_package_id=expected_package_id)
    A.validate_job(job, package, data, opted_in=opted_in, **options)
    output.mkdir(parents=True, exist_ok=False)
    saved = output / "rollback-snapshot"
    A.snapshot(package, saved)
    start = time.perf_counter()
    trained, _ = A.J.run_job(trainer, output / "local-donor", package, data,
        job["steps"], job["seq"], job["seed"], opts=job["opts"], threads=1, device="cpu")
    donor_ms = round((time.perf_counter() - start) * 1000)
    update = output / "update"
    update.mkdir()
    for name in job["allowed_files"]:
        shutil.copyfile(trained / name, update / name)
    provenance = A.update_provenance(job, update, worker_id="same-host-tiny-native-cpu-development",
                                     opted_in=opted_in, evidence_class="native-replay")
    start = time.perf_counter()
    candidate = output / "unpromoted-candidate"
    merged = A.verify_and_merge(job, package, data, update, provenance, candidate,
                                 trainer=trainer, tool=tool, **options)
    verify_merge_ms = round((time.perf_counter() - start) * 1000)
    if merged["promotion_approved"] is not False:
        raise ValueError("development runner cannot approve promotion")
    # Corrupt a private copy and recompute its claimed provenance: deterministic
    # replay, not a donor's checksum assertion, must reject this proposal.
    import numpy as np
    corrupt = output / "rehashed-corrupt-update"
    shutil.copytree(update, corrupt)
    values = np.load(corrupt / "E.npy", allow_pickle=False)
    values.flat[0] = 0 if int(values.flat[0]) != 0 else 1
    np.save(corrupt / "E.npy", values)
    bad = A.update_provenance(job, corrupt, worker_id="deliberately-corrupt-local-development",
                              opted_in=opted_in, evidence_class="native-replay")
    start = time.perf_counter()
    try:
        A.verify_and_merge(job, package, data, corrupt, bad, output / "must-not-exist",
                           trainer=trainer, tool=tool, **options)
    except ValueError as error:
        if "native replay mismatch" not in str(error):
            raise
        rejection = str(error)
    else:
        raise AssertionError("rehashed corrupt update passed native replay")
    rejection_ms = round((time.perf_counter() - start) * 1000)
    # Exercise complete-package replacement only in a disposable staging slot.
    # The candidate was never promoted or served as an approved model.
    restored = output / "restored-package"
    shutil.copytree(candidate, restored)
    A.restore(saved, restored, expected_id=expected_package_id)
    descriptors = [c["ext"][NC.EXT] for c in trusted_cards]
    served = L.run_fixture(output / "serve-again", package_id=expected_package_id, descriptors=descriptors)
    served_binding = B.verify_package_fixture(served, restored, expected_package_id=expected_package_id,
                                               trusted_cards=served["cards"])
    body = {"version": 1, "package_id": expected_package_id, "job_sha256": job["job_sha256"],
            "dataset_sha256": job["dataset_sha256"], "curriculum_sha256": job["curriculum_sha256"],
            "trace_binding_sha256": L.digest(verified_trace), "update_sha256": provenance["update_sha256"],
            "candidate_package_id": merged["package_id"], "restored_package_id": expected_package_id,
            "serve_again_binding_sha256": L.digest(served_binding), "corrupt_update_sha256": bad["update_sha256"],
            "donor_ms": donor_ms, "verify_merge_ms": verify_merge_ms, "rejection_ms": rejection_ms,
            "curriculum_origin": "independent fixture token records; network events are not SFT",
            "promotion": "rejected: no pinned independent evaluator installed",
            "execution": "real tiny native CPU donor/replay/merge; scripted process fixture serves again",
            "browser_webgpu": False, "learned_actions": False, "native_full_model_gpu": False}
    caller = trusted_cards[0]["agent_id"]
    summary = sign_receipt(MR.envelope(caller, caller, "answer", [],
        reply_to=network_receipt["pairs"][-1][0]["id"], status="ok", cut=False,
        used={"calls": 0, "tokens": 0}, ext={EXT: body}))
    keys = MR.Ed25519Keys.from_cards(trusted_cards)
    if (MR.check_fields(summary) or summary["from"] != caller or not keys.verify_history(summary) or
            summary.get("ext", {}).get(EXT) != body):
        raise ValueError("lifecycle link is not signed by the pinned caller")
    receipt = {"summary": summary, "trace_binding": verified_trace, "merge": merged,
               "network_receipt": network_receipt, "serve_again_receipt": served,
               "corrupt_update_rejection": rejection, "job": job, "provenance": provenance,
               "serve_again_binding": served_binding, "limitations":
               "fresh fixture identities serve after staging rollback; no native agent/model quality/promotion evidence"}
    L.write_receipt(output / "lifecycle-receipt.json", receipt)
    return receipt


def verify_cycle_links(receipt, *, source_package, data, update, candidate, restored, trusted_cards,
                       expected_package_id, expected_job_sha256):
    """Independent signatures/bytes/provenance verification; no numerical attestation.

    C.verify_and_merge remains the required numerical replay. This verifier never
    trusts a JSON native_replay_verified/promotion boolean as proof of execution.
    """
    summary, job = receipt["summary"], receipt["job"]
    keys = MR.Ed25519Keys.from_cards(trusted_cards)
    caller = trusted_cards[0]["agent_id"]
    if (MR.check_fields(summary) or not keys.verify_history(summary) or summary["from"] != caller or
            summary["to"] != caller):
        raise ValueError("invalid caller-signed lifecycle summary")
    body = summary["ext"][EXT]
    options = dict(expected_job_sha256=expected_job_sha256, current_package_id=expected_package_id,
                   now=summary["ts"] // 1000)
    A.validate_update(job, source_package, data, update, receipt["provenance"], **options)
    A.check_package(candidate, body["candidate_package_id"])
    A.check_package(restored, expected_package_id)
    trace = B.verify_package_fixture(receipt["network_receipt"], source_package,
        expected_package_id=expected_package_id, trusted_cards=trusted_cards)
    served = receipt["serve_again_receipt"]
    served_binding = B.verify_package_fixture(served, restored, expected_package_id=expected_package_id,
                                               trusted_cards=served["cards"])
    expected = {"package_id": expected_package_id, "job_sha256": expected_job_sha256,
                "dataset_sha256": job["dataset_sha256"], "curriculum_sha256": job["curriculum_sha256"],
                "trace_binding_sha256": L.digest(trace), "update_sha256": receipt["provenance"]["update_sha256"],
                "candidate_package_id": receipt["merge"]["package_id"],
                "restored_package_id": expected_package_id, "serve_again_binding_sha256": L.digest(served_binding)}
    if any(body.get(k) != v for k, v in expected.items()):
        raise ValueError("lifecycle package/job/result/provenance link differs")
    if summary["reply_to"] != receipt["network_receipt"]["pairs"][-1][0]["id"]:
        raise ValueError("lifecycle summary linked to a different request")
    return {"binding_sha256": L.digest(expected), "numerical_merge_reverified": False,
            "scope": "independent signed task/package/job/dataset/update/result/rollback bindings; replay still separate"}
