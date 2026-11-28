import copy
import json

import pytest

from crowd import agent_package as P
from scripts.webgpu_train.workflow_data import assemble, import_verified


def fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "tokenizer.json").write_text("fixed fixture tokenizer")
    paths = ("tokenizer.json", "native_session/manifest.json", "native_calls/manifest.json",
             "native_binding_adapter/manifest.json")
    package = dict(package_id="a" * 64, vocab_size=100, capabilities={},
                   files={p: dict(sha256=(P.J.file_sha(checkpoint / p) if p == paths[0] else str(i) * 64))
                          for i, p in enumerate(paths)})
    case = dict(id="trace", plan_id="plan", family="calc", call_count=1,
                prompt=[0, 1], teacher=[2, 3, 4], teacher_mask=[1, 0, 1])
    (source / "cases.json").write_text(json.dumps([case]))
    (source / "manifest.json").write_text(json.dumps(dict(checkpoint=str(checkpoint), split="train")))
    proof = dict(cases_sha256=P.J.file_sha(source / "cases.json"),
                 source_manifest_sha256=P.J.file_sha(source / "manifest.json"),
                 session_manifest_sha256="1" * 64, calls_manifest_sha256="2" * 64,
                 binding_manifest_sha256="3" * 64, compiled_verified=True, source_total_cases=1,
                 cases=[dict(id="trace", passed=True, artifact_verified=True, call_ledger_verified=True,
                             bundle_manifest_sha256="1" * 64, call_profile_sha256="2" * 64,
                             tokens=5, supervised_tokens=2, forced_tokens=1, seconds=0.123)])
    path = tmp_path / "proof.json"
    path.write_text(json.dumps(proof))
    return source, path, package, proof


def test_pinned_teachers_preserve_masks_and_evidence_class(tmp_path):
    source, proof, package, _ = fixture(tmp_path)
    rows = import_verified(source, proof, P.J.file_sha(proof), package, "train")
    r = rows[0]["record"]
    assert r["token_ids"] == [0, 1, 2, 3, 4]
    assert r["loss_mask"] == [0, 0, 1, 0, 1]
    assert r["origins"] == ["prompt", "prompt", "policy", "runtime", "policy"]
    hold = copy.deepcopy(rows)
    hold[0]["record"].update(trace_id="heldout-trace", run_id="heldout-plan", split="heldout")
    curriculum, heldout = assemble([rows, hold], package, "f" * 64)
    assert len(curriculum["examples"]) == len(heldout) == 1
    assert curriculum["examples"][0]["receipt"]["evidence_class"] == "fixture"
    assert all(x["record"]["split"] != "heldout" for x in curriculum["examples"])


@pytest.mark.parametrize("change,expected", [
    ("pin", "external proof"), ("source", "candidate source"),
    ("runtime", "proof runtime"), ("mask", "token/mask counts"),
    ("failed", "artifact verified"), ("coverage", "incomplete compiled"),
])
def test_import_rejects_mismatched_proofs(tmp_path, change, expected):
    source, path, package, proof = fixture(tmp_path)
    if change == "source":
        (source / "cases.json").write_text("[]")
    if change == "runtime":
        proof["session_manifest_sha256"] = "9" * 64
    if change == "mask":
        proof["cases"][0]["supervised_tokens"] = 3
    if change == "failed":
        proof["cases"][0]["passed"] = False
    if change == "coverage":
        proof["source_total_cases"] = 2
    path.write_text(json.dumps(proof))
    pin = "0" * 64 if change == "pin" else P.J.file_sha(path)
    with pytest.raises(ValueError, match=expected):
        import_verified(source, path, pin, package, "train")


def test_related_plans_cannot_leak_into_holdout(tmp_path):
    source, proof, package, _ = fixture(tmp_path)
    rows = import_verified(source, proof, P.J.file_sha(proof), package, "train")
    hold = copy.deepcopy(rows)
    hold[0]["record"].update(trace_id="another-prefix-of-same-plan", split="heldout")
    with pytest.raises(ValueError, match="source plan crosses"):
        assemble([rows, hold], package, "f" * 64)
