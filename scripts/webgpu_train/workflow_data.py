"""Import existing operator-pinned exact-artifact teachers for a bound package.

Host serialization/provenance only. This neither generates model math nor
upgrades an offline supplied-action proof into learned policy success.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from crowd import agent_package as P


def read(path):
    return json.loads(Path(path).read_text())


def import_verified(source, proof_path, proof_sha256, package, split):
    source, proof_path = Path(source), Path(proof_path)
    P._require(split in ("train", "valid", "heldout"), "unsupported split")
    P._require(P.J.file_sha(proof_path) == proof_sha256, "external proof pin differs")
    proof, metadata, cases = read(proof_path), read(source / "manifest.json"), read(source / "cases.json")
    P._require(proof["cases_sha256"] == P.J.file_sha(source / "cases.json")
               and proof["source_manifest_sha256"] == P.J.file_sha(source / "manifest.json"),
               "candidate source differs from proof")
    for key, path in (("session_manifest_sha256", "native_session/manifest.json"),
                      ("calls_manifest_sha256", "native_calls/manifest.json"),
                      ("binding_manifest_sha256", "native_binding_adapter/manifest.json")):
        P._require(proof[key] == package["files"][path]["sha256"], "proof runtime differs: " + key)
    P._require(P.J.file_sha(Path(metadata["checkpoint"]) / "tokenizer.json") ==
               package["files"]["tokenizer.json"]["sha256"], "source tokenizer differs")
    P._require(proof.get("compiled_verified") is True and
               len(cases) == proof["source_total_cases"] == len(proof["cases"]), "incomplete compiled proof")
    evidence = {r["id"]: r for r in proof["cases"]}
    P._require(len(evidence) == len(cases), "duplicate proof case")
    output, seen = [], set()
    for case in cases:
        cid = case["id"]
        P._require(cid in evidence and cid not in seen, "missing or duplicate case proof")
        seen.add(cid)
        row = evidence[cid]
        P._require(all(row.get(k) is True for k in ("passed", "artifact_verified", "call_ledger_verified")),
                   "case was not artifact verified")
        P._require(row["bundle_manifest_sha256"] == proof["session_manifest_sha256"] and
                   row["call_profile_sha256"] == proof["calls_manifest_sha256"], "case runtime differs")
        prompt, teacher, mask = case["prompt"], case["teacher"], case["teacher_mask"]
        P._require(len(teacher) == len(mask) and all(type(x) is int and x in (0, 1) for x in mask),
                   "invalid source loss mask")
        P._require(len(prompt) + len(teacher) == row["tokens"] and sum(mask) == row["supervised_tokens"]
                   and len(mask) - sum(mask) == row["forced_tokens"], "proof token/mask counts differ")
        ids = prompt + teacher
        P._require(all(type(t) is int and 0 <= t < package["vocab_size"] for t in ids), "invalid source token")
        record = dict(trace_id=cid, run_id=case["plan_id"], split=split, language="en",
                      family=case["family"], call_count=case["call_count"],
                      package_id=package["package_id"], tokenizer_sha256=package["files"]["tokenizer.json"]["sha256"],
                      abi_sha256=P.digest(package["capabilities"]),
                      split_provenance_sha256=P.digest(dict(source_manifest=proof["source_manifest_sha256"],
                                                           original_split=metadata["split"], admitted_split=split)),
                      token_ids=ids, loss_mask=[0] * len(prompt) + mask,
                      origins=["prompt"] * len(prompt) + ["policy" if x else "runtime" for x in mask])
        output.append(dict(record=record, source_proof_sha256=proof_sha256, case_proof_sha256=P.J.sha256_bytes(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())))
    return output


def assemble(groups, package, importer_pin, *, scope="operator-pinned offline exact compiled-graph teacher; not model-selected behavior"):
    items = [x for group in groups for x in group]
    splits, traces = {}, set()
    for item in items:
        r = item["record"]
        P._require(r["trace_id"] not in traces, "duplicate source trace")
        traces.add(r["trace_id"])
        previous = splits.setdefault(r["run_id"], r["split"])
        P._require(previous == r["split"], "source plan crosses train/validation/heldout split")
    accepted = [x for x in items if x["record"]["split"] != "heldout"]
    receipts = {}
    for item in accepted:
        record = item["record"]
        rid = P.digest(record)
        receipts[rid] = dict(record_sha256=rid, package_id=package["package_id"], verifier_sha256=importer_pin,
                             evidence_class="fixture", source_proof_sha256=item["source_proof_sha256"],
                             case_proof_sha256=item["case_proof_sha256"],
                             scope=scope)
    curriculum = P.select_curriculum([x["record"] for x in accepted], receipts, package,
        verifier_pins={"pinned_workflow_import": importer_pin},
        receipt_verifier=lambda r, receipt, _: receipt == receipts.get(P.digest(r)))
    heldout = [x for x in items if x["record"]["split"] == "heldout"]
    return curriculum, heldout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("package_id")
    parser.add_argument("sources", type=Path, help="operator-owned list of source/proof/proof_sha256/split inputs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package = P.check_package(args.package, args.package_id)
    groups = [import_verified(x["source"], x["proof"], x["proof_sha256"], package, x["split"])
              for x in read(args.sources)]
    curriculum, heldout = assemble(groups, package, P.J.file_sha(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "curriculum.json").write_bytes(P.canonical(curriculum) + b"\n")
    (args.output / "heldout.json").write_bytes(P.canonical(heldout) + b"\n")
    all_records = [item["record"] for group in groups for item in group]
    report = dict(package_id=args.package_id, source_pins=read(args.sources),
                  splits=dict(Counter(r["split"] for r in all_records)),
                  families=dict(Counter(r["family"] for r in all_records)),
                  min_context=min(len(r["token_ids"]) for r in all_records),
                  max_context=max(len(r["token_ids"]) for r in all_records),
                  complete_launch_curriculum=False, missing=["actor records", "language replay"],
                  model_selected=False, evidence_class="fixture")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
