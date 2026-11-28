"""Assemble operator-pinned workflow, actor and language records without resampling.

All selection and masks already exist in the source records. This host adapter
authenticates files, checks shared identities/splits, and serializes the mix.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from crowd import agent_package as P
from scripts.webgpu_train.workflow_data import assemble


def combine(package, sources, actor_conformance, actor_conformance_sha256):
    P._require(P.J.file_sha(actor_conformance) == actor_conformance_sha256, "actor conformance pin differs")
    native = json.loads(Path(actor_conformance).read_text())
    P._require(native["package_id"] == package["package_id"] and native["passed"] is True and
               len(native["cases"]) == 8 and all(c["passed"] is True for c in native["cases"]),
               "representative native actor conformance missing")
    groups = []
    for entry in sources:
        path = Path(entry["path"])
        P._require(P.J.file_sha(path) == entry["sha256"], "mix source pin differs")
        data = json.loads(path.read_text())
        items = data["examples"] if isinstance(data, dict) else data
        group = []
        for item in items:
            r = item["record"]
            P._require(r["package_id"] == package["package_id"] and
                       r["tokenizer_sha256"] == package["files"]["tokenizer.json"]["sha256"] and
                       r["abi_sha256"] == P.digest(package["capabilities"]), "mix record binding differs")
            ids, mask, origins = r["token_ids"], r["loss_mask"], r["origins"]
            P._require(r["split"] in ("train", "valid", "heldout") and
                       len(ids) >= 2 and len(ids) == len(mask) == len(origins) and
                       all(type(t) is int and 0 <= t < package["vocab_size"] for t in ids),
                       "invalid mix tokens or split")
            P._require(mask[0] == 0 and any(mask) and
                       all(type(m) is int and m in (0, 1) and o in ("prompt", "policy", "runtime") and
                           (not m or o == "policy") for m, o in zip(mask, origins)), "invalid mix loss mask")
            group.append(dict(record=r, source_proof_sha256=entry["sha256"], case_proof_sha256=P.digest(item)))
        groups.append(group)
    records = [x["record"] for group in groups for x in group]
    for split in ("train", "valid", "heldout"):
        for family in ("language.replay", "actor.delegate.depth1", "actor.delegate.depth2"):
            P._require(any(r["split"] == split and r["family"] == family for r in records),
                       "missing mix coverage: " + split + "/" + family)
    curriculum, heldout = assemble(groups, package, P.J.file_sha(__file__),
        scope="operator-pinned mixture: compiled workflow teachers, reference actor histories with representative native conformance, and language replay; not model-selected behavior")
    return curriculum, heldout, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("package_id")
    parser.add_argument("inputs", type=Path, help="operator-owned source and native conformance pins")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package = P.check_package(args.package, args.package_id)
    inputs = json.loads(args.inputs.read_text())
    curriculum, heldout, records = combine(package, **inputs)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "curriculum.json").write_bytes(P.canonical(curriculum) + b"\n")
    (args.output / "heldout.json").write_bytes(P.canonical(heldout) + b"\n")
    report = dict(package_id=args.package_id, inputs=inputs, implementation_sha256=P.J.file_sha(__file__),
                  splits={}, training_job_prepared=False, learning_measured=False, evidence_class="fixture")
    for split in ("train", "valid", "heldout"):
        rows = [r for r in records if r["split"] == split]
        lengths = [len(r["token_ids"]) for r in rows]
        report["splits"][split] = dict(examples=len(rows), tokens=sum(lengths),
            supervised_tokens=sum(sum(r["loss_mask"]) for r in rows),
            min_context=min(lengths), max_context=max(lengths),
            families=dict(Counter(r["family"] for r in rows)))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
