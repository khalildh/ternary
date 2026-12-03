"""Qualify the longest whole training context of an operator-pinned data source.

Uses the existing deliberately non-promoting donor cycle. This is memory and
numerical qualification, not permission to replace the campaign's full corpus.
"""
import argparse
import json
from pathlib import Path

from crowd import agent_package as P
from scripts.webgpu_train.prepare_cycle import materialize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "records", "trainer", "tool", "web", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--records-sha256", required=True)
    p.add_argument("--heldout", type=Path)
    p.add_argument("--heldout-sha256")
    p.add_argument("--opts", default="etrit=1 mixed=0 lr=67109")
    args = p.parse_args()
    source = P.check_package(args.package)
    items = []
    for path, pin in ((args.records, args.records_sha256), (args.heldout, args.heldout_sha256)):
        if path is None:
            continue
        P._require(P.J.file_sha(path) == pin, "external data pin differs")
        data = json.loads(path.read_text())
        items.extend(data["examples"] if isinstance(data, dict) else data)
    for item in items:
        r = item["record"]
        P._require(r["package_id"] == source["package_id"] and
                   r["tokenizer_sha256"] == source["files"]["tokenizer.json"]["sha256"] and
                   r["abi_sha256"] == P.digest(source["capabilities"]), "profile source binding differs")
    training = max((x for x in items if x["record"]["split"] == "train"), key=lambda x: len(x["record"]["token_ids"]))
    n, family = len(training["record"]["token_ids"]), training["record"]["family"]
    selected = [training]
    for split in ("valid", "heldout"):
        choices = [x for x in items if x["record"]["split"] == split and
                   x["record"]["family"] == family and len(x["record"]["token_ids"]) <= n]
        P._require(choices, "missing whole profile evaluation example: " + split)
        selected.append(max(choices, key=lambda x: len(x["record"]["token_ids"])))
    records = []
    for item in selected:
        r = item["record"]
        records.append(dict(split=r["split"], token_ids=r["token_ids"], loss_mask=r["loss_mask"], origins=r["origins"],
                            case=dict(trace_id=r["trace_id"], family=r["family"]), evidence=item))
    args.output.mkdir(parents=True, exist_ok=False)
    materialize(args, source, records, verifier_pin=P.J.file_sha(__file__), evidence_class="fixture",
                scope="operator-pinned complete teacher context; longest-context numerical/memory qualification only")


if __name__ == "__main__":
    main()
