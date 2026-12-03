"""Replay a sample of full JF17K typed-path ranks independently in Python."""

from __future__ import annotations

import json
import random
from pathlib import Path

import verify_fbauto_three_edge_rule as shared
from summarize_jf17k_three_edge_rule import fields


def main() -> None:
    shared.VALUES = 28645
    shared.ROLES = 823
    shared.USE_CORRECTED = True
    data = Path("/tmp/tern_jf17k_nary")
    model = shared.build(data)
    path = Path("/tmp/jf17k_three_edge_rule_all_binary.log")
    lines = path.read_text().splitlines()
    train = fields(next(line for line in lines if line.startswith("TRAIN ")))
    assert model["enumerated"] == int(train["paths"])
    assert len(model["total"]) == int(train["path_types"])
    assert len(model["support"]) == int(train["supported_rules"])
    rng = random.Random(20261125)
    output = {"build": {
        "paths": model["enumerated"], "path_types": len(model["total"]),
        "supported_rules": len(model["support"])}, "samples": []}
    for split in ("valid", "test"):
        facts = list(map(shared.fact, shared.counted(data / f"{split}.facts.txt")))
        filters = [set(map(int, s.split()[1:])) for s in
                   shared.counted(data / f"{split}.filter.txt")]
        rows = [fields(line) for line in lines
                if line.startswith(f"QUERY split={split} ")]
        for row in rng.sample(rows, 12):
            index = int(row["index"])
            replayed = shared.replay(facts[index], filters[index], model)
            assert all(replayed[key] == int(row[key]) for key in replayed), (
                split, index, replayed, row)
            output["samples"].append({"split": split, "index": index,
                                      **replayed})
    target = Path(__file__).parent / "jf17k_three_edge_rule_verify.json"
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Verified 24 full-entity JF17K ranks; wrote {target}")


if __name__ == "__main__":
    main()
