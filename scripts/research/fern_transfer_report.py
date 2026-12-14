"""Check that all paired experiments completed and summarize the transfer trials."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def report(src, out):
    graphs = []
    text = []
    for seed in range(3):
        graph = json.loads((src / f"result{seed}.json").read_text())
        assert graph["seed"] == seed == graph["training"]["seed"]
        assert graph["training"]["history"][-1][0] == graph["training_steps"] == 800
        assert graph["depth"] == 256 and graph["count"] == 128 and graph["nodes"] == 32
        assert set(graph["tasks"]) == {"static", "changing"}
        for task in graph["tasks"].values():
            assert set(task) == {"plain", "norm", "reset1", "reset2", "reset8"}
            for mode in task.values():
                counts = list(mode["complete"].values())
                assert counts == sorted(counts, reverse=True)
                assert 0 <= counts[-1] <= counts[0] <= graph["count"]
                assert 0 <= mode["total_correct"] <= graph["count"] * graph["depth"]
        graphs.append(graph)
        runs = [json.loads(line) for line in (src / f"text{seed}.jsonl").read_text().splitlines()]
        assert len(runs) == 3 and all(r["seed"] == seed for r in runs)
        params = {r["mode"]: r["parameters"] for r in runs}
        assert params["anchor"] == params["project"] > params["norm"]
        assert len({r["train_sha256"] for r in runs}) == 1
        for run in runs:
            assert len(run["train_loss_every64"]) == 4
            for doc in ("long_context", "chat"):
                for length in ("64", "256"):
                    for depth in ("1", "4", "16", "64", "128"):
                        assert math.isfinite(run["nats"][doc][length][depth])
        text.extend(runs)
    for task in ("static", "changing"):
        for mode in ("plain", "norm", "reset8", "reset2", "reset1"):
            trials = [g["tasks"][task][mode] for g in graphs]
            print(task, mode, [sum(t["complete"][str(d)] for t in trials)
                               for d in (1, 4, 12, 14, 32, 64, 128, 256)])
    for mode in ("anchor", "project", "norm"):
        for length in ("64", "256"):
            trials = [doc[length] for r in text if r["mode"] == mode for doc in r["nats"].values()]
            print(mode, length, [round(mean(row[str(d)] for row in trials), 5)
                                 for d in (1, 4, 16, 64, 128)])
    out.mkdir(parents=True, exist_ok=True)
    for label, records in [("graphs", graphs), ("text", text)]:
        (out / f"transfer_{label}.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.src, args.out)
