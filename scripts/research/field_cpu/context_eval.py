"""Paired hidden-codec streams with and without recurrent evidence."""
import argparse
import json
from pathlib import Path
import random

from .software_agent import PACK, build, load, run


def evaluate(out, seed=701):
    out.mkdir(exist_ok=False)
    build(out / "agent", seed)
    graph, tools = load(out / "agent")
    rng = random.Random(seed)
    summary = {}
    with (out / "traces.jsonl").open("x") as log:
        for interval in (1, 10):
            for noise in (0, 0.25):
                state = graph.fresh()
                adaptive = graph.fresh()
                scores = {k: dict(solved=0, attempts=0, first_decoder=0) for k in ("reset", "carry", "adaptive")}
                for i in range(60):
                    codec = list(PACK)[(i//interval) % len(PACK)]
                    payload = rng.randbytes(512)
                    faults = [t for t in range(24) if rng.random() < noise]
                    for mode, score in scores.items():
                        initial = graph.fresh() if mode == "reset" else state
                        history = adaptive if mode == "adaptive" else None
                        row = run(graph, history or initial, tools, 10, codec, payload, 28,
                                  faults=faults, carry=history)
                        if mode == "carry":
                            state["costs"][:] = row["costs"]
                        score["solved"] += row["success"]
                        score["attempts"] += len(row["trace"])
                        score["first_decoder"] += tools[row["trace"][0][0]][0][0] == codec
                        log.write(json.dumps(dict(interval=interval, noise=noise, mode=mode,
                                                  index=i, codec=codec, faults=faults, **row))+"\n")
                summary[f"interval={interval}, noise={noise}"] = scores
    (out / "paired.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(evaluate(parser.parse_args().out))
