"""Run an objective on the saved numeric planner. Example: 3 23 add:4 mul:2 sub:1"""
import argparse
import json
from pathlib import Path

from .goal_actor import Graph, circuit, initial, solve
from tfs.actor_graph_curriculum import OPS

NAMES = {name: code for (family, name), code in OPS.items() if family in ("calc", "sort")}


def option(text):
    try:
        name, operand = text.split(":")
        return (NAMES[name], int(operand))
    except (KeyError, ValueError) as exc:
        raise argparse.ArgumentTypeError("expected add:N, sub:N, mul:N, min:N or max:N") from exc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("start", type=int)
    p.add_argument("goal", type=int)
    p.add_argument("actions", nargs="+", type=option)
    p.add_argument("--or-goal", action="append", default=[], type=int)
    p.add_argument("--avoid", action="append", default=[], type=int)
    args = p.parse_args()
    g = Graph.load(args.graph)
    s = initial(g, circuit(args.data), args.start, [args.goal, *args.or_goal], args.actions, args.avoid)
    row = solve(g, s)
    names = {v:k for k,v in NAMES.items()}
    row["trace"] = [[names[op], b, v] for op, b, v in row["trace"]]
    print(json.dumps(row))
