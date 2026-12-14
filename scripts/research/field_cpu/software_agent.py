"""Learn anonymous file-tool behavior in disposable directories and replay tasks."""
import argparse
import bz2
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

from tfs.tensor_discovery import Graph, compile_agent, report

FILES = ("source", "blob", "restored", "manifest", "verified")
PACK = {"gzip": gzip.compress, "xz": lzma.compress, "bzip2": bz2.compress}
# The graph sees only shuffled integer IDs and five existence bits.
TOOLS = [
    (("gzip", "-c", "source"), "blob"),
    *(((tool, "-dc", "blob"), "restored") for tool in PACK),
    (("sha256sum", "restored"), "manifest"),
    (("sha256sum", "-c", "manifest"), "verified"),
]


def observe(root):
    return sum(1 << i for i, f in enumerate(FILES) if (root / f).is_file())


def layout(root, bits, codec, payload):
    manifest = hashlib.sha256(payload).hexdigest().encode()+b"  restored\n"
    for i, data in enumerate((payload, PACK[codec](payload), payload, manifest, b"restored: OK\n")):
        if bits & (1 << i):
            (root / FILES[i]).write_bytes(data)


def invoke(root, tool):
    argv, target = tool
    proc = subprocess.run(argv, cwd=root, capture_output=True, timeout=5, stdin=subprocess.DEVNULL)
    if proc.returncode:
        return -1
    (root / target).write_bytes(proc.stdout)
    return observe(root)


def discover(graph, tools):
    state = graph.fresh()
    probes = []
    for _ in range(len(tools)*(2**len(FILES)+len(FILES))+1):
        _, obs = graph(state)
        if obs["ready"].item():
            return state, probes
        a, x = obs["probe"].item(), obs["before"].item()
        tool = tools[a]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Give each decoder a compatible example during isolated training.
            codec = tool[0][0] if tool[0][0] in PACK else "gzip"
            layout(root, x, codec, b"calibration\n")
            result = invoke(root, tool)
        state = report(graph, state, result)
        probes.append([a, x, result])
    raise RuntimeError("discovery did not finish")


def run(graph, trained, tools, start, codec, payload, goal, *, faults=(), budget=24, corrupt=False, carry=None):
    state = {k: v.copy() for k, v in trained.items()}
    state["goals"] = ((np.arange(len(state["goals"])) & goal) == goal).astype(np.int64)
    trace = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        layout(root, start, codec, payload)
        if corrupt:
            (root / "blob").write_bytes(PACK[codec](payload+b"changed"))
        state["current"][:] = observe(root)
        for tick in range(budget):
            _, obs = graph(state)
            action = obs["action"].item()
            if action < 0:
                break
            result = -1 if tick in faults else invoke(root, tools[action])
            trace.append([action, result])
            state = report(graph, state, result, live=True)
        # Independent acceptance test. The planner never sees payload bytes.
        final = observe(root)
        valid = final & goal == goal
        if valid and goal & 2:
            decoder = {"gzip": gzip.decompress, "xz": lzma.decompress, "bzip2": bz2.decompress}
            valid = decoder[codec if start & 2 else "gzip"]((root / "blob").read_bytes()) == payload
        if valid and goal & 4:
            valid = (root / "restored").read_bytes() == payload
        if valid and goal & 8:
            valid = (root / "manifest").read_text().split() == [hashlib.sha256(payload).hexdigest(), "restored"]
        if valid and goal & 16:
            valid = (root / "verified").read_bytes() == b"restored: OK\n"
        if carry is not None:
            for key in ("previous", "prior", "transitions"):
                carry[key] = state[key]
            carry["costs"] = state["prior"].copy()
        return dict(success=valid, final=final, trace=trace, costs=state["costs"].tolist())


def build(out, seed, attempts=5):
    rng = random.Random(seed)
    tools = rng.sample(TOOLS, len(TOOLS))
    graph = compile_agent(len(FILES), len(tools), attempts)
    state, probes = discover(graph, tools)
    graph.initial.update(state)
    graph.meta["tool_ids"] = [TOOLS.index(tool) for tool in tools]
    graph.save(out)
    (out / "probes.json").write_text(json.dumps(probes)+"\n")
    return len(probes)


def load(path):
    graph = Graph.load(path)
    return graph, [TOOLS[i] for i in graph.meta["tool_ids"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=219)
    args = p.parse_args()
    print(build(args.out, args.seed))
