"""Synthesize pipelines across anonymous text, binary and image commands."""
import json
import random
import subprocess

import numpy as np

from tfs import byte_program as bp
from tfs.channel_program import identify
from .channel_programs import dispatch, execute, reference


def stream(args, data):
    return subprocess.run(args, input=data, capture_output=True, timeout=5, check=True,
                          env=dict(PATH="/usr/bin:/bin", LC_ALL="C")).stdout


def inventory():
    commands = [("tr", "a-z", "A-Z"), ("tr", "A-Z", "N-ZA-M"), ("tr", "_", "-"),
                ("dd", "conv=swab", "status=none")]
    images = [("-rotate", "90"), ("-channel", "R", "-negate", "+channel"),
              ("-threshold", "50%")]
    return ([lambda data, args=args: stream(args, data) for args in commands] +
            [lambda data, args=args: dispatch(args, data) for args in images])


def target(task, data):
    if task == "text":
        data = data.replace(b"_", b"-")
    if task == "binary":
        data = b"".join(data[i:i+2][::-1] for i in range(0, len(data), 2))
    if task == "image":
        return reference((2, False, (0,)), data)
    shifted = bytes((b-65+13) % 26+65 if 65 <= b <= 90 else b for b in data.upper())
    if task == "mixed":
        return reference((1, False, (0,)), shifted)
    return shifted


def run(graph, readers, *, repairs=None, stats=None):
    """Service individual I/O requests and log the graph's decisions."""
    state = graph.fresh()
    history, selected = [], []
    while True:
        state, obs = graph(state)
        if "repair_limit" in obs and obs["repair_limit"].item():
            raise ValueError("repair budget exhausted")
        if repairs is not None and "repair_slot" in obs and obs["repair_slot"].item() >= 0:
            repairs.append(obs["repair_slot"].item())
        if obs["full"].item():
            raise ValueError("byte search capacity exhausted")
        if obs["unreachable"].item():
            raise ValueError("no matching byte program")
        if obs["stale"].item():
            raise ValueError("observed behavior contradicts learned model")
        if obs["candidate"].item():
            history.append(state["program"][:state["length"].item()][::-1].tolist())
        if obs["counterexample"].item() >= 0:
            selected.append(obs["counterexample"].item())
        if obs["done"].item():
            return history, selected
        tool = obs["tool"].item()
        if tool >= 0:
            if stats is not None and "repairing" in obs and obs["repairing"].item():
                stats["probes"] += 1
            data = obs["data"].astype(np.uint8).tobytes()
            output = readers[tool](data)
            if not isinstance(output, bytes) or len(output) != len(data):
                raise ValueError("unexpected reply size")
            state["reply"] = np.frombuffer(output, np.uint8).astype(np.int16)


def refine(rules, readers, examples):
    return run(bp.compile_refinement(rules, examples), readers)[0]


def evaluate(seed=567):
    rng = random.Random(seed)
    decoder = bp.decoder(48)
    readers = inventory()
    rng.shuffle(readers)
    rules = [identify(decoder, read) for read in readers]
    # The first example leaves every letter transformation ambiguous.
    probes = [bytes(range(48)), b"Abc_Xyz0"*6, bytes(255-x for x in b"Abc_Xyz0"*6),
              rng.randbytes(48)]
    rows = []
    for task in ("text", "binary", "image", "mixed"):
        examples = [(data, target(task, data)) for data in probes]
        history, selected = run(bp.compile_refinement(rules, examples), readers)
        buffers = [rng.randbytes(3*n*n) for n in (4, 13, 64, 127)]
        if task == "text":
            buffers += [b"release_candidate_v2\n", b"Build_Test\n"*100]
        correct = sum(execute(readers, history[-1], x) == target(task, x) for x in buffers)
        rows.append(dict(task=task, history=history, selected=selected, correct=correct, total=len(buffers)))
    return dict(probes_per_tool=len(decoder.meta["probes"]),
                rejected=[i for i, r in enumerate(rules) if not r["valid"]], tasks=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
