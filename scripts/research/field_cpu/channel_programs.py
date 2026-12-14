"""Probe opaque ImageMagick actions on raw RGB test buffers and synthesize pipelines."""
import json
import math
import random
import subprocess

import numpy as np

from tfs import channel_program as cp

TOOLS = (("-rotate", "90"), ("-flop",),
         *(("-channel", channel, "-negate", "+channel") for channel in "RGB"),
         ("-threshold", "50%"))
TASKS = ((1, False, (0, 1)), (2, False, (0, 1, 2)), (3, True, (0, 2)), (2, True, (1, 2)))


def dispatch(args, data):
    size = math.isqrt(len(data)//3)
    if args not in TOOLS or not size or size*size*3 != len(data):
        raise ValueError("expected approved operation on square RGB bytes")
    cmd = ["magick", "-size", f"{size}x{size}", "-depth", "8", "rgb:-", *args, "rgb:-"]
    return subprocess.run(cmd, input=data, capture_output=True, check=True, timeout=5,
                          env=dict(PATH="/usr/bin:/bin", MAGICK_THREAD_LIMIT="1")).stdout


def reference(task, data):
    turns, mirror, channels = task
    n = math.isqrt(len(data)//3)
    result = np.rot90(np.frombuffer(data, np.uint8).reshape(n, n, 3), -turns).copy()
    if mirror:
        result = result[:, ::-1]
    result[:, :, channels] ^= 255
    return result.tobytes()


def execute(readers, program, data):
    for index in program:
        data = readers[index](data)
    return data


def revalidate(decoder, rules, goal, readers, attempts=2):
    """Reprobe after a failed whole-program check on the calibration buffers."""
    verifier = cp.decoder(len(goal["source"]), goal=goal)
    for attempt in range(attempts):
        program = cp.solve(cp.compile_program(rules, goal))
        actual = cp.identify(verifier, lambda data: execute(readers, program, data))
        if actual["verified"].item():
            return program, attempt
        if attempt+1 < attempts:
            rules = [cp.identify(decoder, read) for read in readers]
    raise ValueError("program verification failed")


def evaluate(seed=566):
    rng = random.Random(seed)
    decoder = cp.decoder(48)
    rows = []
    for _ in range(3):
        tools = list(TOOLS)
        rng.shuffle(tools)
        readers = [lambda data, op=op: dispatch(op, data) for op in tools]
        rules = [cp.identify(decoder, read) for read in readers]
        for task_id, task in enumerate(TASKS):
            goal = cp.identify(decoder, lambda data: reference(task, data))
            # Move every tool to a different slot after the planner has learned it.
            shifted = readers[1:]+readers[:1]
            program, retries = revalidate(decoder, rules, goal, shifted)
            correct = 0
            for n in (4, 13, 64, 127):
                data = rng.randbytes(n*n*3)
                correct += int(execute(shifted, program, data) == reference(task, data))
            rows.append(dict(task=task_id, program=program, correct=correct, retries=retries,
                             rejected=sum(not r["valid"].item() for r in rules)))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
