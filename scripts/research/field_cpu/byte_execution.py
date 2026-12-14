"""Compare fixed and feedback-controlled calls through hidden permutations."""
import json
import random

import numpy as np

from tfs.byte_execution import compile_execution
from .byte_calibration import calibrate
from .byte_programs import bp, inventory, target


def drive(graph, invoke, data):
    state = graph.fresh()
    if not isinstance(data, bytes) or len(data) != state["data"].size:
        raise ValueError("wrong input width")
    state["data"][:] = np.frombuffer(data, np.uint8)
    while True:
        state, obs = graph(state)
        if obs["done"].item():
            return obs["data"].astype(np.uint8).tobytes(), state["calls"].item()
        if obs["exhausted"].item():
            return None, state["calls"].item()
        slot = obs["tool"].item()
        if slot >= 0:
            output = invoke(slot, obs["data"].astype(np.uint8).tobytes())
            if isinstance(output, bytes) and len(output) == len(data):
                state["reply"][:] = np.frombuffer(output, np.uint8)
                state["available"][:] = 1


def environment(readers, schedule):
    events = iter(schedule)

    def invoke(slot, data):
        mapping, drop = next(events)
        result = readers[mapping[slot]](data)
        return None if drop else result

    return invoke


def evaluate(seed=572, trials=16, budget=32):
    rng = random.Random(seed)
    tools = inventory()
    readers = [tools[i] for i in (0, 1, 4, 5)]
    rules, calls, _ = calibrate(readers, 48, True)
    samples = [b"Abc_Xyz0"*6, rng.randbytes(48), rng.randbytes(48)]
    examples = [(x, target("mixed", x)) for x in samples]
    program = bp.solve(bp.compile_program(rules, examples))
    graph = compile_execution(rules, program, budget=budget)
    retry = compile_execution(rules, program, budget=budget, reroute=False)
    buffers = [rng.randbytes(48) for _ in range(trials)]
    rows = []
    for period, loss in ((0, 0), (8, 0), (1, 0), (1, 0.25), (1, 1)):
        fixed = retried = correct = stopped = wrong = 0
        counts, retry_counts = [], []
        for data in buffers:
            order = list(range(len(readers)))
            schedule = []
            for tick in range(max(budget, len(program))):
                if period and tick % period == 0:
                    rng.shuffle(order)
                schedule.append((tuple(order), rng.random() < loss))
            expected = target("mixed", data)
            invoke = environment(readers, schedule)
            output = data
            for action in program:
                output = invoke(action, output)
                if output is None:
                    break
            fixed += int(output == expected)
            repeated, attempts = drive(retry, environment(readers, schedule), data)
            retried += int(repeated == expected)
            retry_counts.append(attempts)
            result, used = drive(graph, environment(readers, schedule), data)
            counts.append(used)
            correct += int(result == expected)
            stopped += int(result is None)
            wrong += int(result is not None and result != expected)
        rows.append(dict(period=period, loss=loss, fixed=fixed, retry=retried,
                         retry_calls=retry_counts, correct=correct,
                         stopped=stopped, wrong=wrong, calls=counts))
    return dict(seed=seed, trials=trials, budget=budget, calibration=calls,
                program=program, results=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
