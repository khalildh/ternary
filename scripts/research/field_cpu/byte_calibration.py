"""Paired wall-clock trials of initial calibration and live tool recovery."""
import json
from time import perf_counter

import numpy as np

from .byte_programs import bp, identify
from .byte_recovery import setup, trial


def calibrate(readers, width, packed):
    primary = bp.decoder(width, packed=packed)
    rules, calls, fallback = [], [], []
    for index, read in enumerate(readers):
        replies = {}

        def query(data):
            if data not in replies:
                replies[data] = read(data)
            return replies[data]

        rule = identify(primary, query)
        if packed and rule["need_full"].item():
            fallback.append(index)
            rule = identify(bp.decoder(width), query)
        rules.append(rule)
        calls.append(len(replies))
    return rules, calls, fallback


def measure(packed):
    stats = dict(packed=packed)

    def learn(readers):
        start = perf_counter()
        rules, calls, fallback = calibrate(readers, 48, packed)
        stats.update(calibration_s=perf_counter()-start, calibration_calls=calls, fallback=fallback)
        return rules

    start = perf_counter()
    graph, readers, buffers = setup(569, True, calibrate=learn)
    result = trial(graph, readers, buffers, (1, 0, 2, 3))
    stats.update(total_s=perf_counter()-start, **result)
    model = {key: value for key, value in graph.initial.items() if key.startswith("model_")}
    return stats, model


def benchmark(rounds=3):
    rows = []
    for i in range(rounds):
        baseline = None
        for packed in (bool(i%2), not i%2):
            row, model = measure(packed)
            if baseline is not None:
                for name, values in model.items():
                    np.testing.assert_array_equal(values, baseline[name])
            baseline = model
            rows.append(row)
    return rows


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
