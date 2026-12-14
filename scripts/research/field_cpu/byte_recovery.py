"""Swap two anonymous live tools after the first command of a mixed program."""
import itertools
import json
import random

from .byte_programs import bp, execute, identify, inventory, run, target


def setup(seed, recall, *, calibrate=None):
    rng = random.Random(seed)
    tools = inventory()
    readers = [tools[i] for i in (0, 1, 4, 5)]
    if calibrate is None:
        decoder = bp.decoder(48)
        rules = [identify(decoder, read) for read in readers]
    else:
        rules = calibrate(readers)
    samples = [b"Abc_Xyz0"*6, rng.randbytes(48), rng.randbytes(48)]
    pairs = [(x, target("mixed", x)) for x in samples]
    graph = bp.compile_refinement(rules, pairs, capacity=128, repairs=8 if recall else 4,
                                  recall=recall)
    buffers = [rng.randbytes(3*n*n) for n in (4, 13, 64, 127)]
    return graph, readers, buffers


def trial(graph, initial, buffers, order):
    readers = initial.copy()
    calls = [0]*len(readers)

    def invoke(index, data):
        if sum(calls) == 1:
            readers[:] = [initial[i] for i in order]
        calls[index] += 1
        return readers[index](data)

    ports = [lambda data, i=i: invoke(i, data) for i in range(len(readers))]
    repairs = []
    stats = {"probes": 0}
    history, selected = run(graph, ports, repairs=repairs, stats=stats)
    correct = sum(execute(readers, history[-1], x) == target("mixed", x) for x in buffers)
    return dict(history=history, selected=selected, repairs=repairs, calls=calls,
                repair_probes=stats["probes"],
                correct=correct, total=len(buffers))


def evaluate(seed=569, *, recall=False):
    return trial(*setup(seed, recall), (1, 0, 2, 3))


def permutations(seed=569):
    experiment = setup(seed, True)
    return [dict(order=order, **trial(*experiment, order))
            for order in itertools.permutations(range(4))]


if __name__ == "__main__":
    import sys
    print(json.dumps(permutations() if "--recall" in sys.argv else evaluate(), indent=2))
