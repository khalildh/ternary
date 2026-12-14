"""Swap two anonymous live tools after the first command of a mixed program."""
import json
import random

from .byte_programs import bp, execute, identify, inventory, run, target


def evaluate(seed=569):
    rng = random.Random(seed)
    tools = inventory()
    readers = [tools[i] for i in (0, 1, 4, 5)]
    decoder = bp.decoder(48)
    rules = [identify(decoder, read) for read in readers]
    samples = [b"Abc_Xyz0"*6, rng.randbytes(48), rng.randbytes(48)]
    pairs = [(x, target("mixed", x)) for x in samples]
    graph = bp.compile_refinement(rules, pairs, capacity=128, repairs=4)
    calls = [0]*len(readers)

    def invoke(index, data):
        if sum(calls) == 1:
            readers[0], readers[1] = readers[1], readers[0]
        calls[index] += 1
        return readers[index](data)

    ports = [lambda data, i=i: invoke(i, data) for i in range(len(readers))]
    repairs = []
    history, selected = run(graph, ports, repairs=repairs)
    buffers = [rng.randbytes(3*n*n) for n in (4, 13, 64, 127)]
    correct = sum(execute(readers, history[-1], x) == target("mixed", x) for x in buffers)
    return dict(history=history, selected=selected, repairs=repairs, calls=calls,
                repair_probes=len(repairs)*len(decoder.meta["probes"]),
                correct=correct, total=len(buffers))


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
