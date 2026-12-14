"""Relearn opaque stdin pipelines after unannounced command reassignments."""
from collections import Counter
from functools import lru_cache
from itertools import chain, permutations
import json
import random

import numpy as np

from tfs.pipeline_monitor import encode_ordered_trace, encode_trace, monitor, row_monitor
from tfs.table_dialogue import verification_graph
from tfs.tensor_frontier import solve
from .manual_tools import execute

COMMANDS = (("/usr/bin/tac",), ("/usr/bin/tail", "-n", "+2"), ("/usr/bin/sort",))
EXAMPLES = ((b"d\na\ne\nb\nf\nc\n", b"e\nb\nf\n"),
            (b"z\nu\np\nv\nt\nw\nq\n", b"p\nv\nt\nw\n"))


def run(program, invoke, data, *, rows=False):
    trace = [data] if rows else []
    for slot in program:
        before = data.splitlines()
        data = invoke(slot, data)
        if rows:
            trace.append(data)
            continue
        after = data.splitlines()
        if not before or not after:
            raise ValueError("empty stage")
        trace.append([len(after)-len(before), after[0] == before[-1], after[-1] == before[0],
                      after[-1] == before[-1], after[0] == before[0]])
    return data, trace if rows else np.array(trace, np.int64)


class Agent:
    def __init__(self, policy, *, examples=EXAMPLES):
        self.examples = examples
        if policy not in ("frozen", "always", "adaptive", "monitored", "monitor_only", "rows", "ordered"):
            raise ValueError("unknown policy")
        self.policy = policy
        self.graph = verification_graph()
        self.state = self.graph.fresh()
        self.program = None
        self.catalog = {}
        self.counts = Counter(checks=0, retries=0, discoveries=0, stale=0, calls=0, abstained=0)

    def discover(self, invoke):
        self.program = None
        self.counts["discoveries"] += 1
        examples, goals = zip(*self.examples)
        cached = lru_cache(maxsize=512)(invoke)
        result = solve(examples, goals, range(3), cached, width=64, limit=128)
        if result["status"] != "solved":
            raise ValueError(result["status"])
        program = tuple(result["ids"])
        first, second = [run(program, cached, x, rows=self.policy in ("rows", "ordered"))[1] for x in examples]
        if self.policy not in ("rows", "ordered"):
            self.monitor = monitor(*first.shape)
        self.reference = dict(first=first, second=second)
        self.counts["max_steps"] = max(self.counts["max_steps"], len(program))
        self.program = program
        self.confirm()

    def confirm(self):
        label = self.catalog.setdefault(self.program, len(self.catalog))
        self.state, _ = self.graph(dict(self.state, field=np.array([label])))

    def violated(self, trace):
        state = dict(self.reference, current=trace)
        if self.policy in ("rows", "ordered"):
            width = max(blob.count(b"\n") for blob in chain.from_iterable(state.values()))
            if any(not blob.endswith(b"\n") for blob in chain.from_iterable(state.values())):
                return True
            if self.policy == "ordered":
                size = max(len(row) for blob in chain.from_iterable(state.values())
                           for row in blob.split(b"\n"))
                if width > 256 or size > 512:
                    return True
                size = max(1, size)
                graph = row_monitor(len(self.program), width, row_bytes=size)
                state = {key:array for name, blobs in state.items()
                         for key, array in encode_ordered_trace(name, blobs, width, size).items()}
            else:
                graph = row_monitor(len(self.program), width)
                state = {name:encode_trace(blobs, width) for name, blobs in state.items()}
        else:
            graph = self.monitor
        return graph(state)[1]["retry"].item()

    def answer(self, invoke, data):
        if self.program is None:
            self.discover(invoke)
        elif self.policy not in ("frozen", "monitor_only", "rows", "ordered"):
            _, obs = self.graph(self.state)
            if self.policy == "always" or obs["due"].item():
                self.counts["checks"] += 1
                if any(run(self.program, invoke, x)[0] != y for x, y in self.examples):
                    self.discover(invoke)
                else:
                    self.confirm()
        for attempt in range(2):
            output, trace = run(self.program, invoke, data, rows=self.policy in ("rows", "ordered"))
            check = self.policy in ("monitored", "monitor_only", "rows", "ordered")
            if not check or not self.violated(trace):
                self.state["uses"] = self.state["uses"]+1
                return output
            if not attempt:
                self.counts["retries"] += 1
                self.discover(invoke)
        self.program = None
        self.counts["abstained"] += 1
        return None


def evaluate(seed=721, turns=36):
    rng = random.Random(seed)
    layouts = list(permutations(COMMANDS))
    layout = layouts[0]
    agents = {name: Agent(name) for name in ("frozen", "always", "adaptive", "monitored", "monitor_only")}
    changes = 0
    for i in range(turns):
        if i and rng.random() < .25:
            layout = rng.choice([x for x in layouts if x != layout])
            changes += 1
        rows = [f"{x:05d}\n".encode() for x in rng.sample(range(100000), rng.randint(8, 25))]
        for agent in agents.values():
            def invoke(slot, data):
                agent.counts["calls"] += 1
                return execute(layout[slot], data)

            output = agent.answer(invoke, b"".join(rows))
            agent.counts["stale"] += int(output is not None and output != b"".join(rows[2:-1]))
    return dict(seed=seed, turns=turns, changes=changes,
                policies={k:dict(v.counts) for k,v in agents.items()})


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
