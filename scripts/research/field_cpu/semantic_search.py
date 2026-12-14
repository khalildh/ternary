"""Search deterministic pipelines by interning vectors of intermediate outputs."""
from functools import lru_cache

import numpy as np

from tfs.goal_planner import compile_planner
from .manual_tools import execute


class Search:
    """Reuse one observed transition graph across many output goals.

    Equal vectors admit the same continuations for pure, total filters. A new
    counterexample requires rebuilding the equivalence classes from the root.
    """
    def __init__(self, tools, invoke=execute, cache_size=32768):
        self.tools = tuple(tools)
        if not self.tools or len(set(self.tools)) != len(self.tools):
            raise ValueError("expected distinct filters")
        self.invoke = lru_cache(maxsize=cache_size)(invoke)

    def build(self, inputs, depth, *, limit=10000):
        inputs = tuple(inputs)
        if not inputs or type(depth) is not int or depth < 0 or limit < 1:
            raise ValueError("invalid search bounds")
        index = {inputs: 0}
        queue = [(inputs, 0)]
        edges = []
        for state, distance in queue:
            if distance == depth:
                edges.append([-1]*len(self.tools))
                continue
            row = []
            for tool in self.tools:
                nxt = tuple(self.invoke(tool, data) for data in state)
                if nxt not in index:
                    if len(index) >= limit:
                        raise ValueError("distinct output limit exceeded")
                    index[nxt] = len(index)
                    queue.append((nxt, distance+1))
                row.append(index[nxt])
            edges.append(row)
        graph = compile_planner(len(queue), len(self.tools), horizon=depth)
        graph.initial["edges"][:] = edges
        self.index, self.graph = index, graph
        info = self.invoke.cache_info()
        return dict(states=len(queue), transitions=int(np.count_nonzero(graph.initial["edges"] >= 0)),
                    invocations=info.misses, hits=info.hits)

    def plan(self, outputs):
        target = self.index.get(tuple(outputs))
        if target is None:
            return None
        state = self.graph.fresh()
        state["goals"][target] = 1
        steps = []
        for _ in range(self.graph.meta["horizon"]+1):
            state, obs = self.graph(state)
            if obs["reached"].item():
                return tuple(steps)
            if not obs["active"].item():
                return None
            steps.append(self.tools[obs["action"].item()])
        raise RuntimeError("exceeded planning horizon")

    def refine(self, examples, depth, *, limit=10000):
        """Add the first failing training example until the whole set agrees."""
        rows = list(examples)
        if not rows:
            raise ValueError("need examples")
        active = [rows[0]]
        history = []
        while True:
            stats = self.build((x for x, _ in active), depth, limit=limit)
            program = self.plan(y for _, y in active)
            history.append(dict(**stats, program=program))
            if program is None:
                return None, history
            for x, target in rows:
                data = x
                for tool in program:
                    data = self.invoke(tool, data)
                if data != target:
                    if (x, target) in active:
                        raise RuntimeError("filter behavior changed")
                    active.append((x, target))
                    break
            else:
                return program, history
