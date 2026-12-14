"""Learn short action sequences from a continuous stream of categorical observations."""
import numpy as np

from .tensor_recurrence import Graph


def compile_online(states, slots, depth=2):
    """An observation updates one edge before planning the next macro."""
    if any(type(x) is not int or x < 1 for x in (states, slots, depth)) or states > 64 or depth > 8 or slots**depth > 512:
        raise ValueError("invalid online graph dimensions")
    macros = slots**depth
    g = Graph()
    g.meta.update(states=states, slots=slots, depth=depth)
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def port(name, default):
        return g.state(name, np.asarray(default, np.int64))

    def equal(x, y):
        return op("sub", one, op("sign", op("abs", op("sub", x, y))))

    current = port("current", 0)
    goal = port("goal", 0)
    previous = port("previous", -1)
    last = port("last", -1)
    visits = port("visits", np.zeros((states, macros), np.int64))
    edges = port("edges", np.full((states, macros), -1, np.int64))
    priority = port("priority", np.arange(macros))
    rows, cols = c(np.arange(states)), c(np.arange(macros))
    update = op("mul", op("expand", equal(rows, previous), axis=1), equal(cols, last))
    visits = op("add", visits, update)
    # Last observation wins. A failed replay removes the old predicted edge.
    edges = op("where", update, current, edges)
    known = op("maximum", zero, op("sign", op("add", edges, one)))
    safe = op("maximum", zero, edges)
    values = op("mul", equal(rows, goal), c(states+1))
    for _ in range(states-1):
        scores = op("mul", known, op("take", values, safe))
        best = op("max", scores, axis=1)
        values = op("maximum", values, op("sub", best, one))
    scores = op("mul", op("take", known, current), op("take", values, op("take", safe, current)))
    exploit = op("sign", op("max", scores, axis=0))
    explore = op("sub", zero, op("take", visits, current))
    utility = op("where", exploit, scores, explore)
    ranked = op("add", op("mul", c(macros), utility), priority)
    chosen = equal(ranked, op("max", ranked, axis=0))
    done = equal(current, goal)
    index = op("where", done, c(-1), op("sum", op("mul", chosen, cols), axis=0))
    programs = np.indices((slots,)*depth).reshape(depth, -1).T
    program = op("take", c(programs), op("maximum", zero, index))
    g.outputs.update(current=current, goal=goal, priority=priority, previous=current, last=index,
                     visits=visits, edges=edges)
    g.observers.update(done=done, exploit=exploit, program=program)
    return g


class Online:
    """Execute on a disposable session. Exploration can change persistent data."""
    def __init__(self, graph, seed):
        self.graph = graph
        self.state = graph.fresh()
        self.rng = np.random.default_rng(seed)

    def run(self, read, invoke, target, budget=128):
        n = self.graph.meta["states"]
        if type(target) is not int or not 0 <= target < n or type(budget) is not int or budget < 0:
            raise ValueError("invalid goal or budget")
        self.state["goal"] = np.asarray(target, np.int64)
        self.state["last"] = np.asarray(-1, np.int64)
        current = read()
        history = []
        while True:
            if type(current) is not int or not 0 <= current < n:
                return "unknown", history
            self.state["current"] = np.asarray(current, np.int64)
            self.state["priority"] = self.rng.permutation(len(self.state["priority"]))
            self.state, obs = self.graph(self.state)
            if obs["done"].item():
                return ("done" if history else "unverified"), history
            if len(history)+self.graph.meta["depth"] > budget:
                return "budget", history
            origin = current
            for slot in obs["program"]:
                invoke(int(slot))
                history.append(bool(obs["exploit"].item()))
                current = read()
                if current != origin:
                    break
