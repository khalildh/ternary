"""A single recurrent graph with grounded requests and capability-gated controllers."""
import numpy as np

from . import instruction_memory as language
from .byte_execution import compile_execution
from .byte_program import compile_refinement
from .tensor_recurrence import Graph, inline

GOALS = ("recall", "archive", "transform", "transfer", "counter")
# Trusted adapter capabilities. In particular an unmodeled changing scalar
# source must never fall through to the stationary controller.
PORTS = ("tokens", "files", "buffers", "receipts", "atomic", "bounded", "stationary", "sandbox")
ROUTES = ("recall", "archive", "transform", "ledger", "snapshot", "moving", "fixed", "counter")


def _attach(g, name, child, active, bindings=None):
    """Inline a child and freeze its private state while another controller runs."""
    inputs = dict(bindings or {})
    for key, value in child.initial.items():
        if key not in inputs:
            inputs[key] = g.state(name+"."+key, value)
    outputs, obs = inline(g, child, inputs)
    for key, value in outputs.items():
        if bindings and key in bindings:
            continue
        g.outputs[name+"."+key] = g.op("where", active, value, inputs[key])
    return obs


def compile_pipeline(rules, examples, capacity=128):
    """Feed the verified program and repaired model directly into execution."""
    g = compile_refinement(rules, examples, capacity, repairs=8, recall=True)
    op, c = g.op, g.const
    executing = g.state("executing", np.zeros(1, np.int64))
    for key, value in list(g.outputs.items()):
        g.outputs[key] = op("where", executing, "s:"+key, value)
    g.outputs["executing"] = op("maximum", executing, g.observers["done"])
    executor = compile_execution(rules, [], budget=32, trace_capacity=capacity)
    links = {k: "s:"+k for k in ("length", "program", "model_valid", "model_source", "model_lut")}
    live = _attach(g, "live", executor, executing, links)
    for key in ("tool", "data", "done"):
        g.observers[key] = op("where", executing, live[key], g.observers[key] if key != "done" else c(0))
    g.observers.update(executing=executing, exhausted=live["exhausted"])
    return g


def compile_agent(parts, lessons, *, bins=4096):
    """Compile calibrated components with one instruction memory and one checkpoint."""
    if set(parts) != set(ROUTES):
        raise ValueError("missing agent components")
    g = Graph()
    g.meta.update(bits=len(GOALS), routes=list(ROUTES), ports=list(PORTS))
    op, c = g.op, g.const
    language.lower(g, c(np.eye(len(GOALS), dtype=np.int64)), len(GOALS), bins)
    for text, goal in lessons:
        g.initial.update(language.teach(g, g.fresh(), text, GOALS.index(goal)))
    wanted = g.observers["wanted"]
    def equal(a, b):
        return op("sub", c(1), op("sign", op("abs", op("sub", a, b))))

    ports = g.state("ports", np.zeros(len(PORTS), np.int64))
    g.outputs["ports"] = ports
    goals = c([GOALS.index("transfer" if r in ("ledger", "snapshot", "moving", "fixed") else r)
               for r in ROUTES])
    unique = equal(op("sum", wanted, axis=0), c(1))
    single = op("mul", unique, op("mul", ports, op("take", wanted, goals)))
    # A compressed input must be restored and verified before transforming
    # the resulting buffer. Require both resources before starting either.
    pair = c([int(k in ("archive", "transform")) for k in GOALS])
    compound = equal(op("sum", equal(wanted, pair), axis=0), c(len(GOALS)))
    resources = op("take", ports, c([PORTS.index("files"), PORTS.index("buffers")]))
    chain = op("mul", compound, equal(op("sum", resources, axis=0), c(2)))
    released = g.state("released", np.array(0, np.int64))
    stage = op("where", released, c(ROUTES.index("transform")), c(ROUTES.index("archive")))
    eligible = op("maximum", single, op("mul", chain, equal(c(np.arange(len(ROUTES))), stage)))
    rank = op("mul", eligible, c(np.arange(len(ROUTES), 0, -1)))
    best = op("max", rank, axis=0)
    route = op("where", best, op("sub", c(len(ROUTES)), best), c(-1))
    g.observers.update(route=route, chain=chain)
    for i, name in enumerate(ROUTES):
        active = equal(route, c(i))
        obs = _attach(g, name, parts[name], active)
        for key, value in obs.items():
            g.observers[name+"."+key] = op("where", active, value, c(0))
    verified = op("max", g.observers["archive.reached"], axis=0)
    g.outputs["released"] = op("maximum", released, op("mul", chain, verified))
    return g


class Agent:
    """Persist language and learned tool state between requests, reset execution."""
    def __init__(self, graph):
        self.graph = graph
        self.memory = graph.fresh()

    def teach(self, text, goal):
        self.memory = language.teach(self.graph, self.memory, text, GOALS.index(goal))

    def begin(self, text, ports):
        self.state = language.request(self.graph, self.memory.copy(), text)
        self.state["ports"] = np.array([int(k in ports) for k in PORTS], np.int64)
        return self.select()

    def select(self):
        index = self.graph(self.state)[1]["route"].item()
        self.route = None if index < 0 else ROUTES[index]
        return self.route

    def tick(self, **feedback):
        if self.route is None:
            raise ValueError("request not grounded")
        prefix = self.route+"."
        for key, value in feedback.items():
            port = prefix+key
            template = self.state[port]
            self.state[port] = np.asarray(value, template.dtype).reshape(template.shape)
        state, obs = self.graph(self.state)
        if obs["route"].item() != ROUTES.index(self.route):
            raise RuntimeError("controller changed, select the next stage")
        self.state = state
        return {k[len(prefix):]: v for k, v in obs.items() if k.startswith(prefix)}

    def retain(self):
        for key in ("archive.previous", "archive.transitions", "archive.prior",
                    "counter.edges", "counter.visits", "transform.model_valid",
                    "transform.model_source", "transform.model_lut"):
            if key.startswith(self.route+"."):
                self.memory[key] = self.state[key].copy()
        self.memory["archive.costs"] = self.memory["archive.prior"].copy()

    def save(self, path):
        self.graph.initial.update(self.memory)
        self.graph.save(path)
