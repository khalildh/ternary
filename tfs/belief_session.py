"""Plan synchronizing action sequences over sets of possible session states."""
from functools import lru_cache

import numpy as np

from .session_policy import interface
from .tensor_frontier import solve
from .tensor_recurrence import Graph


def compile_belief(model, actions, sensors, visible, *, stable_goal=False):
    transitions, readings = interface(model, actions, sensors)
    if not visible or not set(visible) <= set(sensors) or len(set(visible)) != len(visible):
        raise ValueError("expected a nonempty subset of sensors")
    n = len(transitions)
    g = Graph()
    g.meta.update(actions=list(actions), sensors=list(sensors), visible=list(visible))
    op, c = g.op, g.const
    prior = g.state("prior", np.ones(n, np.int64))
    # Separate histories in which the one permitted silent drop already occurred.
    spent = g.state("spent", np.zeros(n, np.int64))
    tolerate = g.state("tolerate", np.array(0, np.int64))
    observation = g.state("observation", np.zeros(len(visible), np.int64))
    target = g.state("target", np.zeros(len(sensors), np.int64))
    choice = g.state("choice", np.array(0, np.int64))
    g.outputs.update(prior=prior, spent=spent, tolerate=tolerate, observation=observation, target=target, choice=choice)

    def matches(table, value):
        gap = op("max", op("abs", op("sub", c(table), value)), axis=1)
        return op("sub", c(1), op("sign", gap))

    columns = [sensors.index(s) for s in visible]
    possible = matches(readings[:, columns], observation)
    looks_done = matches(readings[:, columns], op("take", target, c(columns)))
    filtered = op("mul", prior, possible)
    spent_now = op("mul", spent, possible)
    # Unexpected readings invalidate the prediction. Reconsider all compatible states.
    compatible = op("max", op("maximum", filtered, spent_now), axis=0)
    clean = op("where", compatible, filtered, possible)
    belief = op("maximum", clean, spent_now)
    goal = matches(readings, target)
    if stable_goal:
        # A single subsequent action must not expose a different reading.
        unchanged = op("take", goal, c(transitions))
        stable = op("sub", c(1), op("max", op("sub", c(1), unchanged), axis=1))
        goal = op("mul", goal, stable)
    # Search expands the unfiltered input set without assuming future readings.
    destinations = op("take", c(transitions.T), choice)
    edges = op("sub", c(1), op("sign", op("abs", op("sub", op("expand", destinations, axis=1),
                                                      c(np.arange(n))))))
    def advance(normal, dropped):
        moved = op("sign", op("matmul", normal, edges))
        missed = op("maximum", op("sign", op("matmul", dropped, edges)),
                    op("mul", tolerate, normal))
        return moved, missed

    clean_next, spent_next = advance(clean, spent_now)
    moved, missed = advance(prior, spent)
    # An off-target reading triggers replanning. A dropped action that
    # looks successful must actually leave the session at the goal.
    nominal = op("where", op("max", moved, axis=0), moved, missed)
    wrong = op("max", op("abs", op("sub", nominal, goal)), axis=0)
    hidden = op("mul", missed, op("mul", looks_done, op("sub", c(1), goal)))
    failed = op("maximum", wrong, op("max", hidden, axis=0))
    successor = op("where", failed, op("pack", moved, missed), c(np.zeros(2*n, np.int64)))
    g.observers.update(belief=belief, goal=goal, successor=successor, compatible=compatible,
                       search=op("pack", clean, spent_now), clean_next=clean_next, spent_next=spent_next)
    return g


class Planner:
    def __init__(self, graph, limit=256):
        self.graph = graph
        self.actions = graph.meta["actions"]
        self.limit = limit
        self.plan = lru_cache(maxsize=256)(self._plan)

    def _plan(self, belief, target, allow_drop):
        inputs = self.graph.fresh()
        inputs["target"][:] = target
        inputs["tolerate"] = np.array(int(allow_drop), np.int64)

        def advance(index, encoded):
            mask = np.frombuffer(encoded, np.uint8).astype(np.int64)
            inputs["prior"], inputs["spent"] = np.split(mask, 2)
            inputs["choice"] = np.array(index, np.int64)
            return self.graph(inputs)[1]["successor"].astype(np.uint8).tobytes()

        return solve([belief], [bytes(len(belief))], range(len(self.actions)), advance,
                     width=len(belief)+1, initial=min(8, self.limit), limit=self.limit)

    def run(self, invoke, target, budget=16, *, allow_drop=False):
        meta = self.graph.meta
        if (type(budget) is not int or budget < 0 or len(target) != len(meta["sensors"])
                or any(type(x) is not int or not 0 <= x <= 255 for x in target)):
            raise ValueError("invalid budget or goal")
        inputs = self.graph.fresh()
        inputs["target"][:] = target
        inputs["tolerate"] = np.array(int(bool(allow_drop)), np.int64)
        history = []
        for step in range(budget+1):
            values = [invoke(s) for s in meta["visible"]]
            if any(type(x) is not int or not 0 <= x <= 255 for x in values):
                return "unresolved", history
            inputs["observation"][:] = values
            obs = self.graph(inputs)[1]
            belief, goal = obs["belief"], obs["goal"]
            if not belief.any() or goal.sum() != 1:
                return "unresolved", history
            if np.array_equal(belief, goal):
                return "done", history
            if step == budget:
                return "budget", history
            result = self.plan(obs["search"].astype(np.uint8).tobytes(), tuple(target), bool(allow_drop))
            if result["status"] != "solved":
                return result["status"], history
            index = result["ids"][0]
            history.append(dict(slot=self.actions[index], candidates=int(belief.sum()),
                                reset=not bool(obs["compatible"].item())))
            inputs["choice"] = np.array(index, np.int64)
            update = self.graph(inputs)[1]
            inputs["prior"] = update["clean_next"]
            inputs["spent"] = update["spent_next"]
            invoke(self.actions[index])
