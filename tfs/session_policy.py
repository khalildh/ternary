"""Plan against observations of persistent, previously learned Mealy machines."""
import numpy as np

from .tensor_recurrence import Graph


def interface(model, actions, sensors):
    """Extract action transitions and validate the designated read-only calls."""
    n = model.meta["states"]
    if (not isinstance(actions, bytes) or not isinstance(sensors, bytes) or not actions or not sensors
            or len(set(actions+sensors)) != len(actions+sensors) or not 1 <= n <= 128):
        raise ValueError("invalid session dimensions")
    columns = []
    for symbol in [*actions, *sensors]:
        state, obs = model(dict(state=np.arange(n), byte=np.array([symbol])))
        if obs["unknown"].item():
            raise ValueError("unknown interface symbol")
        columns.append((state["state"], obs["output"]))
    transitions = np.stack([x for x, _ in columns[:len(actions)]], axis=1)
    readings = []
    for targets, output in columns[len(actions):]:
        if (not np.array_equal(targets, np.arange(n)) or not output[:, 0].all()
                or output[:, 1:].any()):
            raise ValueError("expected read-only single-byte sensors")
        readings.append(output[:, 0]-1)

    return transitions, np.stack(readings, axis=1)


def compile_policy(model, actions, sensors):
    """Read-only sensors must identify a state before any action is selected."""
    transitions, readings = interface(model, actions, sensors)
    n = len(transitions)
    g = Graph()
    g.meta.update(actions=list(actions), sensors=list(sensors))
    op, c = g.op, g.const
    expected = c(readings)
    current = g.state("current", np.zeros(len(sensors), np.int64))
    goal = g.state("goal", np.zeros(len(sensors), np.int64))
    g.outputs.update(current=current, goal=goal)

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    def match(port):
        errors = op("max", op("abs", op("sub", expected, port)), axis=1)
        return equal(errors, c(0))

    # A goal starts at n+1. Each backwards step reduces its value by one.
    values = op("mul", match(goal), c(n+1))
    edges = c(transitions)
    for _ in range(n-1):
        best = op("max", op("take", values, edges), axis=1)
        values = op("maximum", values, op("sub", best, c(1)))

    possible = match(current)
    identified = equal(op("sum", possible, axis=0), c(1))
    value = op("sum", op("mul", possible, values), axis=0)
    done = op("mul", identified, equal(value, c(n+1)))
    ready = op("mul", identified, op("mul", op("sign", value), op("sub", c(1), done)))
    scores = op("matmul", possible, op("take", values, edges))
    best = equal(scores, op("max", scores, axis=0))
    priority = op("max", op("mul", best, c(np.arange(len(actions), 0, -1))), axis=0)
    index = op("sub", c(len(actions)), priority)
    g.observers.update(done=done, action=op("where", ready, index, c(-1)),
                       distance=op("where", ready, op("sub", c(n+1), value),
                                   op("where", done, c(0), c(-1))))
    return g


def run(policy, invoke, target, budget=16):
    """Observe again after every command, including after the final allowed step."""
    actions, sensors = policy.meta["actions"], policy.meta["sensors"]
    if type(budget) is not int or budget < 0 or len(target) != len(sensors):
        raise ValueError("invalid budget or target dimensions")
    goal = np.asarray(target)
    if goal.dtype.kind not in "iu" or goal.shape != (len(sensors),) or not np.all((goal >= 0) & (goal <= 255)):
        raise ValueError("expected one byte per target sensor")
    history = []
    for step in range(budget+1):
        readings = [invoke(s) for s in sensors]
        if any(type(x) is not int or not 0 <= x <= 255 for x in readings):
            return "unresolved", history
        _, obs = policy(dict(current=np.array(readings, np.int64), goal=goal.astype(np.int64)))
        if obs["done"].item():
            return "done", history
        index = obs["action"].item()
        if index < 0:
            return "unresolved", history
        if step == budget:
            return "budget", history
        history.append((actions[index], obs["distance"].item()))
        invoke(actions[index])
