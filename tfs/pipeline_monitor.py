"""Learn stable stage observations from example runs and flag mismatches."""
import numpy as np

from .tensor_recurrence import Graph


def monitor(stages, features):
    if stages < 1 or features < 1:
        raise ValueError("expected positive dimensions")
    g = Graph()
    op, c = g.op, g.const
    def port(name):
        return g.state(name, np.zeros((stages, features), np.int64))

    first, second, current = map(port, ("first", "second", "current"))
    g.outputs.update(first=first, second=second, current=current)
    def differs(x, y):
        return op("sign", op("abs", op("sub", x, y)))

    stable = op("sub", c(1), differs(first, second))
    violations = op("mul", stable, differs(first, current))
    failed = op("max", violations, axis=1)
    g.observers.update(stable=stable, failed=failed, retry=op("max", failed, axis=0))
    return g
