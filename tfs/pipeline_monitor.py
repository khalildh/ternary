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


def encode_trace(blobs, width):
    """Intern exact LF-delimited rows within a run. Zero is reserved for padding."""
    ids = {}
    rows = np.zeros((len(blobs), width), np.int64)
    for stage, blob in enumerate(blobs):
        if not blob.endswith(b"\n"):
            raise ValueError("expected LF-terminated records")
        records = blob[:-1].split(b"\n")
        if len(records) > width:
            raise ValueError("trace too wide")
        for j, record in enumerate(records):
            rows[stage, j] = ids.setdefault(record, len(ids)+1)
    return rows


def row_monitor(stages, width, max_offset=3):
    """Infer contiguous forward or backward slices from two stage traces."""
    if stages < 1 or width < 1 or max_offset < 0:
        raise ValueError("invalid trace dimensions")
    g = Graph()
    op, c = g.op, g.const
    position = c(np.arange(width))
    offset = c(np.arange(max_offset+1)[:, None])
    indices = op("add", position, offset)
    bases = c((np.arange(stages)*width)[:, None, None])

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    def fit(name):
        trace = g.state(name, np.zeros((stages+1, width), np.int64))
        g.outputs[name] = trace
        before = op("take", trace, c(np.arange(stages)))
        after = op("take", trace, c(np.arange(1, stages+1)))
        lengths = op("sum", op("sign", before), axis=1, keepdims=True)
        sizes = op("sum", op("sign", after), axis=1, keepdims=True)
        drop = op("sub", lengths, sizes)
        flat = op("reshape", before, shape=[-1])
        target = op("expand", after, axis=1)
        last = op("expand", op("sub", lengths, c(1)), axis=1)
        valid = op("maximum", c(0), op("sign", op("sub", op("expand", lengths, axis=1), indices)))
        matches = []
        for addresses in (indices, op("sub", last, indices)):
            safe = op("add", bases, op("mul", addresses, valid))
            values = op("mul", valid, op("take", flat, safe))
            mismatch = op("mul", op("sign", target), op("sub", c(1), equal(values, target)))
            matches.append(equal(op("max", mismatch, axis=2), c(0)))
        return drop, op("mul", op("sign", sizes), op("concat", *matches, axis=1))

    a, first = fit("first")
    b, second = fit("second")
    d, current = fit("current")
    rules = op("mul", equal(a, b), op("mul", first, second))
    unique = equal(op("sum", rules, axis=1, keepdims=True), c(1))
    agrees = op("max", op("mul", rules, current), axis=1, keepdims=True)
    failed = op("sub", c(1), op("mul", unique, op("mul", equal(a, d), agrees)))
    g.observers.update(rules=rules, failed=failed, retry=op("max", failed, axis=0))
    return g
