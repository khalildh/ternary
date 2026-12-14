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


def encode_ordered_trace(name, blobs, width, row_bytes):
    """Keep exact row IDs and expose raw output bytes for lexical comparisons."""
    ids = encode_trace(blobs, width)
    raw = np.zeros((len(blobs)-1, width, row_bytes), np.int16)
    for stage, blob in enumerate(blobs[1:]):
        for j, record in enumerate(blob[:-1].split(b"\n")):
            if len(record) > row_bytes:
                raise ValueError("record too wide")
            raw[stage, j, :len(record)] = np.frombuffer(record, np.uint8).astype(np.int16)+1
    return {name: ids, name+"_bytes": raw}


def row_monitor(stages, width, max_offset=3, *, row_bytes=0):
    """Infer slices and optionally bytewise sort and adjacent deduplication."""
    if stages < 1 or width < 1 or max_offset < 0 or row_bytes < 0:
        raise ValueError("invalid trace dimensions")
    g = Graph()
    op, c = g.op, g.const
    position = c(np.arange(width))
    offset = c(np.arange(max_offset+1)[:, None])
    indices = op("add", position, offset)
    bases = c((np.arange(stages)*width)[:, None, None])

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    def order_rules(name, before, after, lengths, sizes):
        raw = g.state(name+"_bytes", np.zeros((stages, width, row_bytes), np.int16))
        g.outputs[name+"_bytes"] = raw
        prev = c(np.maximum(0, np.arange(width)-1))
        # The highest weight among unequal bytes selects the first difference.
        delta = op("sub", raw, op("take", raw, prev, axis=1))
        weights = c(np.arange(row_bytes, 0, -1))
        priority = op("mul", weights, op("abs", op("sign", delta)))
        highest = op("max", priority, axis=2, keepdims=True)
        direction = op("sum", op("mul", equal(weights, highest), op("sign", delta)), axis=2)
        direction = op("mul", direction, op("sign", after))

        # Equal lengths plus equal frequencies for every source ID rule out
        # sorted outputs that silently lost, substituted or duplicated rows.
        def frequency(rows):
            matches = equal(op("expand", before, axis=2), op("expand", rows, axis=1))
            return op("sum", matches, axis=2)

        same = equal(frequency(before), frequency(after))
        changed = op("max", op("sub", c(1), same), axis=1, keepdims=True)
        permutation = op("mul", equal(lengths, sizes), equal(changed, c(0)))
        ordered = []
        for sign in (-1, 1):
            bad = op("max", op("mul", c(sign), direction), axis=1, keepdims=True)
            ordered.append(op("mul", permutation, equal(bad, c(0))))

        # Rank each run by counting the preceding changes, including its start.
        neighbor = op("mul", op("sign", position), op("take", before, prev, axis=1))
        starts = op("mul", op("sign", before), op("sub", c(1), equal(before, neighbor)))
        rank = op("matmul", starts, c(np.triu(np.ones((width, width), np.int64))))
        locations = equal(op("expand", rank, axis=2), c(np.arange(1, width+1)))
        heads = op("expand", op("mul", starts, before), axis=2)
        compact = op("sum", op("mul", locations, heads), axis=1)
        wrong = op("max", op("abs", op("sub", compact, after)), axis=1, keepdims=True)
        return op("concat", *ordered, equal(wrong, c(0)), axis=1)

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
        candidates = op("concat", *matches, axis=1)
        if row_bytes:
            extra = order_rules(name, before, after, lengths, sizes)
            candidates = op("concat", candidates, extra, axis=1)
            # Only slice rules require a constant drop across traces.
            drop = op("concat", op("mul", drop, c(np.ones((1, 2*(max_offset+1)), np.int64))),
                      c(np.zeros((stages, 3), np.int64)), axis=1)
        return drop, op("mul", op("sign", sizes), candidates)

    a, first = fit("first")
    b, second = fit("second")
    d, current = fit("current")
    rules = op("mul", equal(a, b), op("mul", first, second))
    unique = equal(op("sum", rules, axis=1, keepdims=True), c(1))
    compatible = op("mul", equal(a, d), op("mul", rules, current))
    agrees = op("max", compatible, axis=1, keepdims=True)
    failed = op("sub", c(1), op("mul", unique, agrees))
    g.observers.update(rules=rules, failed=failed, retry=op("max", failed, axis=0))
    return g
