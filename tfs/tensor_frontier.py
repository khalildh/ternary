"""Recurrent breadth-first synthesis over vectors of exact output bytes."""
import numpy as np

from .tensor_recurrence import Graph


def compile_search(actions, capacity, width):
    """One tick accepts one observation or traces one predecessor.

    The FIFO order is also the order of insertion into the state table.
    Every state is expanded once, in action ID order. There is no depth port.
    """
    if any(type(x) is not int or x < 1 for x in (actions, capacity, width)):
        raise ValueError("invalid search dimensions")
    g = Graph()
    g.meta.update(actions=actions, capacity=capacity, width=width)
    op, c = g.op, g.const
    one, zero = c(1), c(0)
    slots = c(np.arange(capacity))

    def port(name, shape=(1,), fill=0, dtype=np.int64):
        wire = g.state(name, np.full(shape, fill, dtype))
        g.outputs[name] = wire
        return wire

    def inv(x):
        return op("sub", one, x)

    def equal(x, y):
        return inv(op("sign", op("abs", op("sub", x, y))))

    def different(x, y):
        return op("max", inv(equal(x, y)), axis=-1)

    table = port("table", (capacity, width), dtype=np.int16)
    goal = port("goal", (width,), dtype=np.int16)
    result = port("result", (width,), dtype=np.int16)
    valid = port("valid")
    count = port("count", fill=1)
    cursor = port("cursor")
    parent = port("parent", (capacity,))
    labels = port("labels", (capacity,), -1)
    trace = port("trace")
    found = port("found")
    program = port("program", (capacity,), -1)
    length = port("length")
    initial = op("take", table, c([0]))
    solved = op("maximum", found, inv(different(initial, goal)))
    exhausted = equal(cursor, op("mul", count, c(actions)))
    active = inv(op("maximum", solved, exhausted))
    row = op("div", cursor, c(actions))
    action = op("sub", cursor, op("mul", row, c(actions)))
    safe_row = op("where", active, row, zero)
    occupied = op("maximum", zero, op("sign", op("sub", count, slots)))
    duplicate = op("max", op("mul", occupied, inv(different(table, result))), axis=0)
    novel = op("mul", op("mul", active, valid), inv(duplicate))
    full = op("mul", novel, equal(count, c(capacity)))
    insert = op("mul", novel, inv(full))
    write = op("mul", insert, equal(slots, count))
    hit = op("mul", insert, inv(different(result, goal)))
    g.outputs.update(
        valid=op("mul", valid, full), count=op("add", count, insert),
        cursor=op("add", cursor, op("mul", op("mul", active, valid), inv(full))),
        table=op("where", op("expand", write, axis=1), result, table),
        parent=op("where", write, safe_row, parent),
        labels=op("where", write, action, labels),
        found=op("maximum", solved, hit))
    # Recover the program backwards without host access to predecessor links.
    unwind = op("mul", solved, op("sign", trace))
    previous = op("take", parent, trace)
    label = op("take", labels, trace)
    g.outputs.update(
        trace=op("where", hit, count, op("where", unwind, previous, trace)),
        length=op("add", length, unwind),
        program=op("where", op("mul", unwind, equal(slots, length)), label, program))
    g.observers.update(
        action=op("where", op("mul", active, inv(valid)), action, c(-1)),
        request=op("take", table, safe_row),
        full=full, unreachable=op("mul", inv(solved), exhausted),
        done=op("mul", solved, inv(op("sign", trace))))
    return g


def encode(values, width):
    # Bytes occupy 1..256. A separator after each file preserves empty files.
    values = tuple(values)
    if not values or any(not isinstance(v, bytes) for v in values):
        raise ValueError("expected a nonempty tuple of byte strings")
    if sum(len(v)+1 for v in values) > width:
        raise OverflowError("observation too wide")
    out = np.zeros(width, np.int16)
    offset = 0
    for value in values:
        end = offset+len(value)
        out[offset:end] = np.frombuffer(value, np.uint8).astype(np.int16)+1
        out[end] = 257
        offset = end+1
    return out


def decode(row):
    start = 0
    for end in np.flatnonzero(row == 257):
        yield (row[start:end]-1).astype(np.uint8).tobytes()
        start = end+1


def grow(graph, state, capacity):
    """Copy the live queue and unconsumed observation to a larger graph."""
    if capacity <= graph.meta["capacity"]:
        raise ValueError("expected a larger capacity")
    larger = compile_search(graph.meta["actions"], capacity, graph.meta["width"])
    expanded = larger.fresh()
    for name, value in state.items():
        expanded[name][:len(value)] = value
    return larger, expanded


def solve(inputs, outputs, tools, invoke, *, width=1024, initial=16, limit=4096):
    """The host marshals bytes and resizes storage. Graph ticks control search."""
    if len(inputs) != len(outputs) or not 1 <= initial <= limit:
        raise ValueError("invalid task or capacity")
    graph = compile_search(len(tools), initial, width)
    state = graph.fresh()
    state["table"][0] = encode(inputs, width)
    state["goal"] = encode(outputs, width)
    probes = 0
    while True:
        updated, obs = graph(state)
        if obs["full"].item():
            capacity = graph.meta["capacity"]
            if capacity == limit:
                status = "capacity"
                break
            graph, state = grow(graph, state, min(capacity*2, limit))
            continue
        state = updated
        if obs["done"].item():
            status = "solved"
            break
        if obs["unreachable"].item():
            status = "unreachable"
            break
        if obs["action"].item() >= 0:
            tool = tools[obs["action"].item()]
            probes += 1
            values = tuple(invoke(tool, x) for x in decode(obs["request"][0]))
            try:
                state["result"] = encode(values, width)
            except OverflowError:
                status = "width"
                break
            state["valid"] = np.ones(1, np.int64)
    return dict(status=status, probes=probes, states=state["count"].item(),
                capacity=graph.meta["capacity"], ids=state["program"][:state["length"].item()][::-1].tolist())


def solve_compiled(graph, domain):
    """Tick a compiled search to its terminal status and decode its trace."""
    state = graph.fresh()
    while True:
        state, obs = graph(state)
        if obs["full"].item():
            raise ValueError(f"{domain} search capacity exhausted")
        if obs["unreachable"].item():
            raise ValueError(f"no matching {domain} program")
        if obs["done"].item():
            return state["program"][:state["length"].item()][::-1].tolist()
