"""Active discovery and feedback planning over anonymous binary observations.

A tick consumes the last probe result or a live execution report. Only the
compiled integer graph selects experiments, fits rules and chooses actions.
"""
import numpy as np

from .goal_planner import Graph, lower


def compile_agent(bits, actions, attempts=3, *, word_bins=0):
    if not 1 <= bits <= 8 or not 1 <= actions <= 64 or not 1 <= attempts <= 100:
        raise ValueError("invalid discovery dimensions")
    g = Graph()
    op, c = g.op, g.const
    n, m = 1 << bits, actions
    powers = 1 << np.arange(bits)
    facts = c((np.arange(n)[:, None] & powers) != 0)
    facts = op("cast", facts, dtype="int64")
    zero, one = c(0), c(1)

    def port(name, shape=(1,), default=0):
        wire = g.state(name, np.full(shape, default, np.int64))
        g.outputs[name] = wire
        return wire

    def inv(x):
        return op("sub", one, x)

    def eq(x, y):
        return inv(op("sign", op("abs", op("sub", x, y))))

    def column(x):
        return op("expand", x, axis=1)

    def minimum_index(score):
        # Strict tie breaking by ID.
        ids = c(np.arange(m))
        rank = op("add", op("mul", score, c(m)), ids)
        neg = op("sub", zero, rank)
        return op("sum", op("mul", eq(neg, op("max", neg, axis=0)), ids),
                  axis=0, keepdims=True)

    # First locate a successful seed for each action. Then isolate every
    # literal with a single-bit intervention around that seed.
    count = port("tried", (m,))
    anchor = port("anchor", (m,), -1)
    flips = port("flips", (m,))
    seed = port("seed_order", (n,))
    g.initial["seed_order"] = np.arange(n-1, -1, -1)
    found = inv(eq(anchor, c(-1)))
    done = op("where", found, eq(flips, c(bits)), eq(count, c(n)))
    probe = minimum_index(op("add", count, op("mul", done, c(n+bits+1))))
    ready = eq(op("sum", done, axis=0, keepdims=True), c(m))
    # Anchor may be -1 for an untrained action. That row is ignored.
    toggled = op("take", c(np.arange(n)[:, None] ^ np.r_[powers, 0]), anchor)
    flipped = op("sum", op("mul", toggled, eq(column(flips), c(np.arange(bits+1)))), axis=1)
    seeds = op("take", op("pack", seed, zero), count)
    before = op("take", op("where", found, flipped, seeds), probe)
    g.observers.update(probe=op("where", ready, c(-1), probe), before=before, ready=ready)

    feedback = port("feedback")  # 0 idle, 1 probe, 2 live
    result = port("result")      # -1 rejection, otherwise observed state
    g.outputs["feedback"] = c([0])
    success = inv(eq(result, c(-1)))
    ids = c(np.arange(m))
    update = op("mul", eq(ids, probe), op("mul", eq(feedback, one), inv(ready)))
    hit = op("mul", update, success)
    g.outputs["tried"] = op("add", count, op("mul", update, inv(found)))
    g.outputs["flips"] = op("add", flips, op("mul", update, found))
    g.outputs["anchor"] = op("where", op("mul", hit, inv(found)), before, anchor)
    x, y = op("take", facts, before), op("take", facts, result)
    # Track invariants and witnessed changes across successful observations.
    def accumulate(name, condition):
        old = port(name, (m, bits))
        g.outputs[name] = op("maximum", old, op("mul", column(hit), condition))
        return old

    yes = inv(accumulate("absent", inv(x)))
    no = inv(accumulate("present", x))
    add = accumulate("add", op("mul", inv(x), y))
    remove = accumulate("remove", op("mul", x, inv(y)))
    seen_zero = accumulate("zero_after", inv(y))
    seen_one = accumulate("one_after", y)
    conflict = op("max", op("maximum", op("mul", add, seen_zero),
                             op("mul", remove, seen_one)), axis=1)
    g.observers.update(require=yes, exclude=no, add=add, remove=remove, conflict=conflict)

    # Reconstruct all edges directly from learned tensors. Rejections in a
    # live episode lower priority among equivalent tools, then disable them.
    states = column(facts)
    violation = op("maximum", op("mul", yes, inv(states)), op("mul", no, states))
    valid = op("mul", inv(op("max", violation, axis=2)),
               op("mul", found, op("mul", done, inv(conflict))))
    nxt = op("maximum", add, op("mul", states, inv(remove)))
    successor = op("sum", op("mul", nxt, c(powers)), axis=2)
    # Identical full transition columns form a family of alternative tools.
    # Keep a bounded log-likelihood cost per hidden working-tool hypothesis.
    nominal = op("where", valid, successor, c(-1))
    costs = port("costs", (m,))
    misses = port("misses", (m,))
    valid = op("mul", valid, inv(eq(misses, c(attempts))))
    enabled = port("enabled", (m,), 1)
    edges = op("where", op("mul", valid, enabled), successor, c(-1))
    g.observers["edges"] = edges
    goals = None
    if word_bins:
        from . import instruction_memory
        goals = instruction_memory.lower(g, facts, bits, word_bins)
    action, active, current = lower(g, n, m, edges, penalties=costs, max_penalty=4, goals=goals)
    live = op("mul", eq(feedback, c(2)), op("mul", active, ready))
    bad = op("mul", live, inv(eq(result, g.observers["successor"])))
    chosen = op("take", nominal, action, axis=1)
    different = op("max", inv(eq(nominal, chosen)), axis=0)
    family = inv(different)
    # A rejection costs two bits (one in four transient failures). A
    # matching return shifts support to this tool. Cap odds at 16:1 so
    # switching contexts cannot permanently exclude a hypothesis.
    penalty = op("mul", c(2), eq(ids, action))
    updated = op("where", bad, op("add", costs, penalty), op("mul", c(4), inv(eq(ids, action))))
    offset = op("max", op("where", family, op("sub", zero, updated), c(-10)), axis=0)
    relative = op("add", updated, offset)
    bounded = op("sub", c(4), op("maximum", zero, op("sub", c(4), relative)))
    g.outputs["costs"] = op("where", op("mul", family, live), bounded, costs)
    # Learn transitions among successful hypotheses within each family.
    # Other families (e.g. a verifier) cannot overwrite the previous codec.
    previous = port("previous", (m,))
    counts = port("transitions", (m, m))
    prior = port("prior", (m,))
    matched = op("sub", live, bad)
    chosen_id = eq(ids, action)
    group_hit = op("mul", matched, family)
    source = op("mul", previous, group_hit)
    g.outputs["previous"] = op("where", group_hit, chosen_id, previous)
    totals = op("sum", counts, axis=1)
    halve = op("mul", source, eq(totals, c(8)))
    decayed = op("where", column(halve), op("div", counts, c(2)), counts)
    updated_counts = op("add", decayed, op("mul", column(source), chosen_id))
    g.outputs["transitions"] = updated_counts
    row = op("reshape", op("take", updated_counts, action), shape=[m])
    gap = op("sub", op("max", row, axis=0), row)
    preference = op("mul", c(2), op("sign", gap))
    g.outputs["prior"] = op("where", group_hit, preference, prior)
    g.outputs["misses"] = op("add", misses, op("mul", bad, eq(ids, action)))
    g.outputs["current"] = op("where", op("mul", live, success), result, current)
    g.observers["unexpected"] = bad
    g.meta.update(bits=bits, actions=m, attempts=attempts)
    return g


def report(graph, state, result, *, live=False):
    if not isinstance(result, (int, np.integer)) or not -1 <= result < 1 << graph.meta["bits"]:
        raise ValueError("invalid observation")
    return graph(dict(state, result=np.array([result], np.int64),
                      feedback=np.array([2 if live else 1], np.int64)))[0]
