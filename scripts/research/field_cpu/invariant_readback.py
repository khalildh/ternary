"""Verify unacknowledged SQLite transfers during large independent peer changes."""
from collections import Counter
import json
import random

from tfs.invariant_readback import compile_readback
from .moving_observations import database
from .write_outcomes import START, GOAL, apply, discover, drive


def snapshot(db, order):
    row = db.execute("""SELECT a+peer, b+auxiliary, c+peer+auxiliary,
                        a+2*b+3*c+peer-auxiliary FROM stock""").fetchone()
    return tuple(row[i] for i in order)


def evaluate(seed=576, trials=24):
    rng = random.Random(seed)
    totals = Counter()
    tools = [(-1, 1, 0), (1, -1, 0), (0, -1, 1), (0, 1, -1)]
    with database() as (db, increment):
        for _ in range(trials):
            rng.shuffle(tools)
            order = rng.sample(range(4), 4)
            program = [step[0] for step in discover(tools, START, GOAL)]

            def observe():
                return snapshot(db, order)

            def reset(stock):
                with db:
                    db.execute("UPDATE stock SET a=?,b=?,c=?,peer=0,auxiliary=0", stock)

            reset((4, 4, 4))
            idle = [observe()]
            for update in ((2, 1), (-1, 3), (1, -2)):
                increment(*update)
                idle.append(observe())
            # Control calibration includes an outside change identical to
            # the first planned action, starting at the last passive state.
            apply(db, tools[program[0]])
            contaminated = idle+[observe()]
            samples = []
            for tool in tools:
                examples = []
                for _ in range(3):
                    reset((4, 4, 4))
                    before = observe()
                    apply(db, tool)
                    increment(rng.randint(-6, 6), rng.randint(-6, 6))
                    examples.append((before, observe()))
                samples.append(examples)

            reset(START)
            graph = compile_readback(program, idle, samples, observe(), budget=128)
            trace = []

            def write(slot):
                totals["attempts"] += 1
                if rng.random() >= 0.3:
                    apply(db, tools[slot])
                    trace.append(slot)
                    totals["applied"] += 1

            def read(_):
                totals["reads"] += 1
                for _ in range(rng.randint(1, 5)):
                    increment(rng.randint(-10000, 10000), rng.randint(-10000, 10000))
                    totals["peer_commits"] += 1
                if rng.random() < 0.25:
                    totals["missing"] += 1
                    return None
                return observe()

            status = drive(graph, write, read)
            totals[status] += 1
            actual = db.execute("SELECT a,b,c FROM stock").fetchone()
            if status != "done" or actual != GOAL or trace != program:
                raise AssertionError("incorrect execution")

            # A peer that can duplicate a planned effect defeats attribution.
            reset(START)
            blocked = compile_readback(program, contaminated, samples, observe(), budget=128)
            if drive(blocked, None, None) != "ambiguous":
                raise AssertionError("expected preflight refusal")
            totals["blocked_controls"] += 1
    return dict(seed=seed, trials=trials, **totals)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
