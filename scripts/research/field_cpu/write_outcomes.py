"""Blind transfers on disposable SQLite counters without a receipt table."""
from collections import Counter
from contextlib import closing
import json
import random
import sqlite3

from tfs.write_outcomes import compile_outcomes
from .ledger_programs import discover

START = (6, 0, 0)
GOAL = (0, 0, 6)
SENSORS = ("a+b+c", "b+2*c+peer", "b+2*c-peer")


def create(db, start):
    db.execute("CREATE TABLE stock(a,b,c,peer)")
    db.execute("INSERT INTO stock VALUES (?,?,?,0)", start)
    db.commit()


def sense(db, sensor):
    return db.execute(f"SELECT {SENSORS[sensor]} FROM stock").fetchone()[0]


def apply(db, delta):
    with db:
        db.execute("UPDATE stock SET a=a+?,b=b+?,c=c+?", delta)


def change(db, delta, own, peer):
    if own:
        apply(db, delta)
    if peer == "other":
        with db:
            db.execute("UPDATE stock SET peer=peer+1")
    if peer == "same":
        apply(db, delta)


def calibrate(tools, sensors, outcomes):
    samples = []
    for tool in tools:
        examples = []
        for own, peer in outcomes:
            with closing(sqlite3.connect(":memory:")) as db:
                create(db, (5, 5, 5))
                before = [sense(db, i) for i in sensors]
                change(db, tool, own, peer)
                examples.append((before, [sense(db, i) for i in sensors]))
        samples.append(examples)
    return samples


def drive(graph, write, read):
    state = graph.fresh()
    while True:
        state, obs = graph(state)
        for status in ("done", "conflict", "ambiguous", "exhausted"):
            if obs[status].item():
                return status
        action, sensor = obs["action"].item(), obs["sensor"].item()
        if action >= 0:
            write(action)
        elif sensor >= 0:
            value = read(sensor)
            if value is not None:
                state["reply"][:] = value
                state["available"][:] = 1


def evaluate(seed=574, trials=32):
    rng = random.Random(seed)
    tools = [(-1, 1, 0), (1, -1, 0), (0, -1, 1), (0, 1, -1)]
    rows = {}
    for mode in ("independent", "same_effect", "blind"):
        counts = Counter()
        for _ in range(trials):
            rng.shuffle(tools)
            sensors = [0] if mode == "blind" else rng.sample(range(3), 3)
            program = [row[0] for row in discover(tools, START, GOAL)]
            outcomes = [(False, None), (True, None), (False, "other"), (True, "other")]
            if mode == "same_effect":
                outcomes.append((False, "same"))
            samples = calibrate(tools, sensors, outcomes)
            with closing(sqlite3.connect(":memory:")) as db:
                create(db, START)
                initial = [sense(db, i) for i in sensors]
                graph = compile_outcomes(program, samples, [int(x) for x, _ in outcomes],
                                         initial, budget=128)
                applied = []

                def write(slot):
                    counts["attempts"] += 1
                    own = rng.random() >= 0.3
                    peer = "other" if rng.random() < 0.5 else None
                    if mode == "same_effect":
                        peer = None if own else "same"
                    change(db, tools[slot], own, peer)
                    if own:
                        applied.append(slot)
                    counts["applied"] += int(own)
                    counts["peer"] += int(peer is not None)

                def read(index):
                    counts["reads"] += 1
                    if rng.random() < 0.25:
                        counts["missing"] += 1
                        return None
                    sensor = sensors[index]
                    if sensor == 0:
                        counts["uninformative"] += 1
                    return sense(db, sensor)

                status = drive(graph, write, read)
                counts[status] += 1
                if status == "done":
                    actual = db.execute("SELECT a,b,c FROM stock").fetchone()
                    if actual != GOAL or applied != program:
                        raise AssertionError("incorrect completion")
                elif len(applied) > 1:
                    raise AssertionError("unexpected partial progress")
        rows[mode] = dict(counts)
    return dict(seed=seed, trials=trials, results=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
