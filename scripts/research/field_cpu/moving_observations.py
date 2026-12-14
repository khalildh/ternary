"""Compare write inference with a separate SQLite writer between scalar reads."""
from collections import Counter
from contextlib import closing, contextmanager
import json
import multiprocessing
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

from .write_outcomes import (START, GOAL, apply, calibrate, compile_outcomes,
                             create, discover, drive, sense)


def _writer(path, pipe):
    with closing(pipe), closing(sqlite3.connect(path)) as db:
        while True:
            update = pipe.recv()
            if update is None:
                break
            with db:
                db.execute("UPDATE stock SET peer=peer+?, auxiliary=auxiliary+?", update)
            pipe.send(True)


@contextmanager
def database():
    with TemporaryDirectory() as root:
        path = Path(root) / "stock.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            create(db, START)
            db.execute("ALTER TABLE stock ADD COLUMN auxiliary INTEGER DEFAULT 0")
            context = multiprocessing.get_context("spawn")
            host, child = context.Pipe()
            worker = context.Process(target=_writer, args=(path, child))
            worker.start()
            child.close()

            def increment(first=1, second=0):
                host.send((first, second))
                if not host.poll(5) or not host.recv():
                    raise RuntimeError("peer did not commit")

            try:
                yield db, increment
            finally:
                if worker.is_alive():
                    host.send(None)
                host.close()
                worker.join(5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()


def trial(db, increment, graph, tools, program, sensors, schedule):
    counts = Counter()
    trace = []
    attempt = -1
    reading = 0

    def write(slot):
        nonlocal attempt, reading
        attempt += 1
        reading = 0
        counts["attempts"] += 1
        if schedule[attempt][0]:
            apply(db, tools[slot])
            trace.append(slot)
            counts["applied"] += 1

    def read(index):
        nonlocal reading
        move, lose = schedule[attempt][1][reading]
        reading += 1
        if move:
            increment()
            counts["peer"] += 1
        counts["reads"] += 1
        if lose:
            counts["missing"] += 1
            return None
        return sense(db, sensors[index])

    status = drive(graph, write, read)
    counts[status] += 1
    actual = db.execute("SELECT a,b,c,peer FROM stock").fetchone()
    assert actual[3] == counts["peer"]
    if trace != program[:len(trace)]:
        counts["off_plan"] += 1
    if status == "done" and (actual[:3] != GOAL or trace != program):
        counts["false_done"] += 1
    return counts


def evaluate(seed=575, trials=16, budget=128):
    rng = random.Random(seed)
    tools = [(-1, 1, 0), (1, -1, 0), (0, -1, 1), (0, 1, -1)]
    outcomes = [(False, None), (True, None), (False, "other"), (True, "other")]
    rows = {}
    with database() as (db, increment):
        for mode, rate in (("quiet", 0), ("intermittent", 0.5), ("continuous", 1)):
            totals = {"fixed": Counter(), "moving": Counter()}
            for _ in range(trials):
                rng.shuffle(tools)
                sensors = rng.sample(range(3), 3)
                program = [row[0] for row in discover(tools, START, GOAL)]
                samples = calibrate(tools, sensors, outcomes)
                # Align the random draws by write attempt and read within it.
                schedule = [(rng.random() >= 0.3, [(rng.random() < rate, rng.random() < 0.25)
                                                   for _ in range(budget)]) for _ in range(budget)]
                for policy in totals:
                    with db:
                        db.execute("UPDATE stock SET a=?,b=?,c=?,peer=0", START)
                    initial = [sense(db, i) for i in sensors]
                    graph = compile_outcomes(program, samples, [0, 1, 0, 1], initial,
                                             budget=budget, peer_sample=(
                                                 samples[0][2] if policy == "moving" else None))
                    totals[policy].update(trial(db, increment, graph, tools, program,
                                                sensors, schedule))
            rows[mode] = totals
    return dict(seed=seed, trials=trials, budget=budget, results=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
