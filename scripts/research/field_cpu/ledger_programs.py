"""Run learned transfers in disposable SQLite ledgers with ambiguous writes."""
from collections import Counter
from contextlib import closing
import json
import random
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from tfs.ledger_program import controller, plan


def create(db, start):
    db.execute("CREATE TABLE initial(a INTEGER,b INTEGER,c INTEGER)")
    db.execute("INSERT INTO initial VALUES (?,?,?)", start)
    db.execute("""CREATE TABLE events(seq INTEGER PRIMARY KEY, job INTEGER, step INTEGER,
                  slot INTEGER, a INTEGER, b INTEGER, c INTEGER, UNIQUE(job,step))""")
    db.execute("""CREATE VIEW balance AS
                  SELECT sum(a),sum(b),sum(c) FROM
                  (SELECT * FROM initial UNION ALL SELECT a,b,c FROM events)""")
    db.commit()


def balance(db):
    return db.execute("SELECT * FROM balance").fetchone()


def append(db, tools, seq, job, slot, expected=None):
    """Serialize precondition checks and event insertion under SQLite's write lock."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        delta = tools[slot]
        if expected is not None and tuple(expected) != delta:
            return False
        if db.execute("SELECT count(*) FROM events").fetchone()[0] != seq:
            return False
        if any(not 0 <= v+d <= 255 for v, d in zip(balance(db), delta)):
            return False
        db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)", (seq, job, seq, slot, *delta))
        return True


def discover(tools, start, goal):
    observations = []
    for slot in range(len(tools)):
        pairs = []
        for seed in [(3, 4, 5), (7, 6, 2)]:
            with closing(sqlite3.connect(":memory:")) as db:
                create(db, seed)
                before = balance(db)
                if not append(db, tools, 0, 1, slot):
                    raise ValueError("probe failed")
                pairs.append((before, balance(db)))
        observations.append(pairs)
    return plan(start, goal, observations)


def drive(graph, db, tools, fault=lambda kind, seq: None):
    state = graph.fresh()
    counts = Counter()
    while True:
        state, obs = graph(state)
        for key in ("done", "conflict", "exhausted"):
            if obs[key].item():
                return key, counts
        seq = obs["index"].item()
        if obs["read"].item():
            counts["reads"] += 1
            if fault("read", seq) == "missing":
                counts["missing"] += 1
                continue
            row = db.execute("SELECT job,step,slot,a,b,c FROM events WHERE seq=?", (seq,)).fetchone()
            state["available"][:] = 1
            state["present"][:] = int(row is not None)
            # An empty program only checks for an unexpected tail.
            if row is not None and state["record"].size != 3:
                state["record"][:] = row
        elif obs["write"].item():
            counts["attempts"] += 1
            mode = fault("write", seq)
            if mode == "drop":
                counts["dropped"] += 1
                continue
            job, _, slot, *delta = obs["expected"].tolist()
            # No write acknowledgement is delivered, even on success.
            if append(db, tools, seq, job, slot, delta):
                counts["commits"] += 1
                if mode == "crash":
                    return "crash", counts


def evaluate(seed=573, trials=32):
    rng = random.Random(seed)
    tools = [(-1, 1, 0), (1, -1, 0), (0, -1, 1), (0, 1, -1)]
    totals = Counter()
    start, goal = (6, 0, 0), (0, 0, 6)
    with TemporaryDirectory() as root:
        for job in range(1, trials+1):
            rng.shuffle(tools)
            program = discover(tools, start, goal)
            graph = controller(job, program, budget=96)
            path = Path(root) / f"{job}.db"
            crash_at = rng.randrange(len(program))

            def fault(kind, seq):
                if kind == "read":
                    return "missing" if rng.random() < 0.25 else None
                if rng.random() < 0.25:
                    return "drop"
                return "crash" if seq == crash_at else None

            with closing(sqlite3.connect(path)) as db:
                create(db, start)
                outcome, counts = drive(graph, db, tools, fault)
                totals.update(counts)
                if outcome != "crash":
                    raise AssertionError(outcome)
            with closing(sqlite3.connect(path)) as db:
                outcome, counts = drive(graph, db, tools, fault)
                totals.update(counts)
                actual = db.execute("SELECT slot,a,b,c FROM events ORDER BY seq").fetchall()
                if outcome != "done" or actual != program or balance(db) != goal:
                    raise AssertionError("failed recovery")
                totals["verified"] += 1
    return dict(seed=seed, trials=trials, **totals)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
