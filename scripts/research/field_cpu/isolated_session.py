"""Isolate online exploration and publish a single verified fixture edit."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

from tfs.online_session import Online, compile_online
from .sqlite_session import act, database


def value(connection):
    rows = connection.execute("SELECT value FROM main.counter LIMIT 2").fetchall()
    if len(rows) != 1 or type(rows[0][0]) is not int or not 0 <= rows[0][0] <= 3:
        raise ValueError("expected one bounded counter")
    return rows[0][0]


def isolated(path, agent, slots, target, budget=128):
    """Trusted WAL fixture only. No planner callbacks receive the source connection."""
    slots = tuple(slots)
    if (type(target) is not int or not 0 <= target <= 3
            or any(type(slot) is not int for slot in slots) or sorted(slots) != list(range(4))):
        raise ValueError("invalid target or tool assignment")
    uri = Path(path).resolve().as_uri()+"?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=0)) as source:
        if source.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            raise ValueError("expected WAL mode")
        # Hold the original read snapshot through the write upgrade. SQLite
        # rejects a stale upgrade even when a competing edit restored the value.
        source.execute("BEGIN")
        schema = source.execute("SELECT sql FROM sqlite_schema WHERE name='counter' AND type='table'").fetchone()
        if schema != ("CREATE TABLE counter(value INTEGER NOT NULL)",):
            raise ValueError("unexpected fixture schema")
        if source.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger'").fetchone():
            raise ValueError("triggers outside fixture contract")
        before = value(source)
        if before == target:
            return "unchanged", 0
        with TemporaryDirectory() as root:
            clone = Path(root) / "clone.sqlite"
            with closing(sqlite3.connect(clone)) as writer, closing(sqlite3.connect(clone)) as reader:
                source.backup(writer)
                status, history = agent.run(lambda: value(reader), lambda i: act(writer, slots[i]),
                                            target, budget=budget)
                calls = len(history)
                if status != "done":
                    return status, calls
                after = value(reader)
                if writer.in_transaction or after != target:
                    return "unverified", calls
        try:
            changed = source.execute("UPDATE main.counter SET value=? WHERE value=?", (after, before))
            if changed.rowcount != 1 or value(source) != after:
                return "unverified", calls
            source.commit()
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY:
                return "conflict", calls
            raise
        return "applied", calls


def evaluate(seed=519):
    rng = random.Random(seed)
    agent = Online(compile_online(4, 4), seed)
    slots = list(range(4))
    outcomes = Counter()
    total = 0
    with database() as (writer, reader):
        path = writer.execute("PRAGMA database_list").fetchone()[2]
        writer.execute("CREATE TABLE unrelated(note TEXT)")
        writer.execute("INSERT INTO unrelated VALUES ('preserve')")
        writer.commit()
        for i in range(120):
            if i % 40 == 0:
                rng.shuffle(slots)
            start = value(reader)
            target = rng.choice([v for v in range(4) if v != start])
            revision = reader.execute("PRAGMA data_version").fetchone()
            status, calls = isolated(path, agent, slots, target, budget=2 if i % 6 == 0 else 128)
            wrote = revision != reader.execute("PRAGMA data_version").fetchone()
            if wrote != (status == "applied"):
                raise AssertionError("unexpected source commit")
            total += calls
            outcomes[status] += 1
            if value(reader) != (target if status == "applied" else start):
                raise AssertionError("counter mismatch")
            if reader.execute("SELECT note FROM unrelated").fetchall() != [("preserve",)]:
                raise AssertionError("unrelated edit")
    return dict(seed=seed, trials=120, clone_actions=total, outcomes=dict(outcomes))


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
