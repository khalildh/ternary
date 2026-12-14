"""Learn persistent state across separate calls to a temporary SQLite database."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

from tfs.hidden_filter import infer
from tfs.session_policy import compile_policy, run


@contextmanager
def database():
    with TemporaryDirectory() as root:
        path = Path(root) / "work.sqlite"
        with closing(sqlite3.connect(path)) as writer, closing(sqlite3.connect(path)) as reader:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("CREATE TABLE counter(value INTEGER NOT NULL)")
            writer.execute("INSERT INTO counter VALUES (0)")
            writer.commit()
            yield writer, reader


def evaluate(seed=1287):
    rng = random.Random(seed)
    operations = list(range(4))
    rng.shuffle(operations)
    with database() as (writer, reader):
        def reset():
            writer.rollback()
            writer.execute("UPDATE counter SET value=0")
            writer.commit()

        def invoke(slot):
            if slot < 4:
                action = operations[slot]
                if action == 0:
                    writer.execute("UPDATE counter SET value=min(3,value+1)")
                elif action == 1:
                    writer.execute("UPDATE counter SET value=max(0,value-1)")
                elif action == 2:
                    writer.commit()
                else:
                    writer.rollback()
                return 10
            if slot == 6:
                return int(writer.in_transaction)
            return (writer if slot == 4 else reader).execute("SELECT value FROM counter").fetchone()[0]

        def probe(sequence):
            reset()
            return bytes(map(invoke, sequence))

        actions, sensors = bytes(range(4)), bytes(range(4, 7))
        checks = [bytes(rng.choices(range(7), k=12)) for _ in range(16)]
        model = infer(actions+sensors, probe, checks, limit=32, width=16)
        policy = compile_policy(model, actions, sensors)
        results = {}
        plans = {}
        for fault in ("clean", "replay", "rollback"):
            correct = injected = longest = calls = 0
            for committed in range(4):
                for pending in [None, *range(4)]:
                    for target in range(4):
                        reset()
                        writer.execute("UPDATE counter SET value=?", (committed,))
                        writer.commit()
                        if pending is not None:
                            writer.execute("UPDATE counter SET value=?", (pending,))
                        changed = False
                        def live(slot):
                            nonlocal changed
                            result = invoke(slot)
                            if fault != "clean" and not changed and writer.in_transaction and slot < 4:
                                writer.rollback()
                                changed = True
                            return result

                        key = (committed, pending, target)
                        if fault == "replay":
                            history = plans[key]
                            for slot, _ in history:
                                live(slot)
                            status = "done"
                        else:
                            status, history = run(policy, live, [target, target, 0])
                            if fault == "clean":
                                plans[key] = history
                        injected += int(changed)
                        longest = max(longest, len(history))
                        calls += len(history)
                        correct += int(status == "done" and not writer.in_transaction and
                                       reader.execute("SELECT value FROM counter").fetchone()[0] == target)
            results[fault] = dict(tasks=80, correct=correct, injected=injected, longest=longest, actions=calls)
        return dict(seed=seed, model=model.meta, results=results)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
