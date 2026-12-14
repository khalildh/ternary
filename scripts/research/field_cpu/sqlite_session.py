"""Learn persistent state across separate calls to a temporary SQLite database."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

from tfs.hidden_filter import infer
from tfs.session_policy import compile_policy, interface, run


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


def audit_reader(model, actions, prepare, invoke):
    """Score the frozen model from each fixture state without returning labels to it."""
    transitions, readings = interface(model, actions, bytes([5]))
    signatures = [(int(row[0]), *(int(readings[j, 0]) for j in destinations))
                  for row, destinations in zip(readings, transitions)]
    groups = {}
    matched = correct = 0
    for committed in range(4):
        for pending in [None, *range(4)]:
            def signature(prefix):
                values = []
                for suffix in [(), *((slot,) for slot in actions)]:
                    prepare(committed, pending)
                    for slot in prefix+suffix:
                        invoke(slot)
                    values.append(invoke(5))
                return tuple(values)

            key = signature(())
            groups.setdefault(key, []).append([committed, pending])
            if signatures.count(key) == 1:
                matched += 1
                for j, destination in enumerate(transitions[signatures.index(key)]):
                    correct += int(signature((actions[j],)) == signatures[destination])
    return dict(matched=matched, transitions_correct=correct,
                merged=[group for group in groups.values() if len(group) > 1])


def evaluate(seed=1287, *, partial=False, reader_only=False):
    partial = partial or reader_only
    rng = random.Random(seed)
    operations = list(range(4))
    rng.shuffle(operations)
    with database() as (writer, reader):
        def reset():
            writer.rollback()
            writer.execute("UPDATE counter SET value=0")
            writer.commit()

        def invoke(slot):
            if reader_only and slot not in (0, 1, 2, 3, 5):
                raise AssertionError("hidden sensor accessed")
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
        if reader_only:
            sensors = bytes([5])
        checks = [bytes(rng.choices(actions+sensors, k=12)) for _ in range(16)]
        suffixes = [bytes([action, 5]) for action in actions] if reader_only else []
        model = infer(actions+sensors, probe, checks, limit=32, width=16, suffixes=suffixes)

        def desired(target):
            return [target] if reader_only else [target, target, 0]

        if partial:
            from tfs.belief_session import Planner, compile_belief
            visible = bytes([5])
            planner = Planner(compile_belief(model, actions, sensors, visible, stable_goal=reader_only))
            policy = compile_policy(model, actions, visible)
            scenarios = ("strict", "partial", "partial_rollback", "dropped", "robust")
        else:
            policy = compile_policy(model, actions, sensors)
            scenarios = ("clean", "replay", "rollback")

        def prepare(committed, pending):
            reset()
            writer.execute("UPDATE counter SET value=?", (committed,))
            writer.commit()
            if pending is not None:
                writer.execute("UPDATE counter SET value=?", (pending,))

        results = {}
        plans = {}
        for fault in scenarios:
            correct = injected = longest = calls = completed = 0
            for committed in range(4):
                for pending in [None, *range(4)]:
                    for target in range(4):
                        prepare(committed, pending)
                        changed = False
                        def live(slot):
                            nonlocal changed
                            if fault in ("dropped", "robust") and slot < 4 and not changed:
                                changed = True
                                return 10
                            result = invoke(slot)
                            if (fault in ("replay", "rollback", "partial_rollback") and not changed
                                    and writer.in_transaction and slot < 4):
                                writer.rollback()
                                changed = True
                            return result

                        key = (committed, pending, target)
                        if fault == "strict":
                            status, history = run(policy, live, [target])
                        elif partial:
                            status, history = planner.run(live, desired(target), allow_drop=fault == "robust")
                        elif fault == "replay":
                            history = plans[key]
                            for slot, _ in history:
                                live(slot)
                            status = "done"
                        else:
                            status, history = run(policy, live, [target, target, 0])
                            if fault == "clean":
                                plans[key] = history
                        completed += int(status == "done")
                        injected += int(changed)
                        longest = max(longest, len(history))
                        calls += len(history)
                        correct += int(status == "done" and not writer.in_transaction and
                                       reader.execute("SELECT value FROM counter").fetchone()[0] == target)
            results[fault] = dict(tasks=80, correct=correct, injected=injected, longest=longest, actions=calls)
            if partial:
                results[fault]["reported_done"] = completed
        if partial:
            coverage = dict(tasks=0, correct=0, reported_done=0, longest=0)
            for committed in range(4):
                for pending in [None, *range(4)]:
                    for target in range(4):
                        prepare(committed, pending)
                        goal = desired(target)
                        status, clean = planner.run(invoke, goal, allow_drop=True)
                        if status != "done":
                            raise ValueError("clean plan failed")
                        for position in range(len(clean)):
                            prepare(committed, pending)
                            count = 0
                            def drop(slot):
                                nonlocal count
                                if slot < 4:
                                    count += 1
                                    if count == position+1:
                                        return 10
                                return invoke(slot)

                            status, history = planner.run(drop, goal, allow_drop=True)
                            if count <= position:
                                raise ValueError("did not reach selected drop")
                            coverage["tasks"] += 1
                            coverage["reported_done"] += int(status == "done")
                            coverage["longest"] = max(coverage["longest"], len(history))
                            coverage["correct"] += int(status == "done" and not writer.in_transaction and
                                                       reader.execute("SELECT value FROM counter").fetchone()[0] == target)
            results["all_drop_positions"] = coverage
        report = dict(seed=seed, model=model.meta, results=results)
        if reader_only:
            report["audit"] = audit_reader(model, actions, prepare, invoke)
        return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1287)
    parser.add_argument("--partial", action="store_true", help="expose only the reader at execution time")
    parser.add_argument("--reader-only", action="store_true", help="hide writer sensors even during training")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
