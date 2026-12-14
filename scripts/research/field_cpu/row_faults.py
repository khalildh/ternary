"""Compare boundary checks with learned row rules using real stdin filters."""
import json
import random

from .manual_tools import execute
from .tool_drift import Agent, COMMANDS


def evaluate(seed=869, trials=4):
    rng = random.Random(seed)
    report = {}
    for fault in ("duplicates", "transient", "persistent"):
        files = []
        for _ in range(trials):
            size = rng.randint(12, 36)
            values = rng.sample(range(100000), size)
            if fault == "duplicates":
                values = [values[0]]*size
            files.append([f"{v:05d}\n".encode() for v in values])
        scores = {}
        for policy in ("monitor_only", "rows"):
            agent = Agent(policy)
            correct = wrong = 0
            for rows in files:
                injections = 0
                def invoke(slot, data):
                    nonlocal injections
                    out = execute(COMMANDS[slot], data)
                    # Only payloads, never the short discovery fixtures. Damage
                    # the first stage of a run while preserving both endpoints.
                    if (fault != "duplicates" and data == b"".join(rows)
                            and (not injections or fault == "persistent")):
                        records = out.splitlines(keepends=True)
                        records[len(records)//2] = b"broken\n"
                        out = b"".join(records)
                        injections += 1
                    return out

                result = agent.answer(invoke, b"".join(rows))
                correct += int(result == b"".join(rows[2:-1]))
                wrong += int(result is not None and result != b"".join(rows[2:-1]))
            scores[policy] = dict(correct=correct, wrong=wrong, retries=agent.counts["retries"],
                                  abstained=agent.counts["abstained"])
        report[fault] = scores
    return dict(seed=seed, trials_per_case=trials, cases=report)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
