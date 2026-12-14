"""Learn a three-filter pipeline, then check every stage on variable-size files."""
from itertools import permutations
import json
import random

from .manual_tools import execute
from .tool_drift import Agent

COMMANDS = (("/usr/bin/sort",), ("/usr/bin/uniq",), ("/usr/bin/tail", "-n", "+2"))
EXAMPLES = ((b"d\na\ne\nb\nd\nc\na\n", b"b\nc\nd\ne\n"),
            (b"z\nu\np\nv\nt\nw\np\nz\nu\n", b"t\nu\nv\nw\nz\n"))


def evaluate(seed=430, trials=5):
    rng = random.Random(seed)
    counts = dict(correct=0, wrong=0, abstained=0, retries=0)
    for layout in permutations(COMMANDS):
        agent = Agent("ordered", examples=EXAMPLES)
        def invoke(slot, data):
            return execute(layout[slot], data)

        for _ in range(trials):
            rows = rng.choices([b"", b"a", b"a\x00", b"\xff", b"ab", b"\r", b"01", b"1"],
                               k=rng.randint(14, 45))
            expected = b"".join(row+b"\n" for row in sorted(set(rows))[1:])
            result = agent.answer(invoke, b"".join(row+b"\n" for row in rows))
            counts["correct"] += int(result == expected)
            counts["wrong"] += int(result is not None and result != expected)
        counts["abstained"] += agent.counts["abstained"]
        counts["retries"] += agent.counts["retries"]
    return dict(seed=seed, layouts=6, trials_per_layout=trials, **counts)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
