"""Learn opaque byte filters, then search pipelines without executing tool probes."""
import json
import random
import re

from tfs.byte_induction import apply, infer
from tfs.tensor_frontier import solve
from .manual_tools import execute

ALPHABET = b"Aab_1"
TOOLS = (("/usr/bin/tr", "A", "a"), ("/usr/bin/tr", "-d", "_"),
         ("/usr/bin/tr", "-s", "b"), ("/usr/bin/sed", "s/a/ab/g"),
         ("/usr/bin/sed", "s/ba/bA/g"))
CHECKS = (b"Aa_bba1", b"bbbaab_A", b"_1Aaabb_bba")
TASKS = ((b"A_a_bbb1", b"abab1"), (b"b_AbbaA", b"bababab"))


def evaluate(seed=410, trials=20):
    rng = random.Random(seed)
    tools = list(TOOLS)
    rng.shuffle(tools)
    unseen = [bytes(rng.choices(ALPHABET, k=rng.randrange(12, 50))) for _ in range(trials)]
    models, exact = [], []
    for tool in tools:
        model = infer(ALPHABET, lambda x: execute(tool, x), CHECKS)
        models.append(model)
        exact.append(sum(apply(model, data) == execute(tool, data) for data in unseen))
    inputs, outputs = zip(*TASKS)
    result = solve(inputs, outputs, models, apply, width=256, limit=1024)
    if result["status"] != "solved":
        raise ValueError(result["status"])

    def pipeline(data):
        for index in result["ids"]:
            data = execute(tools[index], data)
        return data

    def reference(data):
        return re.sub(b"b+", b"b", data.replace(b"A", b"a").replace(b"_", b"").replace(b"a", b"ab"))

    return dict(seed=seed, tools=tools, probes_per_tool=1+len(ALPHABET)+len(ALPHABET)**2,
                validation_per_tool=len(CHECKS), trials=trials, individual=exact, search=result,
                pipeline_exact=sum(pipeline(x) == reference(x) for x in unseen))


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
