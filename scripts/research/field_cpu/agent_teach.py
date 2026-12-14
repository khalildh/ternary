"""Learn one instruction from trusted numeric outcomes, keeping the parent intact."""
import argparse
import json
from pathlib import Path

import numpy as np

from .agent_trial import PROGRAMS, circuit, discover
from .continual import Replay
from .continual_trial import features
from .pilot import Stream, encode, tokenizer


def teach(model, library, data, checkpoint, lesson, out):
    row = json.loads(lesson.read_text())
    memory = Replay.load(checkpoint)
    if memory.classes != len(PROGRAMS) or memory.head.weights.shape[1] != 1:
        raise ValueError("expected an agent readout")
    net = circuit(data)
    verified = discover(net, row["examples"])
    stream = Stream(model, library)
    x = features(stream, encode(tokenizer(model), row["request"]))[None]
    old = memory.head.predict(x).item()
    if old == verified:
        print("The current policy already passes this lesson.")
        return
    key = max(memory.records) + 1
    memory.update([key], x, np.array([[verified]]))
    learned = memory.head.predict(x).item()
    if learned != verified:
        raise ValueError("candidate did not learn this lesson")
    out.mkdir(exist_ok=False)
    memory.save(out / "agent.npz")
    memory.head.export(out / "agent.npy")
    print(json.dumps(dict(previous=PROGRAMS[old], learned=PROGRAMS[learned],
                          verified_examples=len(row["examples"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "data", "checkpoint", "lesson", "out"):
        parser.add_argument(name, type=Path)
    teach(**vars(parser.parse_args()))
