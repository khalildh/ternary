"""One-shot import of unlabeled compressed tables after adaptive observations."""
import argparse
import bz2
import gzip
from itertools import product
import json
import lzma
from pathlib import Path
import random
import subprocess

from tfs.active_observation import Graph, compile_policy, decide

CODECS = {"gzip": gzip.compress, "bzip2": bz2.compress, "xz": lzma.compress}
FORMATS = tuple(product(CODECS, (",", "|", "\t", ":")))


def fixture(mode, rng):
    codec, sep = mode
    values = [f"item{rng.randrange(10**8):08d}" for _ in range(5)]
    raw = "".join(f"{i}{sep}{v}{sep}ok\n" for i, v in enumerate(values)).encode()
    return CODECS[codec](raw), ("\n".join(values)+"\n").encode()


def command(argv, blob):
    return subprocess.run(argv, input=blob, capture_output=True, timeout=3,
                          env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})


def read(sensor, blob):
    codec, sep = sensor
    if sep is None:
        return command([codec, "-t"], blob).returncode == 0
    data = command([codec, "-dc"], blob)
    return data.returncode == 0 and command(["grep", "-Fq", sep], data.stdout).returncode == 0


def transform(action, blob):
    codec, sep = action
    raw = command([codec, "-dc"], blob)
    if raw.returncode:
        return None
    result = command(["cut", "-d", sep, "-f2"], raw.stdout)
    return result.stdout if not result.returncode else None


def evaluate(out, seed=449, odds=9, budget=24):
    rng = random.Random(seed)
    actions = list(FORMATS)
    sensors = actions + [(name, None) for name in CODECS]
    rng.shuffle(actions)
    rng.shuffle(sensors)
    calibration = [fixture(mode, rng) for mode in FORMATS]+[(b"not compressed", b"")]
    observations = [[read(s, blob) for s in sensors] for blob, _ in calibration]
    outcomes = [[transform(a, blob) == expected for a in actions] for blob, expected in calibration]
    graph = compile_policy(observations, outcomes, odds=odds, budget=budget)
    out.mkdir(exist_ok=False)
    graph.save(out / "policy")
    graph = Graph.load(out / "policy")
    tasks = list(FORMATS)*5 + [None]*12
    rng.shuffle(tasks)
    records = []
    levels = (0, 0.1, 0.25)
    for episode, mode in enumerate(tasks):
        blob, expected = fixture(mode, rng) if mode else (rng.randbytes(32), None)
        for noise in levels:
            noise_rng = random.Random(seed*1000+episode)
            def observe(index):
                return read(sensors[index], blob) ^ (noise_rng.random() < noise)
            action, trace = decide(graph, observe)
            actual = transform(actions[action], blob) if action >= 0 else None
            records.append(dict(mode=mode, noise=noise, trace=trace, action=action,
                                correct=(action < 0 if mode is None else actual == expected)))
    (out / "traces.json").write_text(json.dumps(dict(sensors=sensors, actions=actions, records=records))+"\n")
    summary = []
    for noise, known in product(levels, (True, False)):
        rows = [r for r in records if r["noise"] == noise and bool(r["mode"]) == known]
        summary.append(dict(noise=noise, known=known, cases=len(rows),
                            correct=sum(r["correct"] for r in rows),
                            abstained=sum(r["action"] < 0 for r in rows),
                            observations=sum(len(r["trace"]) for r in rows)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--odds", type=int, default=9)
    p.add_argument("--budget", type=int, default=24)
    print(evaluate(**vars(p.parse_args())))
