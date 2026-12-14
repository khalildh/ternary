"""Query a trusted compressed numeric table with unknown codec and delimiter."""
import argparse
import csv
import io
import json
from pathlib import Path

from tfs import table_query
from tfs.active_observation import Graph, compile_policy, decide
from .active_import import CODECS, FORMATS, command, read, transform


def build(out):
    sensors = list(FORMATS) + [(codec, None) for codec in CODECS]
    # Use synthetic headers only. The policy never sees the target schemas.
    fixtures = [(CODECS[codec](f"x{sep}y{sep}z\n".encode()), b"y\n") for codec, sep in FORMATS]
    fixtures.append((b"unsupported", b""))
    indicators = [[read(s, data) for s in sensors] for data, _ in fixtures]
    actions = [[transform(a, data) == goal for a in FORMATS] for data, goal in fixtures]
    policy = compile_policy(indicators, actions, odds=3, budget=96)
    policy.meta.update(sensors=sensors, formats=FORMATS)
    out.mkdir(exist_ok=False)
    policy.save(out / "format")
    table_query.train().save(out / "language")


def load(path):
    return Graph.load(path / "format"), Graph.load(path / "language")


def inspect_table(policy, data, flip=lambda: False):
    def observe(i):
        return read(policy.meta["sensors"][i], data) ^ flip()
    action, trace = decide(policy, observe)
    if action < 0:
        raise ValueError("unrecognized format")
    codec, sep = policy.meta["formats"][action]
    raw = command([codec, "-dc"], data)
    if raw.returncode:
        raise ValueError("decompression failed")
    try:
        table = list(csv.reader(io.StringIO(raw.stdout.decode("utf-8-sig"), newline=""),
                                delimiter=sep, strict=True))
    except (csv.Error, UnicodeError) as e:
        raise ValueError("invalid table") from e
    if len(table) < 2 or len(table[0]) < 2 or len(set(table[0])) != len(table[0]):
        raise ValueError("invalid header")
    return table, dict(codec=codec, delimiter=sep, probes=len(trace))


def answer(models, blob, request, **kwargs):
    policy, language = models
    table, info = inspect_table(policy, blob, **kwargs)
    return dict(**info, **table_query.query(language, table[0], table[1:], request))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    ask = commands.add_parser("ask")
    ask.add_argument("file", type=Path)
    ask.add_argument("request")
    args = parser.parse_args()
    if args.command == "build":
        build(args.model)
    else:
        try:
            print(json.dumps(answer(load(args.model), args.file.read_bytes(), args.request)))
        except ValueError as error:
            print(json.dumps(dict(abstained=str(error))))
