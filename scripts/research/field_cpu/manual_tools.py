"""Retrieve documented GNU filters and apply them to bounded stdin fixtures."""
import argparse
import json
import re
import subprocess
import tempfile

import numpy as np

from tfs.manual_grounding import compile_index, query

# Fixed trusted binaries. Only single short options and bounded positive
# counts parsed from their own help can be issued. No paths or shell.
BINARIES = ("head", "tail", "wc", "cat", "uniq")
PROBES = (b"a\n", b"one two three\nfour five\n", b"a\ta\n\n\na\na\nend")
OPTION = re.compile(r"^  (-[a-zA-Z]), (--[a-z-]+)(=\[[-+]\]NUM)?\s{2,}(.+)$")


def execute(argv, data):
    if len(data) > 65536:
        raise ValueError("input too large")
    with tempfile.TemporaryDirectory() as root:
        return subprocess.run(argv, input=data, capture_output=True, check=True, cwd=root,
                              timeout=2, env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}).stdout


def discover():
    tools = []
    for binary in BINARIES:
        path = "/usr/bin/"+binary
        manual = execute([path, "--help"], b"").decode()
        for line in manual.splitlines():
            match = OPTION.fullmatch(line)
            if match:
                flag, name, arg, description = match.groups()
                tools.append((path, flag, bool(arg), f"{binary} {name} {description}"))
    return tools, compile_index([(doc, arg) for _, _, arg, doc in tools], len(PROBES))


def choose(catalog, phrase, examples=(), *, ask=None):
    tools, graph = catalog
    numbers = re.findall(r"\d+", phrase)
    if len(numbers) > 1 or (numbers and (len(numbers[0]) > 3 or not 1 <= int(numbers[0]) <= 999)):
        return None
    value = [str(int(numbers[0]))] if numbers else []
    state = query(graph, phrase, bool(value))
    for before, target in examples:
        matches = np.zeros(len(tools), np.int64)
        for i, (path, flag, numeric, _) in enumerate(tools):
            if state["alive"][i] and numeric == bool(value):
                matches[i] = execute([path, flag, *value], before) == target
        state["matches"] = matches
        state, _ = graph(state)
    obs = graph(state)[1]
    if ask is not None and obs["choice"].item() < 0 and obs["survivors"].item() > 1:
        outputs = []
        for j, data in enumerate(PROBES):
            groups = {}
            row = {}
            for i, (path, flag, numeric, _) in enumerate(tools):
                if state["alive"][i] and numeric == bool(value):
                    output = execute([path, flag, *value], data)
                    state["groups"][j, i] = groups.setdefault(output, len(groups))
                    row[i] = output
            outputs.append(row)
        j = graph(state)[1]["probe"].item()
        if j >= 0:
            answer = ask(PROBES[j])
            state["matches"] = np.array([outputs[j].get(i) == answer for i in range(len(tools))], np.int64)
            _, obs = graph(state)
    i = obs["choice"].item()
    if i < 0:
        return None
    path, flag, _, _ = tools[i]
    return [path, flag, *value]


def pipeline(catalog, text, data, examples=None):
    if (not re.fullmatch(r"[A-Za-z0-9 ,?.]+", text)
            or re.search(r"\b(no|not|never|avoid|unless|except|without|or)\b", text, re.I)):
        return [], None
    phrases = re.split(r"\b(?:and +)?then\b", text, flags=re.I)
    if len(phrases) > 6:
        return [], None
    commands = []
    for i, phrase in enumerate(phrases):
        command = choose(catalog, phrase, (examples or {}).get(i, ()))
        if not command:
            return [], None
        commands.append(command)
    for command in commands:
        data = execute(command, data)
    return commands, data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request")
    p.add_argument("sample")
    args = p.parse_args()
    commands, data = pipeline(discover(), args.request, args.sample.encode())
    print(json.dumps(dict(commands=commands, result=None if data is None else data.decode())))
