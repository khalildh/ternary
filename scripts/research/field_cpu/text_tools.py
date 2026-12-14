"""Teach requested artifacts and discover a text pipeline in the same graph."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

from tfs.instruction_memory import request, teach
from tfs.tensor_discovery import Graph, compile_agent, report

FILES = ("input", "folded", "ordered", "distinct", "total", "digest")
TOOLS = [
    (("sed", "y/ABCDEFGHIJKLMNOPQRSTUVWXYZ/abcdefghijklmnopqrstuvwxyz/", "input"), "folded"),
    (("sort", "folded"), "ordered"),
    (("uniq", "ordered"), "distinct"),
    (("wc", "-l", "distinct"), "total"),
    (("sha256sum", "distinct"), "digest"),
]
DEMOS = {
    "folded": ["lowercase the names", "convert words to lowercase"],
    "ordered": ["sort names", "alphabetize the words"],
    "distinct": ["deduplicate the names", "give me unique words"],
    "total": ["count the entries", "how many names are there"],
    "digest": ["hash the names", "compute the digest"],
}
CASES = [
    ("Please lowercase this file", ["folded"]),
    ("Can you alphabetize these names?", ["ordered"]),
    ("I need unique entries", ["distinct"]),
    ("Count them for me", ["total"]),
    ("Give me its hash", ["digest"]),
    ("Please count and hash these names", ["total", "digest"]),
    ("I'd like a digest and a count", ["total", "digest"]),
    ("How many different entries did we get?", ["total"]),
    ("Remove all repetitions", ["distinct"]),
    ("Do not sort the names", []),
    ("What's the weather?", []),
    ("Please email the names", []),
]


def execute(root, tool):
    argv, output = tool
    p = subprocess.run(argv, cwd=root, env=dict(os.environ, LC_ALL="C"),
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
    if p.returncode:
        return -1
    (root / output).write_bytes(p.stdout)
    return sum(1 << i for i, name in enumerate(FILES) if (root / name).is_file())


def build(path, seed=417):
    g = compile_agent(len(FILES), len(TOOLS), word_bins=4096)
    order = random.Random(seed).sample(range(len(TOOLS)), len(TOOLS))
    g.meta["order"] = order
    s = g.fresh()
    for _ in range(len(TOOLS)*(2**len(FILES)+len(FILES))+1):
        _, obs = g(s)
        a, x = obs["probe"].item(), obs["before"].item()
        if a < 0:
            break
        with tempfile.TemporaryDirectory() as tmp:
            for i, name in enumerate(FILES):
                if x & (1 << i):
                    (Path(tmp) / name).write_bytes(b"B\na\nB\n")
            s = report(g, s, execute(Path(tmp), TOOLS[order[a]]))
    else:
        raise RuntimeError("discovery budget")
    # Vary the framing independently of the requested output, so incidental
    # object names and politeness markers map to several demonstrations.
    for name, texts in DEMOS.items():
        for frame in ("give me {verb} results", "{verb} the entries please"):
            s = teach(g, s, frame.format(verb=texts[0].split()[0]), FILES.index(name))
        for text in texts:
            s = teach(g, s, text, FILES.index(name))
    g.initial.update(s)
    g.save(path)


def run(g, text, payload):
    state = request(g, g.fresh(), text)
    state["current"][:] = 1
    trace = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "input").write_bytes(payload)
        for _ in range(20):
            _, obs = g(state)
            a = obs["action"].item()
            if a < 0:
                break
            tool = TOOLS[g.meta["order"][a]]
            state = report(g, state, execute(root, tool), live=True)
            trace.append(tool[0][0])
        wanted = [name for name, flag in zip(FILES, obs["wanted"]) if flag]
        return wanted, trace, {p.name:p.read_bytes() for p in root.iterdir()}


def evaluate(out):
    build(out)
    g = Graph.load(out)
    results = []
    for i, (text, expected) in enumerate(CASES):
        payload = f"Beta{i}\nALPHA\nbeta{i}\nDelta\nalpha\n".encode()
        wanted, trace, files = run(g, text, payload)
        folded = payload.lower()
        rows = folded.splitlines(True)
        unique = sorted(set(rows))
        data = b"".join(unique)
        oracle = dict(folded=folded, ordered=b"".join(sorted(rows)), distinct=data,
                      total=f"{len(unique)} distinct\n".encode(),
                      digest=hashlib.sha256(data).hexdigest().encode()+b"  distinct\n")
        ok = wanted == expected and all(files.get(k) == oracle[k] for k in expected)
        results.append(dict(text=text, expected=expected, wanted=wanted, trace=trace, ok=ok))
    (out / "requests.json").write_text(json.dumps(results, indent=2)+"\n")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    rows = evaluate(p.parse_args().out)
    print(sum(row["ok"] for row in rows), len(rows))
