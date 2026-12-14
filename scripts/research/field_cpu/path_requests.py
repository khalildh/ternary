"""Learn path transformations from local commands and verify Git review proposals."""
import json
import subprocess

from tfs import path_edit
from tfs.edit_language import extend, train
from .config_requests import EXAMPLES
from .git_config_plan import REVIEW, git, head, propose, repository, settings
from .git_discovery import discover
from .relative_requests import prepare

TOOLS = (("basename",), ("dirname",), ("cut", "-d/", "-f2-"), ("cut", "-d/", "-f2"))
PROBES = ("build/main.c", "app/src/server.py", "cache/bin/linux/x64/tool")
TESTS = ("dist/code/new/site.css", "pkg/one/two/three/four/file.txt", "lib/run.sh")


def measure(tool, path):
    path_edit.components(path)
    if tool not in TOOLS:
        raise ValueError("unsupported probe")
    args, data = (tool, (path+"\n").encode()) if tool[0] == "cut" else ((*tool, "--", path), b"")
    result = subprocess.run(args, input=data, capture_output=True, check=True, timeout=5,
                            env=dict(PATH="/usr/bin:/bin", LC_ALL="C"))
    return result.stdout.decode().removesuffix("\n")


def migrate(root, rule, options, observe, *, attempts=1, probes=None):
    """Pass rule=None to discover from scratch. Omitted probes are synthesized."""
    grammar = train(extend(EXAMPLES, "normalize location", ("transform", "location")))
    request = "normalize artifact, remove trace and rename staging to release"
    base = head(root)
    original = git(root, "show", base+":service.conf").stdout
    path = settings(original)[b"staging.artifact"].decode()
    if probes is not None:
        probes = tuple(p for p in probes if p != path)
    graph = path_edit.recovery(rule, path, probes, attempts)
    state = graph.fresh()

    def measure_until_decision():
        nonlocal state
        while state["status"].item() == 0:
            state, obs = path_edit.observe(graph, state, observe)
            if obs["replan"].item():
                return

    if rule is None:
        measure_until_decision()
        if state["status"].item() != 0:
            return "rejected"
        rule = path_edit.export_rule(state["hits"])

    def confirmed(before, after):
        if not verify(before, after):
            return False
        if settings(after)[b"release.artifact"] != path_edit.predict(rule, path).encode():
            return False
        measure_until_decision()
        return state["status"].item() == 1

    while True:
        slots, ids, verify = prepare(grammar, {"transform": rule}, request, original, options)
        previous = state
        status = propose(root, base, slots, ids, verifier=confirmed)
        if status != "rejected" or state is previous or state["status"].item() != 0:
            return status
        rule = path_edit.export_rule(state["hits"])


def fixture(path):
    return f"[staging]\n\tartifact = {path}\n\ttrace = 1\n[other]\n\tartifact = keep\n".encode()


def evaluate():
    _, options = discover()
    rows = []
    for tool in TOOLS:
        rule = path_edit.train([(x, measure(tool, x)) for x in PROBES])
        correct = 0
        for path in TESTS:
            expected = f"[release]\n\tartifact = {measure(tool, path)}\n[other]\n\tartifact = keep\n".encode()
            with repository(fixture(path)) as root:
                status = migrate(root, rule, options, lambda x: measure(tool, x))
                correct += int(status == "created" and
                               git(root, "show", REVIEW+":service.conf").stdout == expected)
        rows.append(dict(tool=tool, correct=correct, tests=len(TESTS)))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
