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


def migrate(root, rule, options, observe):
    grammar = train(extend(EXAMPLES, "normalize location", ("transform", "location")))
    request = "normalize artifact, remove trace and rename staging to release"
    base = head(root)
    original = git(root, "show", base+":service.conf").stdout
    slots, ids, verify = prepare(grammar, {"transform": rule}, request, original, options)

    def confirmed(before, after):
        if not verify(before, after):
            return False
        path = settings(before)[b"staging.artifact"].decode()
        return settings(after)[b"release.artifact"] == observe(path).encode()

    return propose(root, base, slots, ids, verifier=confirmed)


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
