"""Learn a configuration migration and publish a review branch in a disposable repo."""
from contextlib import contextmanager
import json
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory

from tfs.tensor_frontier import solve

TOOLS = (("--unset", "legacy.trace"), ("--rename-section", "legacy", "worker"),
         ("--replace-all", "worker.retries", "3"), ("--unset", "worker.path"),
         ("--replace-all", "worker.retries", "8"))
BASE = "refs/heads/main"
REVIEW = "refs/heads/review"


def fixture(index, migrated=False):
    section = "worker" if migrated else "legacy"
    trace = "" if migrated else "\ttrace = yes\n"
    retries = 3 if migrated else 1 + index % 2
    return (f"# service {index}\n[{section}]\n\tpath = /opt/work{index}\n{trace}"
            f"\tretries = {retries}\n[other]\n\tflag = keep{index}\n").encode()


def git(root, *args, data=b"", index=None, check=True):
    env = dict(PATH="/usr/bin:/bin", LC_ALL="C", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL="/dev/null", GIT_AUTHOR_NAME="Fixture",
               GIT_AUTHOR_EMAIL="fixture@example.org", GIT_COMMITTER_NAME="Fixture",
               GIT_COMMITTER_EMAIL="fixture@example.org")
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    return subprocess.run(["git", *args], input=data, cwd=root, env=env, check=check,
                          capture_output=True, timeout=5)


@contextmanager
def repository(original):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        git(root, "init", "-b", "main")
        (root / "service.conf").write_bytes(original)
        (root / "notes").write_bytes(b"unrelated\n")
        git(root, "add", "service.conf", "notes")
        git(root, "commit", "-m", "Fixture")
        yield root


def edit(tool, blob):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "service.conf"
        path.write_bytes(blob)
        result = git(temp, "config", "--file", path.name, *tool, check=False)
        if result.returncode:
            return blob
        return path.read_bytes()


def learn(slots, examples=None):
    if examples is None:
        examples = [(fixture(i), fixture(i, True)) for i in (0, 1)]
    inputs, outputs = zip(*examples)
    return solve(inputs, outputs, range(len(slots)), lambda slot, x: edit(slots[slot], x),
                 width=512, limit=128)


def head(root):
    return git(root, "rev-parse", BASE).stdout.strip().decode()


def settings(blob):
    result = git("/", "config", "--file", "-", "--no-includes", "--null", "--list",
                 data=blob, check=False)
    if result.returncode:
        raise ValueError("invalid Git config")
    pairs = [entry.partition(b"\n") for entry in result.stdout.split(b"\0") if entry]
    parsed = {k:v for k, _, v in pairs}
    if len(parsed) != len(pairs):
        raise ValueError("duplicate keys")
    return parsed


def verified(original, result):
    """Check settings independently and preserve every unrelated line byte-for-byte."""
    try:
        before, after = settings(original), settings(result)
    except ValueError:
        return False
    if any(k.startswith(b"worker.") for k in before):
        return False
    if not {b"legacy.path", b"legacy.retries", b"legacy.trace"} <= before.keys():
        return False
    desired = {k.replace(b"legacy.", b"worker.", 1) if k.startswith(b"legacy.") else k:v
               for k, v in before.items() if k != b"legacy.trace"}
    desired[b"worker.retries"] = b"3"
    if after != desired:
        return False

    def kept(blob, section, editable):
        inside = False
        lines = []
        for line in blob.splitlines(keepends=True):
            if line.lstrip().startswith(b"["):
                inside = line.strip() == section
                if inside:
                    continue
            if inside and re.fullmatch(editable, line):
                continue
            lines.append(line)
        return lines

    return kept(original, b"[legacy]", rb"\s*(?:trace|retries) = [a-z0-9]+\n") == kept(
        result, b"[worker]", rb"\s*retries = 3\n")


def propose(root, base, slots, ids, *, verifier=verified):
    """Only committed inputs are in scope. Compare-and-create never moves main."""
    original = git(root, "show", base+":service.conf").stdout
    result = original
    for i in ids:
        result = edit(slots[i], result)
    if not verifier(original, result):
        return "rejected"
    with TemporaryDirectory() as temp:
        index = Path(temp) / "index"
        git(root, "read-tree", base, index=index)
        blob = git(root, "hash-object", "-w", "--stdin", data=result).stdout.strip().decode()
        git(root, "update-index", "--cacheinfo", f"100644,{blob},service.conf", index=index)
        tree = git(root, "write-tree", index=index).stdout.strip().decode()
        if git(root, "diff", "--name-only", "-z", base, tree).stdout != b"service.conf\0":
            return "rejected"
        if git(root, "show", tree+":service.conf").stdout != result:
            return "rejected"
        commit = git(root, "commit-tree", tree, "-p", base, "-m", "Migrate service configuration")
        oid = commit.stdout.strip().decode()
        commands = f"verify {BASE} {base}\ncreate {REVIEW} {oid}\n"
        published = git(root, "update-ref", "--stdin", data=commands.encode(), check=False)
        return "created" if not published.returncode else "refused"


def evaluate(seed=918):
    rng = random.Random(seed)
    slots = list(TOOLS)
    rows = []
    for layout in range(3):
        rng.shuffle(slots)
        plan = learn(slots)
        if plan["status"] != "solved":
            raise ValueError(plan["status"])
        correct = 0
        for j in range(4):
            i = 10+4*layout+j
            expected = fixture(i, True)
            with repository(fixture(i)) as root:
                base = head(root)
                status = propose(root, base, slots, plan["ids"])
                correct += int(status == "created" and head(root) == base
                               and git(root, "show", REVIEW+":service.conf").stdout == expected
                               and not git(root, "status", "--porcelain").stdout)
        rows.append(dict(plan=plan, correct=correct))
    return dict(seed=seed, examples=2, cases_per_layout=4, layouts=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
