"""Synthesize anonymous command programs from new count and clause combinations."""
import json
import random

from tfs import path_edit, path_language
from .git_config_plan import REVIEW, git, repository
from .git_discovery import discover
from .path_programs import TARGET, execute, plan
from .path_requests import TOOLS, fixture, measure, migrate


def lessons():
    def pairs(short, long):
        return (("a/b/c/d", short), ("p/q/r/s/t/u", long))

    return (
        (("drop the first 3 components", pairs("d", "s/t/u")),
         ("drop the first 2 components", pairs("c/d", "r/s/t/u"))),
        (("drop the last 3 components", pairs("a", "p/q/r")),
         ("drop the last 2 components", pairs("a/b", "p/q/r/s"))),
        (("keep component 1 from the end", pairs("d", "u")),
         ("keep component 2 from the end", pairs("c", "t"))),
        (("keep component 1 from the start", pairs("a", "p")),
         ("keep component 2 from the start", pairs("b", "q"))),
    )


def synthesize(language, readers, request, path):
    rules = path_language.instructions(language, request)
    expected = path_language.apply(rules, path)
    # Two distinct depths allow the planner to distinguish left and right anchors.
    examples = []
    for depth in (path_edit.WIDTH-1, path_edit.WIDTH):
        source = "/".join(f"part{i}" for i in range(depth))
        examples.append((source, path_language.apply(rules, source)))
    goal, program = plan(readers, examples, path)
    if path_edit.predict(goal, path) != expected:
        raise ValueError("composed goal failed to transfer")
    return goal, program


TASKS = (
    ("Drop the first 4 components and drop the last 3 components", "lib/linux/bin"),
    ("Drop the last 4 components then drop the first 2 components", "src/pkg/lib/linux"),
    ("Keep component 5 from the end", "linux"),
    ("Keep component 7 from the start", "bin"),
    ("Drop the last 3 components then keep component 4 from the end", "pkg"),
    ("Drop the first 3 components then keep component 4 from the start", "bin"),
)


def evaluate(seed=559, *, language=None, tasks=TASKS):
    if language is None:
        language = path_language.train(lessons())
    _, options = discover()
    rng = random.Random(seed)
    rows = []
    for request, expected in tasks:
        tools = list(TOOLS)
        rng.shuffle(tools)
        readers = [lambda x, tool=t: measure(tool, x) for t in tools]
        goal, program = synthesize(language, readers, request, TARGET)
        with repository(fixture(TARGET)) as root:
            status = migrate(root, goal, options, lambda x: execute(readers, program, x))
            wanted = f"[release]\n\tartifact = {expected}\n[other]\n\tartifact = keep\n".encode()
            correct = status == "created" and git(root, "show", REVIEW+":service.conf").stdout == wanted
        rows.append(dict(request=request, calls=len(program), correct=correct))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
