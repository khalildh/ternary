"""Discover anonymous path tools, compose them from examples and verify on Git."""
import json
import random

from tfs import path_edit, path_program
from .git_config_plan import REVIEW, git, repository
from .git_discovery import discover
from .path_requests import TOOLS, fixture, measure, migrate


def identify(read, held_out):
    """Use generated probes only. The supplied task path stays out of discovery."""
    graph = path_edit.recovery(None, held_out)
    state = graph.fresh()
    while state["status"].item() == 0:
        state, obs = path_edit.observe(graph, state, read)
        if obs["replan"].item():
            return path_edit.export_rule(state["hits"])
    raise ValueError("unrecognized path behavior")


def plan(readers, examples, held_out):
    rules = [identify(read, held_out) for read in readers]
    goal = path_edit.train(examples)
    path_edit.predict(goal, held_out)  # Reject ambiguous goals before planning.
    program = path_program.solve(path_program.compile_program(rules, examples))
    return goal, program


def execute(readers, program, path):
    for index in program:
        path = readers[index](path)
        path_edit.components(path)
    return path


TASKS = (
    (("a/b/c/d/e/f/g", "c/d/e"), ("m/n/o/p/q/r/s/t/u", "o/p/q/r/s")),
    (("a/b/c/d/e/f/g", "d/e/f"), ("m/n/o/p/q/r/s/t/u", "p/q/r/s/t")),
    (("a/b/c/d/e/f/g", "b/c/d"), ("m/n/o/p/q/r/s/t/u", "n/o/p/q/r")),
    (("a/b/c/d/e/f/g", "d"), ("m/n/o/p/q/r/s/t/u", "r")),
    (("a/b/c/d/e/f/g", "e"), ("m/n/o/p/q/r/s/t/u", "q")),
)
TARGET = "build/cache/src/pkg/lib/linux/bin/release/amd64/tool"
EXPECTED = ("src/pkg/lib/linux/bin/release", "pkg/lib/linux/bin/release/amd64", "cache/src/pkg/lib/linux/bin", "bin", "lib")


def evaluate(seed=558):
    _, options = discover()
    rng = random.Random(seed)
    rows = []
    for task, expected in zip(TASKS, EXPECTED):
        for _ in range(3):
            tools = list(TOOLS)
            rng.shuffle(tools)
            readers = [lambda x, tool=t: measure(tool, x) for t in tools]
            goal, program = plan(readers, task, TARGET)
            with repository(fixture(TARGET)) as root:
                status = migrate(root, goal, options, lambda x: execute(readers, program, x))
                wanted = f"[release]\n\tartifact = {expected}\n[other]\n\tartifact = keep\n".encode()
                correct = status == "created" and git(root, "show", REVIEW+":service.conf").stdout == wanted
            rows.append(dict(expected=expected, tools=tools, program=program, correct=correct))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
