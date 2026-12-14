"""Reuse phrases learned together in separate clauses and new combinations."""
import json

from tfs import path_phrases
from .path_language import evaluate as run_tasks
from .path_phrases import base

TEACHING = (
    ("pick out component 2 counting backwards", (("a/b/c/d", "c"), ("p/q/r/s/t/u", "t"))),
    ("strip away the first 2 parts", (("a/b/c/d", "c/d"), ("p/q/r/s/t/u", "r/s/t/u"))),
)
TASKS = (
    ("Pick out element 7 from the beginning", "bin"),
    ("Counting backwards select component 5", "linux"),
    ("Strip away the last 4 segments", "build/cache/src/pkg/lib/linux"),
    ("Remove the first 4 parts", "lib/linux/bin/release/amd64/tool"),
    ("Strip away the last 3 components then pick out element 4 counting backwards", "pkg"),
    ("Drop the first 3 parts then from the beginning pick out component 4", "bin"),
)


def evaluate():
    return run_tasks(seed=563, language=path_phrases.learn(base(), TEACHING), tasks=TASKS)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
