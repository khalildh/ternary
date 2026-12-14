"""Transfer isolated word lessons to unseen path requests and Git proposals."""
import json

from tfs import path_language
from .path_language import evaluate as run_tasks, lessons


def word_lessons():
    return (
        ("remove the first 2 components", (("a/b/c/d", "c/d"), ("u/v/w/x/y", "w/x/y"))),
        ("drop the last 2 segments", (("a/b/c/d", "a/b"), ("u/v/w/x/y", "u/v/w"))),
        ("select component 2 from the start", (("a/b/c/d", "b"), ("u/v/w/x/y", "v"))),
        ("keep element 2 from the end", (("a/b/c/d", "c"), ("u/v/w/x/y", "x"))),
        ("keep component 2 from the beginning", (("a/b/c/d", "b"), ("u/v/w/x/y", "v"))),
    )


TASKS = (
    ("Remove the last 4 segments then drop the first 2 components", "src/pkg/lib/linux"),
    ("Remove the first 4 segments and remove the last 3 components", "lib/linux/bin"),
    ("Select element 5 from the end", "linux"),
    ("Select element 7 from the beginning", "bin"),
    ("Drop the first 3 segments then select element 4 from the beginning", "bin"),
    ("Remove the last 3 components then select element 4 from the end", "pkg"),
)


def evaluate():
    base = path_language.train(lessons())
    language = path_language.learn_words(base, word_lessons())
    return run_tasks(seed=560, language=language, tasks=TASKS)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
