"""Hold out pairings of adjacent verbs and directions in path instructions."""
import json

from tfs import path_phrases
from .path_language import evaluate as run_tasks
from .path_phrases import base

FRONT = (("a/b/c/d", "c/d"), ("p/q/r/s/t/u", "r/s/t/u"))
BACK = (("a/b/c/d", "a/b"), ("p/q/r/s/t/u", "p/q/r/s"))
TEACHING = (
    ("trim leading 2 components", FRONT),
    ("trim trailing 2 components", BACK),
    ("discard initial 2 components", FRONT),
    ("discard final 2 components", BACK),
)
TASKS = (
    ("Trim initial 4 segments", "lib/linux/bin/release/amd64/tool"),
    ("Trim final 4 components", "build/cache/src/pkg/lib/linux"),
    ("Discard leading 3 components", "pkg/lib/linux/bin/release/amd64/tool"),
    ("Discard trailing 3 segments", "build/cache/src/pkg/lib/linux/bin"),
    ("Trim initial 3 segments then discard trailing 3 components", "pkg/lib/linux/bin"),
    ("Discard leading 3 segments then from the end select element 4", "bin"),
)


def evaluate():
    language = path_phrases.learn_contrasts(base(), TEACHING)
    return run_tasks(seed=564, language=language, tasks=TASKS)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
