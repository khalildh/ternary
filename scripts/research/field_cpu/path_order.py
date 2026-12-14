"""Learn a fronted direction phrase and transfer it to new path instructions."""
import json

from tfs import path_language
from .path_language import evaluate as run_tasks, lessons
from .path_paraphrases import word_lessons

LESSON = ("from the start keep component 2", (("a/b/c/d", "b"), ("p/q/r/s/t/u", "q")))
TASKS = (
    ("From the end select element 5", "linux"),
    ("From the beginning select element 7", "bin"),
    ("Remove the first 3 segments then from the beginning keep element 4", "bin"),
    ("Drop the last 3 components then from the end select component 4", "pkg"),
)


def evaluate():
    base = path_language.learn_words(path_language.train(lessons()), word_lessons())
    language = path_language.learn_order(base, *LESSON)
    return run_tasks(seed=561, language=language, tasks=TASKS)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
