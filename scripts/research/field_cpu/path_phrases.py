"""Compose shorter and longer path phrases in shuffled Git tool tasks."""
import json

from tfs import path_language, path_phrases
from .path_language import evaluate as run_tasks, lessons
from .path_order import LESSON
from .path_paraphrases import word_lessons

TEACHING = (
    ("get rid of the first 2 components", (("a/b/c/d", "c/d"), ("p/q/r/s/t/u", "r/s/t/u"))),
    ("hold on to component 2 from the start", (("a/b/c/d", "b"), ("p/q/r/s/t/u", "q"))),
    ("keep component 2 counting backwards", (("a/b/c/d", "c"), ("p/q/r/s/t/u", "t"))),
)
TASKS = (
    ("Counting backwards hold on to element 5", "linux"),
    ("Get rid of the last 3 segments then hold on to component 4 counting backwards", "pkg"),
    ("Get rid of the first 3 segments then from the beginning hold on to element 4", "bin"),
    ("Get rid of the last 4 components and remove the first 2 segments", "src/pkg/lib/linux"),
)


def base():
    language = path_language.learn_words(path_language.train(lessons()), word_lessons())
    return path_language.learn_order(language, *LESSON)


def evaluate():
    return run_tasks(seed=562, language=path_phrases.learn(base(), TEACHING), tasks=TASKS)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
