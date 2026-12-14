"""Test internal phrase boundaries with a small Spanish instruction set."""
import json

from tfs import path_language, path_phrases
from .path_contrasts import FRONT, BACK
from .path_language import lessons, evaluate as run_tasks


def base():
    groups = lessons()
    return path_language.train([
        [(f"drop {text.split()[3]} components from the {side} of the path", pairs)
         for text, pairs in group]
        for side, group in zip(("start", "end"), groups[:2])
    ])


TEACHING = (
    ("quita 2 partes del inicio de la ruta", FRONT),
    ("quita 2 partes del extremo derecho de la ruta", BACK),
    ("elimina 2 elementos del extremo izquierdo del recorrido", FRONT),
    ("elimina 2 elementos del final del recorrido", BACK),
)
TASKS = (
    ("Quita 4 partes del extremo izquierdo de la ruta", "lib/linux/bin/release/amd64/tool"),
    ("Elimina 4 elementos del extremo derecho del recorrido", "build/cache/src/pkg/lib/linux"),
    ("Quita 3 elementos del inicio de la ruta", "pkg/lib/linux/bin/release/amd64/tool"),
    ("Elimina 3 partes del final del recorrido", "build/cache/src/pkg/lib/linux/bin"),
)


def evaluate():
    language = path_phrases.learn_contrasts(base(), TEACHING)
    return run_tasks(seed=565, language=language, tasks=TASKS)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
