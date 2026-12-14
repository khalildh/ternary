from itertools import product
from os.path import commonprefix

import pytest

from scripts.research.field_cpu.path_internal import TASKS, TEACHING, base, evaluate
from scripts.research.field_cpu.path_language import synthesize
from tfs import path_language, path_phrases
from tfs.tensor_recurrence import Graph


def test_unseen_internal_combinations_in_git():
    baseline = path_phrases.learn(base(), TEACHING)
    for text, _ in TASKS:
        with pytest.raises(ValueError):
            path_language.instructions(baseline, text)
    rows = evaluate()
    assert len(rows) == 4 and all(row["correct"] for row in rows)


def test_reloaded_internal_combinations(tmp_path):
    grammar, models = path_phrases.learn_contrasts(base(), reversed(TEACHING))
    grammar.save(tmp_path / "grammar")
    language = Graph.load(tmp_path / "grammar"), models
    parts = list("abcdefghijkl")
    for verb, noun, direction, ending, n in product(
            ("quita", "elimina"), ("partes", "elementos"),
            ("inicio", "extremo izquierdo", "final", "extremo derecho"),
            ("de la ruta", "del recorrido"), (2, 5, 9)):
        request = f"{verb} {n} {noun} del {direction} {ending}"
        expected = parts[n:] if direction in ("inicio", "extremo izquierdo") else parts[:-n]
        rules = path_language.instructions(language, request)
        assert path_language.apply(rules, "/".join(parts)) == "/".join(expected)


def test_variable_length_tensor_cuts_against_reference():
    phrases = [tuple(p) for n in range(1, 5) for p in product("ab", repeat=n)]
    examples = list(zip(phrases, phrases[4:]+phrases[:4]))
    obs = path_phrases._contrast_cuts(examples)

    def bounds(a, b):
        left = len(commonprefix([a, b]))
        right = len(commonprefix([a[::-1], b[::-1]]))
        if left+right >= min(len(a), len(b)) or not (left or right):
            return None
        return (bool(left), bool(right)), left, len(a)-right

    for i, (a, x) in enumerate(examples):
        for j, (b, y) in enumerate(examples):
            source, target = bounds(a, b), bounds(x, y)
            valid = bool(source and target and source[0] == target[0])
            assert bool(obs["valid"][i, j]) == valid
            if valid:
                assert (obs["left"][i, j], obs["right"][i, j]) == source[1:]
                assert (obs["start"][i, j], obs["end"][i, j]) == target[1:]


@pytest.mark.parametrize("request_text", [
    "no quita 3 partes del inicio de la ruta", "quita 3 partes del extremo de la ruta",
    "elimina 4 elementos del final del recorrido si procede",
    "quita 2 partes del inicio del final de la ruta",
    "quita 3 partes del centro de la ruta",
])
def test_unsupported_requests_stop_before_probes(request_text):
    language = path_phrases.learn_contrasts(base(), TEACHING)
    with pytest.raises(ValueError):
        synthesize(language, [lambda _: pytest.fail("unexpected tool")], request_text, "a/b/c/d/e")
