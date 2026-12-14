import shutil

import numpy as np
import pytest

from scripts.research.field_cpu.byte_programs import evaluate, refine, run
from tfs import byte_program as bp
from tfs.channel_program import identify
from tfs.tensor_recurrence import Graph


def test_serialized_noninjective_lookup_and_composition(tmp_path):
    bp.decoder(5).save(tmp_path / "decoder")
    decoder = Graph.load(tmp_path / "decoder")
    rules = [identify(decoder, f) for f in (bytes.upper, lambda x: x[::-1])]
    np.testing.assert_array_equal(rules[1]["source"], np.arange(5)[::-1])
    assert rules[0]["lut"][2].astype(np.uint8).tobytes() == bytes(range(256)).upper()
    examples = [(b"abcde", b"EDCBA"), (b"a\x00b\xffc", b"C\xffB\x00A")]
    bp.compile_program(rules, examples).save(tmp_path / "planner")
    assert bp.solve(Graph.load(tmp_path / "planner")) == [0, 1]


def test_refine_and_detect_stale_model():
    rules = [identify(bp.decoder(3), bytes.upper)]
    pairs = [(b"ABC", b"ABC"), (b"abc", b"ABC")]
    assert refine(rules, [bytes.upper], pairs) == [[], [0]]
    with pytest.raises(ValueError, match="contradicts"):
        refine(rules, [bytes.lower], pairs)


def test_invalid_rules_cannot_solve():
    decoder = bp.decoder(4)
    invalid = [identify(decoder, f) for f in (
        lambda x: x[:1]*4, lambda x: bytes(4),
        lambda x: x[::-1] if x[0] == 31 and x[1] != 31 else x)]
    assert not any(r["valid"] for r in invalid)
    with pytest.raises(ValueError, match="no matching"):
        bp.solve(bp.compile_program(invalid, [(b"abcd", b"dcba")]))
    with pytest.raises(ValueError, match="example size"):
        bp.compile_program(invalid, [(b"abc", b"def")])


@pytest.mark.skipif(not all(shutil.which(x, path="/usr/bin:/bin") for x in ("magick", "dd", "tr")),
                    reason="requires ImageMagick 7 and coreutils")
def test_live_shared_inventory():
    result = evaluate()
    assert len(result["rejected"]) == 1
    assert len(result["tasks"]) == 4
    for row in result["tasks"]:
        assert row["correct"] == row["total"]
        assert len(row["history"][-1]) >= 3
        if row["task"] != "image":
            assert len(row["history"]) > 1


def test_reloaded_graph_selects_multiple_counterexamples(tmp_path):
    readers = [lambda x, b=b: x.replace(bytes([b]), b"!") for b in (0, 1, 2)]
    rules = [identify(bp.decoder(2), f) for f in readers]
    examples = [(b"ab", b"ab"), (b"\0a", b"!a"), (b"ok", b"ok"),
                (b"\1b", b"!b"), (b"\2c", b"!c")]
    bp.compile_refinement(rules, examples, capacity=8).save(tmp_path / "refine")
    history, selected = run(Graph.load(tmp_path / "refine"), readers)
    assert history == [[], [0], [0, 1], [0, 1, 2]]
    assert selected == [1, 3, 4]


def test_refinement_failure_modes():
    rules = [identify(bp.decoder(2), bytes.upper)]
    examples = [(b"ab", b"AB")]
    with pytest.raises(ValueError, match="capacity"):
        run(bp.compile_refinement(rules, examples, capacity=1), [bytes.upper])
    with pytest.raises(ValueError, match="no matching"):
        refine(rules, [bytes.upper], examples + [(b"ab", b"ab")])
    with pytest.raises(ValueError, match="reply size"):
        refine(rules, [lambda x: x[:1]], examples)
    assert refine(rules, [bytes.upper], [(b"ab", b"ab")]) == [[]]
