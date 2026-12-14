from itertools import permutations

import pytest

from scripts.research.field_cpu.config_requests import EXAMPLES, learn_request, prepare
from scripts.research.field_cpu.contract_eval import CASES, fixture
from scripts.research.field_cpu.git_config_plan import REVIEW, git, head, propose, repository
from scripts.research.field_cpu.git_discovery import discover
from tfs.edit_language import ground, interpret, train
from tfs.tensor_recurrence import Graph


def test_learn_from_files_with_empty_phrasebook(tmp_path):
    pairs = [(fixture(CASES[0], i), fixture(CASES[0], i, True)) for i in range(2)]
    request = "make 3 the retries limit, retire trace and move legacy over to worker"
    examples = learn_request((), request, pairs)
    train(examples).save(tmp_path / "grammar")
    graph = Graph.load(tmp_path / "grammar")
    _, options = discover()
    for case in CASES[1:]:
        old, new, key, setting, value = case
        clauses = [f"retire {key}", f"move {old} over to {new}", f"make {value} the {setting} limit"]
        for order in permutations(clauses):
            assert interpret(graph, " and ".join(order)) == [
                [("remove", key), ("rename", old, new), ("set", setting, value)][clauses.index(c)]
                for c in order]
        slots, ids, verify = prepare(graph, " then ".join(clauses),
                                    [fixture(case, i) for i in range(2)], options)
        for i in range(2, 5):
            with repository(fixture(case, i)) as root:
                assert propose(root, head(root), slots, ids, verifier=verify) == "created"
                assert git(root, "show", REVIEW+":service.conf").stdout == fixture(case, i, True)


def test_reject_ambiguous_assignment_and_conflicting_known_meaning():
    with pytest.raises(ValueError, match="ambiguous grounding"):
        ground(EXAMPLES, "retire foo near bar and retire bar near foo",
               [("remove", "foo"), ("remove", "bar")])
    with pytest.raises(ValueError, match="conflicting"):
        ground(EXAMPLES, "rename cache to storage", [("rename", "storage", "cache")])
    with pytest.raises(ValueError, match="one change"):
        ground(EXAMPLES, "remove trace and remove debug", [("remove", "trace")])


def test_reject_cross_section_and_noncanonical_edits():
    pairs = [(fixture(CASES[0], i), fixture(CASES[0], i, True).replace(
        f"keep{i}".encode(), b"4")) for i in range(2)]
    with pytest.raises(ValueError, match="one section"):
        learn_request((), "move legacy to worker and retire trace and use 3 for retries", pairs)
    pairs = [(fixture(CASES[0], i), fixture(CASES[0], i).replace(
        f"retries = {10+i}".encode(), b"retries=3")) for i in range(2)]
    with pytest.raises(ValueError, match="replay"):
        learn_request((), "make 3 the retries limit", pairs)


def test_five_clauses_and_missing_or_repeated_words():
    edits = [("remove", key) for key in "abcde"]
    request = " and ".join("retire " + key for key in "edcba")
    assert interpret(train(ground((), request, edits)), request) == edits[::-1]
    for bad in ("retire x", "retire a a"):
        with pytest.raises(ValueError, match="grounding"):
            ground((), bad, edits[:1])
