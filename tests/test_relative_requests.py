import pytest

from scripts.research.field_cpu.config_requests import EXAMPLES
from scripts.research.field_cpu.contract_eval import fixture
from scripts.research.field_cpu.git_config_plan import REVIEW, git, head, propose, repository
from scripts.research.field_cpu.git_discovery import discover
from scripts.research.field_cpu.relative_requests import prepare, teach
from tfs.edit_language import train
from tfs.numeric_edit import predict, train as fit
from tfs.tensor_recurrence import Graph


def observation(verb, key, old, new):
    def data(n):
        return f"[service]\n\t{key} = {n}\n".encode()
    return f"{verb} {key}", data(old), data(new)


def test_need_different_input_and_consistent_examples():
    first = observation("double", "size", 4, 8)
    for records in ([first], [first, first]):
        with pytest.raises(ValueError, match="distinct"):
            teach((), {}, records)
    with pytest.raises(ValueError, match="inconsistent numeric"):
        fit([(4, 8), (5, 10), (6, 11)])
    with pytest.raises(ValueError, match="inconsistent wording"):
        teach((), {}, [first, observation("increase", "ttl", 5, 10)])
    with pytest.raises(ValueError, match="additional"):
        teach((), {}, [(first[0], first[1], first[2]+b"# surprise\n")])


def test_bounded_prediction():
    with pytest.raises(ValueError, match="in-range"):
        predict(fit([(2, 1), (3, 2)]), 0)
    with pytest.raises(ValueError, match="in-range"):
        predict(fit([(2, 4), (3, 6)]), 500000)
    with pytest.raises(ValueError, match="inconsistent"):
        fit([(1, 17), (2, 34)])


def test_three_distinct_meanings_transfer_to_git(tmp_path):
    examples, rules = EXAMPLES, {}
    cases = [("double", 10, lambda x: x*2), ("bump", 9, lambda x: x+4),
             ("reset", 8, lambda x: 8)]
    for verb, second, _ in cases:
        examples, rules = teach(examples, rules, [
            observation(verb, "size", 4, 8), observation(verb, "ttl", 5, second)])
    for label, rule in rules.items():
        rule.save(tmp_path / label)
        rules[label] = Graph.load(tmp_path / label)
    graph = train(examples)
    _, options = discover()
    for verb, _, expected in cases:
        request = f"{verb} threads, remove logging and rename backend to queue"
        for i in (2, 3, 4):
            case = ("backend", "queue", "logging", "threads", str(expected(i+10)))
            original = fixture(case, i)
            slots, ids, verify = prepare(graph, rules, request, original, options)
            assert len(ids) == 3
            assert not verify(fixture(case, i+1), fixture(case, i, True))
            with repository(original) as root:
                assert propose(root, head(root), slots, ids, verifier=verify) == "created"
                assert git(root, "show", REVIEW+":service.conf").stdout == fixture(case, i, True)


def test_replan_after_snapshot_changes():
    examples, rules = teach((), {}, [
        observation("double", "size", 4, 8), observation("double", "ttl", 5, 10)])
    graph = train(examples)
    _, options = discover()
    request, old, fresh = observation("double", "jobs", 6, 7)
    stale = prepare(graph, rules, request, old, options, section="service")
    with repository(fresh) as root:
        base = head(root)
        slots, ids, verify = stale
        assert propose(root, base, slots, ids, verifier=verify) == "rejected"
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode
        slots, ids, verify = prepare(graph, rules, request, fresh, options, section="service")
        assert propose(root, base, slots, ids, verifier=verify) == "created"
        assert git(root, "show", REVIEW+":service.conf").stdout == b"[service]\n\tjobs = 14\n"
