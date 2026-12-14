import pytest

from scripts.research.field_cpu.contract_eval import CASES, fixture
from scripts.research.field_cpu.git_config_plan import REVIEW, TOOLS, git, head, propose, repository
from tfs.config_contract import accepts, train, transform
from tfs.tensor_recurrence import Graph


@pytest.mark.parametrize("case", CASES)
def test_reload_and_protect_unseen_lines(case, tmp_path):
    examples = [(fixture(case, i), fixture(case, i, True)) for i in range(2)]
    graph = train(examples)
    graph.save(tmp_path / "model")
    loaded = Graph.load(tmp_path / "model")
    assert "/opt/service0" not in str(loaded.meta)
    before, after = fixture(case, 11), fixture(case, 11, True)
    assert transform(loaded, before) == after
    for old in (b"untouched", b"# held out", b"keep11", b"/opt/service11"):
        assert not accepts(loaded, before, after.replace(old, b"modified"))
    assert not accepts(loaded, before.replace(b"\tpath", b"\tmissing"), after)
    assert not accepts(loaded, before.replace(b"\tpath", b"\tpath = dup\n\tpath"), after)


def test_decline_conflicts_insertions_and_reordering():
    a = b"[x]\na = 1\nb = 2\n"
    b = b"[x]\na = 2\nb = 2\n"
    with pytest.raises(ValueError, match="conflicting"):
        train([(a, b), (b, a)])
    for changed in (a+b"z = 9\n", b"[x]\nb = 2\na = 1\n", a+b"# extra\n"):
        with pytest.raises(ValueError, match="unsupported edits"):
            train([(a, changed), (a, changed)])


def test_wrong_program_cannot_create_review():
    case = CASES[0]
    model = train([(fixture(case, i), fixture(case, i, True)) for i in range(2)])
    with repository(fixture(case, 7)) as root:
        status = propose(root, head(root), TOOLS, [0, 1, 4],
                         verifier=lambda x, y: accepts(model, x, y))
        assert status == "rejected"
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode
