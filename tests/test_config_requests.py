import pytest

from scripts.research.field_cpu.config_requests import EXAMPLES, NeedsSection, evaluate, render
from tfs.edit_language import interpret, teach, train
from tfs.tensor_recurrence import Graph


def test_argument_order_and_graph_reload(tmp_path):
    train(EXAMPLES).save(tmp_path / "grammar")
    graph = Graph.load(tmp_path / "grammar")
    assert interpret(graph, "Use 23 for ttl, then rename dns to resolver.") == [
        ("set", "ttl", "23"), ("rename", "dns", "resolver")]
    with pytest.raises(ValueError, match="ambiguous"):
        interpret(train(EXAMPLES+EXAMPLES), "remove ttl")


def test_section_clarification_preserves_other_keys():
    data = b"[one]\n\tjobs = 2\n[two]\n\tjobs = 4\n"
    edits = interpret(train(EXAMPLES), "set jobs to 6")
    with pytest.raises(NeedsSection) as question:
        render(data, edits)
    assert question.value.choices == ["one", "two"]
    assert render(data, edits, "two") == data.replace(b"= 4", b"= 6")
    with pytest.raises(ValueError):
        render(data, edits, "three")


@pytest.mark.parametrize("request_text", [
    "rename dns to not", "rename dns to proxy and drop ttl", "rename dns to proxy; remove ttl",
    "rename dns to proxy and remove ttl unless needed", "rename dns to proxy and",
    "rename dns to proxy and set ttl to -3", "rename dns to proxy and rename dns to alias",
])
def test_decline_incomplete_or_conflicting_instructions(request_text):
    with pytest.raises(ValueError):
        render(b"[dns]\n\tttl = 4\n", interpret(train(EXAMPLES), request_text))


def test_composed_requests():
    report = evaluate()
    assert report["correct"] == 12 and report["clarified"] == 3
    assert report["declined"] == report["unsupported"] == 10


def test_teach_reordered_arguments(tmp_path):
    examples = teach(EXAMPLES, "make 12 the value of workers", "set workers to 12")
    train(examples).save(tmp_path / "grammar")
    graph = Graph.load(tmp_path / "grammar")
    assert interpret(graph, "make 64 the value of capacity and remove trace") == [
        ("set", "capacity", "64"), ("remove", "trace")]
    with pytest.raises(ValueError):
        interpret(graph, "never make 64 the value of capacity")


@pytest.mark.parametrize("phrase, explanation", [
    ("assign 3 to jobs", "set jobs to 4"),
    ("assign jobs to jobs", "remove jobs"),
    ("remove jobs", "remove jobs"),
    ("drop jobs debug setting", "remove jobs"),
    ("do not purge jobs", "remove jobs"),
    ("purge jobs and remove logs", "remove jobs"),
    ("purge jobs", "remove jobs and remove logs"),
])
def test_reject_bad_lessons(phrase, explanation):
    with pytest.raises(ValueError):
        teach(EXAMPLES, phrase, explanation)


def test_paraphrases_transfer_to_git():
    from scripts.research.field_cpu.config_requests import prepare
    from scripts.research.field_cpu.contract_eval import fixture
    from scripts.research.field_cpu.git_config_plan import REVIEW, git, head, propose, repository
    from scripts.research.field_cpu.git_discovery import discover

    examples = EXAMPLES
    for phrase, explanation in (
        ("switch from cache to disk", "rename cache to disk"),
        ("get rid of trace", "remove trace"),
        ("make 12 the value of workers", "set workers to 12"),
    ):
        with pytest.raises(ValueError):
            interpret(train(examples), phrase)
        examples = teach(examples, phrase, explanation)

    case = ("backend", "queue", "logging", "threads", "16")
    instruction = ("get rid of logging, make 16 the value of threads "
                   "and switch from backend to queue")
    _, options = discover()
    slots, ids, verify = prepare(train(examples), instruction,
                                 [fixture(case, i) for i in range(2)], options)
    for i in range(2, 5):
        with repository(fixture(case, i)) as root:
            assert propose(root, head(root), slots, ids, verifier=verify) == "created"
            assert git(root, "show", REVIEW+":service.conf").stdout == fixture(case, i, True)
