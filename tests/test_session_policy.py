import pytest

from scripts.research.field_cpu.sqlite_session import evaluate
from tfs.hidden_filter import infer
from tfs.session_policy import compile_policy, run
from tfs.tensor_recurrence import Graph


def counter(sequence):
    value = 0
    out = []
    for symbol in sequence:
        if symbol == 0:
            value = min(3, value+1)
        out.append(value if symbol in (0, 1) else 0)
    return bytes(out)


@pytest.fixture()
def model():
    return infer(bytes(range(3)), counter, [bytes([0]*5+[1])])


def test_unknown_initial_state_after_reload(model, tmp_path):
    compile_policy(model, b"\x00", b"\x01").save(tmp_path / "session")
    graph = Graph.load(tmp_path / "session")
    history = bytearray([0])
    def call(slot):
        history.append(slot)
        return counter(history)[-1]

    assert run(graph, call, [3], budget=1) == ("budget", [(0, 2)])
    assert run(graph, call, [3], budget=1) == ("done", [(0, 1)])
    assert run(graph, call, [1]) == ("unresolved", [])
    assert run(graph, call, [3], budget=0) == ("done", [])


def test_no_mutation_with_unknown_or_ambiguous_readings(model):
    for sensor, reply in [(1, 7), (1, None), (2, 0)]:
        calls = []
        def call(slot):
            calls.append(slot)
            return reply
        policy = compile_policy(model, bytes([0]), bytes([sensor]))
        assert run(policy, call, [0]) == ("unresolved", [])
        assert calls == [sensor]


def test_invalid_interfaces(model):
    with pytest.raises(ValueError, match="read-only"):
        compile_policy(model, bytes([1]), bytes([0]))
    with pytest.raises(ValueError, match="unknown"):
        compile_policy(model, bytes([9]), bytes([1]))
    graph = compile_policy(model, bytes([0]), bytes([1]))
    for target in ([], [1, 2], [-1], [0.1]):
        with pytest.raises(ValueError):
            run(graph, lambda _: pytest.fail("unexpected call"), target)


def test_sqlite_session_recovery():
    report = evaluate()
    assert report["model"]["states"] == 20
    clean, replay, recovery = (report["results"][k] for k in ("clean", "replay", "rollback"))
    assert clean["correct"] == recovery["correct"] == 80
    assert replay["injected"] == recovery["injected"] == 48
    assert replay["correct"] == 38
    assert recovery["longest"] == 5
