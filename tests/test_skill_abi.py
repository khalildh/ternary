"""Offline captured-wire checks for the shared two-phase skill ABI."""
from pathlib import Path
import pytest
from tfs import skill_abi as A


def test_cross_language_schema_and_source_roles_are_pinned():
    source = Path(__file__).resolve().parents[1] / 'examples/skill_abi.tern'
    assert source.read_text() == A.tern_module()
    assert len(A.schema_sha256()) == 64
    assert int(A.SourceRole.CAPABILITY_RESULT) == 7
    assert A.EVENT_INDEX['next_field_mode'] == 7
    A.validate_preview([0, 1], [-1, 2], 2)
    with pytest.raises(ValueError, match='one-hot'):
        A.validate_preview([1, 1], [0, 0], 2)


def test_budget_grant_must_precede_a_native_acceptance():
    event = [1, 2, 41, -1, 0, 0, 1, 1, 41, -1, -1, 0]
    assert A.validate_event(event, 3, 4, role=A.SourceRole.MODEL,
                            grant=[0, 1, 0], tickets=[-1, 41, -1])['accepted_ticket'] == 41
    with pytest.raises(ValueError, match='granted ticket'):
        A.validate_event(event, 3, 4, role=A.SourceRole.MODEL,
                         grant=[0, 0, 0], tickets=[-1, -1, -1])
    for role in A.SourceRole:
        if role != A.SourceRole.MODEL:
            with pytest.raises(ValueError, match='non-model'):
                A.validate_event(event, 3, 4, role=role, grant=[0, 1, 0], tickets=[-1, 41, -1])


def test_literal_and_forced_results_cannot_enable_actor_interception():
    event = [-1, -1, -1, -1, 0, 0, 0, int(A.FieldMode.LITERAL), 7, -1, -1, 0]
    A.validate_event(event, 3, 4, role=A.SourceRole.MODEL)
    event[-1] = 1
    with pytest.raises(ValueError, match='interception'):
        A.validate_event(event, 3, 4, role=A.SourceRole.MODEL)
    event[-1] = 0
    event[9:11] = [1, 2]
    with pytest.raises(ValueError, match='escaped'):
        A.validate_event(event, 3, 4, role=A.SourceRole.SKILL_FORCED)


def test_control_and_terminal_records_do_not_carry_stale_ownership():
    A.validate_event(list(A.EMPTY_EVENT), 3, 4, role=A.SourceRole.MODEL)
    event = list(A.EMPTY_EVENT); event[6] = 1
    with pytest.raises(ValueError, match='retains'):
        A.validate_event(event, 3, 4, role=A.SourceRole.MODEL)
    event = list(A.EMPTY_EVENT); event[3:6] = [1, int(A.TerminalStatus.ERROR), 0]
    with pytest.raises(ValueError, match='error code'):
        A.validate_event(event, 3, 4, role=A.SourceRole.SKILL_FORCED)
