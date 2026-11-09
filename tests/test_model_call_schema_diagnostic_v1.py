from scripts.model_call_schema_diagnostic_v1 import POLICIES, PLACEHOLDER, CONCRETE, select_cases
from scripts.model_call_schema_metrics_v1 import analyze_frame, attempted_frames, operand_metrics, strict_json, valid_schema


def test_invalid_tool_does_not_conceal_complete_operands():
    r = analyze_frame('{"tool":NAME,"arguments":{"b":2,"a":9,"c":5}}', [9, 2, 5])
    assert r['NAME_derived'] and r['all_operands'] and r['arguments_exact']
    assert not r['json_valid'] and not r['schema_valid']


def test_extra_op_is_schema_error_not_omission():
    r = analyze_frame('{"tool":"sort","arguments":{"a":6,"b":3,"op":"add"}}', [6, 3])
    assert r['json_valid'] and r['all_operands'] and r['operand_multiset_exact']
    assert r['missing_operands'] == [] and r['extra_fields'] == ['op']
    assert not r['schema_valid'] and not r['arguments_exact']


def test_coverage_preserves_multiplicity_and_ignores_noninteger_fields():
    r = operand_metrics({'a': 6, 'b': '3', 'op': 'add'}, [6, 3])
    assert r['missing_operands'] == [3] and r['noninteger_operand_fields'] == ['b']
    assert not operand_metrics({'a': 2, 'b': 3}, [2, 2, 3])['all_operands']
    r = operand_metrics({'a': 2, 'b': 3, 'c': 9}, [2, 3])
    assert r['all_operands'] and not r['operand_multiset_exact'] and r['extra_operands'] == [9]


def test_trailing_omission_is_measured_separately_from_format():
    r = analyze_frame('{"tool":"sort","arguments":{"a":8,"b":9,"c":10,"op":"add"}}', [8, 9, 10, 2])
    assert r['trailing_omission'] and r['missing_operands'] == [2]
    assert not r['schema_valid'] and not r['all_operands']
    r = operand_metrics({'a': 8, 'b': 8, 'c': 5}, [8, 21, 5, 8, 23])
    assert r['three_of_long_list'] and not r['trailing_omission']
    assert r['missing_operands'] == [21, 23]


def test_duplicate_fields_and_boolean_operands_are_not_valid_calls():
    assert strict_json('{"a":2,"a":3}')[1] is not None
    assert not valid_schema({'tool': 'sort', 'arguments': {'a': True, 'b': 2}})
    assert not valid_schema({'tool': 'sort', 'arguments': {'a': 2, 'c': 3}})


def test_nested_and_unclosed_attempts_are_not_dropped():
    frames, orphan = attempted_frames([(10, 1), (1, 2), (10, 3), (2, 4), (11, 5), (11, 6), (10, 7)], 10, 11, lambda ids: ''.join(map(str, ids)), [2, 3])
    assert len(frames) == 3 and [r['closed'] for r in frames] == [False, True, False]
    assert orphan == 1


def test_probe_has_bare_example_and_matched_chain_policies_only_change_example():
    assert POLICIES['placeholder_chain'].replace(PLACEHOLDER, CONCRETE) == POLICIES['concrete_chain']
    assert '<|act_call|>' not in POLICIES['arguments_only']
    assert 'Argument object format: {"a":0,"b":1}' in POLICIES['arguments_only']


def test_fresh_long_lists_make_three_operand_truncation_wrong():
    rows = select_cases(set(), set())
    assert len(rows) == 8
    assert len({tuple(sorted(r['values'])) for r in rows}) == 8
    for r in rows:
        assert 0 not in r['values'] and 1 not in r['values']
        assert len(','.join(map(str, r['values']))) <= 11
        if r['length'] > 3: assert sum(sorted(r['values'][:3])[:2]) * r['factor'] != r['answer']
