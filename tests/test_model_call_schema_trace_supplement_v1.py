from scripts.model_call_schema_trace_supplement_v1 import raw_map


def test_correct_leading_map_does_not_require_correct_surrounding_format():
    r = raw_map('<|act_call|>{"a":16,"b":284,"c":10} and more text', [16, 284, 10], True)
    assert r['unique_field_map_exact'] and r['raw_all_values_present']


def test_duplicate_fields_are_preserved_in_raw_occurrences_not_validated():
    r = raw_map('{"tool":"sort","arguments":{"a":7,"b":792,"c":8,"a":7}}', [7, 792, 8, 9, 5])
    assert r['duplicate_keys'] == ['a'] and not r['unique_field_map_exact']
    assert r['raw_missing_values'] == [5, 9] and r['raw_extra_values'] == [7]


def test_does_not_search_later_corrected_objects():
    r = raw_map('{} then {"a":2,"b":3}', [2, 3], True)
    assert not r['unique_field_map_exact'] and r['raw_missing_values'] == [2, 3]
