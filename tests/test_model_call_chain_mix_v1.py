from scripts.model_call_chain_mix_v1 import numeric_operands


def test_replay_numeric_exclusions_ignore_operation_and_operand_order():
    schema = {'tools': [{'kind': 'calc', 'lo': 100}, {'kind': 'sort', 'lo': 200}]}
    tokens = [0, 100, 108, 103, 107, 109, 105, 4, 201, 212, 208, 211, 208, 212, 210]
    assert numeric_operands(tokens, schema) == ({(2, 13)}, {(0, 1, 1)})
    assert numeric_operands([100, 108, 103, 107], schema) == (set(), set())
    assert numeric_operands([200, 212, 208], schema) == (set(), set())
