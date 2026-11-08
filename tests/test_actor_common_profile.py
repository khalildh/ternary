from tfs.act_rt import calc_tool, tool_id
from tfs.actor_common_profile import PROFILE, definitions, public_listing


def test_native_fs_definitions_are_versioned_and_legacy_calc_identity_is_exact():
    records = definitions()
    assert PROFILE == 'fs64-common-v1'
    assert [row['name'] for row in records] == ['fs.write', 'fs.read', 'fs.list', 'fs.delete', 'calc']
    assert [row['binding']['operation'] for row in records] == [0, 1, 2, 3, -1]
    assert all(PROFILE in row['description'] and 'in-memory' in row['description'] for row in records[:4])
    assert records[-1]['id'] == tool_id(calc_tool())
    assert records[-1]['binding'] == {'capability': 1, 'operation': -1, 'operation_field': 'op'}
    listing = public_listing()
    assert all(set(row) == {'id', 'name', 'description', 'input_schema', 'returns'} for row in listing)
    assert [row['id'] for row in listing] == [row['id'] for row in records]
