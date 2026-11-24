"""Offline immutable definitions for the separately versioned common profile.

These declarations do not enable CALL, advertise runtime support or execute any
tool. Actual parser/adapter/Session2/result/controller binding is proved separately.
"""
from .actor_registry import definition

PROFILE = 'fs64-common-v1'


def definitions():
    fs = [
        ('write', {'path': 'str', 'text': 'str'},
         'actor-private in-memory filesystem; exact UTF8 path1..64 bytes and text0..512 bytes; '
         '32 lifetime slots; returns new:N or ok:N; fs64-common-v1'),
        ('read', {'path': 'str'},
         'actor-private in-memory filesystem; exact UTF8 path1..64 bytes; '
         'returns exact contents including empty, or not_found; fs64-common-v1'),
        ('list', {},
         'actor-private in-memory filesystem; returns alive-slot-order JSON index/path records; '
         'exact UTF8, quote/backslash/control bytes escaped, result_budget on overflow; fs64-common-v1'),
        ('delete', {'path': 'str'},
         'actor-private in-memory filesystem; exact UTF8 path1..64 bytes; '
         'returns deleted:N or not_found, lifetime slot retained; fs64-common-v1'),
    ]
    records = [definition('fs.'+name, description, params, 'str', 0, operation=op)
               for op, (name, params, description) in enumerate(fs)]
    # This exact legacy metadata preserves PR285 calc_tool's stable ID. Its
    # common result body was decimal text despite the declared "int" return.
    records.append(definition('calc', 'exact integer arithmetic (the calculator spec)',
                              {'a': 'int', 'op': 'enum:add|sub|mul|div', 'b': 'int'}, 'int',
                              1, -1, operation_field='op'))
    return records


def public_listing(records=None):
    return [{key: row[key] for key in ('id', 'name', 'description', 'input_schema', 'returns')}
            for row in (definitions() if records is None else records)]
