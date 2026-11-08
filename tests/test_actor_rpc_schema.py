"""Pinned offline body vectors exercise endian/canonical kind constraints."""
import hashlib
import json
import struct

from ternary.paths import ROOT
from tfs.actor_rpc_schema import HEADER as H,schema,vectors


def test_pinned_vectors_preserve_exact_bytes_and_per_kind_zero_cells():
    data=vectors()
    assert json.loads((ROOT/'tests/fixtures/actor_rpc_tokens_v1_vectors.json').read_text())==data
    assert json.loads((ROOT/'docs/actor_rpc_tokens_v1_proposal.json').read_text())==schema()
    for case in data['cases']:
        body=bytes.fromhex(case['body_hex'])
        assert len(body)==320+8*len(case['tokens'])==case['body_bytes']
        cells=struct.unpack('<'+'q'*(len(body)//8),body)
        assert list(cells[:40])==case['cells'] and list(cells[40:])==case['tokens']
        assert hashlib.sha256(body).hexdigest()==case['body_sha256']
        assert all(0<=value<=4294967295 for value in cells)
        assert all(0<=token<data['pinned_vocabulary'] for token in case['tokens'])
        if case['name']!='REQUEST':
            assert all(cells[H[name]]==0 for name in ['depth','remaining_ticks','max_model_work','max_response_tokens'])
        if case['name'] not in ['REQUEST','OK']:assert cells[H['token_count']]==0
        # Exact LE digest chunks; no signed32 truncation or swapped digest order.
        raw=b''.join(int(limb).to_bytes(4,'little') for limb in cells[H['callee_package_id0']:H['callee_package_id0']+8])
        assert raw.hex()==data['fixture_callee_package_id']
    assert data['fixture_only'] is True and data['live_binding'] is False
