import json

import numpy as np
import pytest

from scripts.research_actors.preflight_native_actor import engine_inventory, inventory


def test_component_cache_inventory_counts_live_contexts_and_shared_weights(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'version': 2}))
    (tmp_path/'component_files.txt').write_text('fs.npy\nsha.npy\n')
    for name, cache in [('fs', 100), ('sha', 0)]:
        a = np.zeros(32, np.int64)
        a[[0, 1, 3, 8, 19, 20]] = [2, 5, 2, 1024, 3, cache]
        np.save(tmp_path/(name+'.npy'), a)
    report = inventory(tmp_path)
    assert report['per_context_component_cache_bytes'] == 808  # zero-head engine allocates one cache cell
    assert report['per_context_component_engine_bytes'] == 1000
    assert [x['component_cache_bytes'] for x in report['live_contexts']] == [808, 1616, 6464]
    assert report['shared_component_immutable_tensor_bytes'] == 512
    assert report['namespace_slots'] == 8


def test_reject_malformed_native_header(tmp_path):
    path = tmp_path/'bad.npy'
    np.save(path, np.zeros(31, np.int64))
    with pytest.raises(AssertionError):
        engine_inventory(path)
