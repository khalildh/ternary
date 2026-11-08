"""Offline allocation inventory; mmap headers only, no model or GPU allocation.

Python is used by this inspection harness for NumPy mmap metadata. This does not
select actors, run circuits, or estimate Metal driver/system memory consumption.
"""
import json
from pathlib import Path
import sys

import numpy as np

from ternary.paths import BUILD
from tfs.native import file_sha256


def engine_inventory(path):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    assert a.ndim == 1 and a.dtype == np.int64 and len(a) >= 32
    version, wires, heads, outputs, cache = (int(a[i]) for i in (0, 1, 3, 19, 20))
    assert version in (1, 2) and min(wires, heads, outputs, cache) >= 0
    buffers = dict(x=wires*8, cache=max(cache, 1)*8, output=outputs*8,
                   pages=heads*8, clock=16)
    return dict(file=str(path), capacity=int(a[8]), buffers=buffers,
                private_engine_bytes=sum(buffers.values()),
                immutable_tensor_bytes=int(a.nbytes), file_bytes=path.stat().st_size)


def inventory(bundle, slots=8):
    bundle = Path(bundle)
    assert slots >= 1
    names = (bundle/'component_files.txt').read_text().splitlines()
    assert names and len(names) == len(set(names))
    engines = [dict(name=name, **engine_inventory(bundle/name)) for name in names]
    cache = sum(e['buffers']['cache'] for e in engines)
    private = sum(e['private_engine_bytes'] for e in engines)
    return dict(version=1, scope='component-engine tensor lower bound, not RSS or total GPU memory',
                bundle=str(bundle), manifest_sha256=file_sha256(bundle/'manifest.json'),
                namespace_slots=slots, components=len(engines), engines=engines,
                per_context_component_cache_bytes=cache,
                per_context_component_engine_bytes=private,
                shared_component_immutable_tensor_bytes=sum(e['immutable_tensor_bytes'] for e in engines),
                live_contexts=[dict(actors=n, component_cache_bytes=n*cache,
                                    component_engine_bytes=n*private) for n in sorted(set((1, min(2, slots), slots)))],
                exclusions=['model and decoder KV/numeric buffers', 'auxiliary Session2/FS/controller graphs',
                            'codec and composition immutable tensors', 'private binding tensors',
                            'isolation snapshots and audit tapes', 'allocator and Metal driver overhead'],
                allocation='one root Session2 plus private contexts only for started actors; immutable graphs shared',
                status='offline preflight only; GPU memory floor remains authoritative')


if __name__ == '__main__':
    bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else BUILD/'stage1/local_native_v3_runtime'
    report = inventory(bundle)
    print(json.dumps(report, indent=2))
