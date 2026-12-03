"""Rebuild all three shipped programs and their provenance from the trained toy.

Uses the default arithmetic exporter. Publication is a separate explicit action;
this command only writes local artifacts and a candidate release manifest.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from ternary.paths import ROOT
from .arithmetic_circuits import export, load
from .reglu_lens import rebuild, write_provenance, source
from .lower_reglu import lower
from .packed_reglu import PackedNetwork, pack, unpack, save, program_digest
from .reglu_weights import _sha256, WEIGHTS


def build(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    export(out/'arithmetic')
    os.environ['REGLU_LENS_ARITHMETIC'] = str(out/'arithmetic')
    historical = json.loads((WEIGHTS/'manifest-round40.json').read_text())
    import hashlib
    checkpoint = hashlib.sha256(b''.join(p.name.encode()+p.read_bytes()
        for p in sorted(source('checkpoint').glob('*.npy')))).hexdigest()
    if checkpoint != historical['checkpoint_sha256']:
        raise ValueError('release must use the historical trained checkpoint')
    manifest = dict(format='packed-recurrent-reglu-v1', round32_input_bits=63,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        checkpoint_sha256=checkpoint, artifacts={})
    sources = ['examples/wire/arithmetic_net.tern','tfs/arithmetic_circuits.py',
        'tfs/lower_arithmetic.py','tfs/lower_reglu.py','tfs/reglu_lens.py','tfs/reglu_release.py']
    manifest['build_sources'] = {p:_sha256(ROOT/p) for p in sources}
    for mode in ('inline','token','zero'):
        print('BUILD', mode, flush=True)
        base, arith, labels = rebuild(mode)
        base.save(out/'graphs'/mode)
        arith.save(out/'arithmetic-graphs'/mode)
        prov = {}
        net = lower(arith, load(out/'arithmetic')['div63'].program, progress=True, provenance=prov)
        net.meta['round32_input_bits'] = 63
        packed = PackedNetwork(pack(net))
        path = out/(mode+'.npz'); save(packed, path)
        restored = unpack(PackedNetwork.load(path))
        for key, value in net.program.items():
            np.testing.assert_array_equal(value, restored.program[key])
        for key, value in net.initial.items():
            np.testing.assert_array_equal(value, restored.initial[key])
        digest = program_digest(restored)
        if mode == 'inline':
            tested = json.loads((ROOT/'docs/results/round63_interventions/summary.json').read_text())
            if digest != tested['artifact']['program_sha256']:
                raise ValueError('default inline program differs from the validated 63-bit replay')
        write_provenance(net, arith, labels, prov, out/'provenance'/mode,
                         mode=mode, expected_digest=digest)
        manifest['artifacts'][mode] = dict(file=path.name, sha256=_sha256(path), bytes=path.stat().st_size,
            program_sha256=digest, roundtrip_arrays_exact=True,
            unpacked_array_bytes=sum(v.nbytes for v in net.program.values()),
            packed_array_bytes=sum(v.nbytes for v in packed.packed.values()),
            workspace_bytes=len(net.program['initial'])*8, scalar_gates=len(net.program['ow']),
            nonzero_coefficients=len(net.program['li'])+len(net.program['gi']))
        del net, packed, restored, prov, base, arith; gc.collect()
    # Bind the regenerated sidecars to the candidate manifest, including the two
    # controls. The unchanged sidecar arrays already passed the packed hash check.
    for mode, art in manifest['artifacts'].items():
        path = out/'provenance'/mode/'nodes.json'
        meta = json.loads(path.read_text())
        if meta['summary']['program_sha256'] != art['program_sha256']:
            raise ValueError('sidecar identity')
        meta['summary']['matches_manifest'] = True
        path.write_text(json.dumps(meta)+'\n')
        art['provenance'] = {name:dict(bytes=(path.parent/name).stat().st_size,
            sha256=_sha256(path.parent/name)) for name in ('nodes.json','provenance.npz')}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('RELEASE BUILD COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
