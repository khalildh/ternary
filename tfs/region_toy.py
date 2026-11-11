"""Reproduce the CPU-only region experiment, one heavy job at a time.

python -m tfs.region_toy --out build/region_toy_repro
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ternary.paths import ROOT
from . import region_data as D
from .region import export
from .region_eval import evaluate, aligned_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'build/region_toy')
    p.add_argument('--tokens', type=int, default=1_500_000)
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists():
        p.error('use a fresh --out directory; existing runs are never overwritten')
    if a.tokens <= 0:
        p.error('--tokens must be positive')
    os.environ.update(TERN_DEVICE='cpu', TERN_NO_GPU='1', TERN_THREADS='2',
                      OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')
    manifest = D.build(out / 'data')
    export(out / 'nets')
    binary = out / 'hybrid_int_train'
    subprocess.run([sys.executable, '-m', 'tern.compiler', 'examples/hybrid_int_train.tern',
                    '-o', str(binary)], cwd=ROOT, check=True)
    command = [str(binary), 'train', str(out / 'trained'), f'data={out / "data"}',
               f'sources={out / "data"}:1', 'source_starts=1', f'vocab={D.V}',
               'dim=128', 'layers=4', 'heads=4', 'ffn_dk=8', 'batch=16', 'seq=32',
               f'tokens={a.tokens}', 'eval_tokens=2048', 'ckpt_every=500']
    start = time.monotonic()
    with (out / 'train.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    seconds = time.monotonic() - start
    step = sorted((out / 'trained').glob('step_*'))[-1]
    result = evaluate(step, out / 'nets')
    result['aligned_validation'] = aligned_loss(step, out / 'data')
    result['training'] = dict(command=command, seconds=seconds, requested_input_positions=a.tokens,
                              cpu_threads=2, corpus=manifest['stats'],
                              binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (out / 'evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    main()
