"""Separate transition learning from task-only training of the reset codec."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.learned_reset import LearnedResetTrainer, dataset, evaluate
from triadic.step_loops import integer_matmuls, state_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--pretrain', type=int, default=2000)
    p.add_argument('--reset-steps', type=int, default=2000)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    tr = LearnedResetTrainer(a.seed, steps=a.pretrain, mode='internal')
    node, obs, targets, color, shape = dataset(a.seed)
    rng = np.random.default_rng(9000+a.seed)
    history = []
    begin = time.perf_counter()
    with integer_matmuls():
        for step in range(a.pretrain):
            ix = rng.permutation(32)
            info = tr.train_trace(node[ix], targets[:, ix], obs[ix])
            if step == 0 or (step+1) % 100 == 0:
                row = dict(phase='internal', step=step+1, loss=info['loss']/info['targets']/65536,
                           seconds=time.perf_counter()-begin)
                history.append(row); print(json.dumps(row), flush=True)
        initial = evaluate(tr, node, obs, targets)
        print(json.dumps(dict(pretrained={m:r['correct'] for m,r in initial.items()})), flush=True)
        frozen = {n:v.copy() for n,v in tr.params().items() if not n.startswith(('0.qkv', '0.o'))}
        tr.shared |= {'0.xy', '0.C', '0.gm'}
        tr.mode, tr.steps, tr.t = 'learned', a.reset_steps, 0
        tr.lr //= 4
        for step in range(a.reset_steps):
            ix = rng.permutation(32)
            info = tr.train_trace(node[ix], targets[:, ix], obs[ix])
            if step == 0 or (step+1) % 100 == 0:
                row = dict(phase='reset_only', step=step+1, loss=info['loss']/info['targets']/65536,
                           seconds=time.perf_counter()-begin)
                history.append(row); print(json.dumps(row), flush=True)
        for n,v in frozen.items():
            np.testing.assert_array_equal(v, tr.params()[n])
        before = state_hash(tr)
        results = evaluate(tr, node, obs, targets)
        assert before == state_hash(tr)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out.with_suffix('.npz'), **tr.params())
    sources = ['triadic/learned_reset.py', 'triadic/learned_reset_staged.py']
    record = dict(seed=a.seed, pretrain_steps=a.pretrain, reset_steps=a.reset_steps, history=history,
                  initial=initial, results=results, frozen_transition_weights=True,
                  supervision='node decisions only in both phases; no color/shape/code/reconstruction targets',
                  reset='own predicted node plus one learned sign bit; identity STE', arithmetic='integer CPU',
                  node=node.tolist(), color=color.tolist(), shape=shape.tolist(), targets=targets.T.tolist(),
                  state_sha256=before,
                  source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in sources})
    a.out.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({m:(r['correct'],r['delayed_correct'],r['swapped_target_correct'])
                      for m,r in results.items()}), flush=True)


if __name__ == '__main__':
    main()
