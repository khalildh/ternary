"""Train the 128-node structured toy and evaluate 1,000-step feedback variants."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.step_loops import structured_batch, state_hash
from triadic.hybrid_step_loops import HybridTrainer
from triadic.query_loop import query_logits
from triadic.sparse_integer import sparse_integer_matmuls
from triadic.step_loops_run import signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant', choices=['block', 'onehop'], required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    k = 4 if a.variant == 'block' else 1
    tr = HybridTrainer(a.seed, names=128, iterations=k, steps=a.steps)
    rng = np.random.default_rng(913572)
    batches = [structured_batch(rng, names=128, dim=256, iterations=1000) for _ in range(64)]
    test_ids = {signature(g, s) for _, _, _, gs, ss in batches for g, s in zip(gs, ss)}
    inputs = hashlib.sha256()
    for x, *_ in batches:
        inputs.update(x.astype('<i8').tobytes())
    train_rng = np.random.default_rng(10000+a.seed)
    train_hash = hashlib.sha256()
    seen, history = set(), []
    start = time.perf_counter()
    with sparse_integer_matmuls() as ops:
        for step in range(a.steps):
            x, y, z, gs, ss = structured_batch(train_rng, names=128, dim=256, iterations=k)
            train_hash.update(x.astype('<i8').tobytes())
            for g, s in zip(gs, ss):
                key = signature(g, s)
                assert key not in test_ids, 'training/evaluation overlap'
                seen.add(key)
            info = tr.train_trace(x, y, z)
            if step == 0 or (step+1) % 100 == 0 or step+1 == a.steps:
                x0, y0, z0, _, _ = batches[0]
                pred = query_logits(tr, x0, z0, depth=12, interval=1 if k == 1 else 0).argmax(-1)
                expected = y0[:12].reshape(12, 8, 129)[:, :, -1]
                row = dict(step=step+1, loss_nats=info['loss']/info['targets']/65536,
                           probe_correct=(pred == expected).sum(axis=1).tolist(),
                           seconds=time.perf_counter()-start)
                history.append(row)
                print(json.dumps(dict(variant=a.variant, seed=a.seed, training=row)), flush=True)
        training_seconds = time.perf_counter()-start
        checkpoint = a.out.with_suffix('.npz')
        np.savez(checkpoint, **tr.params())
        before = state_hash(tr)
        # Check the final checkpoint against full reference logits before long evaluation.
        x, y, z, _, _ = batches[0]
        old_k = tr.iterations
        for interval in (0, 1, 8):
            tr.iterations = 12
            tr.reset_interval = interval
            f = tr.forward_trace(x, y[:12], z)
            expected = np.stack([h['logits'].reshape(8, 129, 128)[:, -1] for h in f['heads']])
            np.testing.assert_array_equal(query_logits(tr, x, z, depth=12, interval=interval), expected)
        tr.iterations, tr.reset_interval = old_k, 0
        results = []
        for interval in ((0, 1, 2, 4, 8) if k == 4 else (1,)):
            correct = np.zeros(1000, np.int64)
            trajectory = {d: 0 for d in (1, 4, 12, 100, 1000)}
            first_failure = {}
            begin = time.perf_counter()
            for batch, (x, y, z, _, _) in enumerate(batches):
                pred = query_logits(tr, x, z, depth=1000, interval=interval).argmax(-1)
                right = pred == y.reshape(1000, 8, 129)[:, :, -1]
                correct += right.sum(axis=1)
                for d in trajectory:
                    trajectory[d] += int(right[:d].all(axis=0).sum())
                for j in range(8):
                    failures = np.flatnonzero(~right[:, j])
                    if len(failures):
                        key = str(int(failures[0])+1)
                        first_failure[key] = first_failure.get(key, 0)+1
                if (batch+1) % 16 == 0:
                    print(json.dumps(dict(seed=a.seed, variant=a.variant, interval=interval,
                                          evaluated_cases=(batch+1)*8)), flush=True)
            assert state_hash(tr) == before, 'inference changed checkpoint'
            row = dict(reset_interval=interval, examples=512, depth=1000,
                       per_step_correct=correct.tolist(), trajectory_correct=trajectory,
                       first_failure=first_failure, seconds=time.perf_counter()-begin)
            results.append(row)
            print(json.dumps(dict(seed=a.seed, variant=a.variant, interval=interval,
                                  final_correct=int(correct[-1]), trajectory_correct=trajectory)), flush=True)
        counts = dict(ops)
    root = Path(__file__).resolve().parents[1]
    sources = ['triadic/large_graph_run.py', 'triadic/query_loop.py', 'triadic/sparse_integer.py',
               'triadic/step_loops.py', 'triadic/hybrid_step_loops.py', 'tern/intref_hybrid.py']
    result = dict(seed=a.seed, variant=a.variant, names=128, dim=256, width=16, batch=8,
                  training_steps=a.steps, training_hops=k, alpha_q16=tr.alpha, history=history,
                  training_seconds=training_seconds, input_sha256=inputs.hexdigest(),
                  training_input_sha256=train_hash.hexdigest(), overlap=0,
                  distinct_training_examples=len(seen), evaluation_examples=len(test_ids),
                  arithmetic='int64 CPU; sparse products exact against dense integer reference',
                  evaluation='cached fixed-memory K/V; query-row execution; full-logit parity checked',
                  source_sha256={n: hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sources},
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  integer_operations=counts, results=results)
    a.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
