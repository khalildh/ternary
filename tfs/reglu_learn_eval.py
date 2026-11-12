"""Measure the ReGLU training circuit (tfs/reglu_learn.py, docs/reglu_learn.md): exactness after k steps over seeds,
gate counts by kind and by stage, state bytes, step time, across sizes; and export one step for wire_stark's per-tick
prover.

    uv run python -m tfs.reglu_learn_eval scale [--sizes 4,8,16,32] [--T 4] [--steps 12] [--seeds 3] [--out F.json]
    uv run python -m tfs.reglu_learn_eval export [--d 16] [--T 4] [--steps 3] [--out build/reglu_learn/d16]
    uv run python -m tfs.reglu_learn_eval trace [--d 16] [--T 4] [--steps 12] [--seed 0]

`export` writes PROG.rprog (the program in the prover's format, tfs/reglu_stark_export.py) and PROG.states (S_0..S_k:
S_s is the state with batch s already in its slot; the last row is S_k as the circuit wrote it, with batch k-1 still
in the slot); `trace` runs the attribution of one weight's change (docs/reglu_learn.md, "Tracing a weight's change").

Python, not tern: it drives the Python lowering, its C evaluator and the Rust prover's file formats.
"""
import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
import numpy as np
from ternary.paths import ROOT
from . import reglu_learn as L


def exact(net, cfg, seeds, steps):
    """Circuit vs spec, every state port and observer after every step; returns (pairs checked, flips per seed)."""
    pairs, flips = 0, []
    for seed in range(seeds):
        W0, batches = L.make_task(cfg, seed, steps)
        spec = L.run_spec(cfg, W0, batches)
        states, outs = L.run_circuit(net, cfg, W0, batches)
        for i, sp in enumerate(spec):
            cs = L.circuit_state(net, states[i + 1])
            for key, v in sp['state'].items():
                if not np.array_equal(np.asarray(v), np.asarray(cs[key])):
                    raise AssertionError(f'seed {seed} step {i + 1}: {key} differs')
            for name in ('logits', 'dlogits', 'G', 'qw', 'qe', 'dx'):
                if not np.array_equal(L.read(net, outs[i], name), sp[name]):
                    raise AssertionError(f'seed {seed} step {i + 1}: {name} differs')
            pairs += 1
        flips.append([s['flips'] for s in spec])
    return pairs, flips


def scale(sizes, T, steps, seeds):
    rows = []
    for d in sizes:
        cfg = L.Config(m=d, n=d, T=T)
        t0 = time.time()
        stages = {}
        net = L.build(cfg, stages)
        tb = time.time() - t0
        W0, batches = L.make_task(cfg, 0, 3)
        flat = L.put_batch(net, L.initial_flat(net, cfg, W0), *batches[0])
        net.step(flat)
        t0 = time.perf_counter()
        for _ in range(5):
            net.step(flat)
        tstep = (time.perf_counter() - t0) / 5
        pairs, flips = exact(net, cfg, seeds, steps)
        p = net.program
        row = dict(d=d, T=T, weights=d * d, gates=L.gate_kinds(net), stages=L.stage_counts(net, stages),
                   state_bytes=L.state_bytes(cfg), program_mib=round(sum(a.nbytes for a in p.values()) / 2**20, 2),
                   build_s=round(tb, 2), step_ms=round(1000 * tstep, 2), exact_pairs=pairs, seeds=seeds, steps=steps,
                   flips=flips)
        row['gates_per_weight'] = round(row['gates']['total'] / (d * d), 1)
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def program_sha(net):
    h = hashlib.sha256()
    for k in net.ORDER:
        h.update(np.ascontiguousarray(net.program[k], np.int64).tobytes())
    return h.hexdigest()


def write_states(path, states):
    states = np.stack(states)
    with Path(path).open('wb') as f:
        f.write(b'RGLUSTS1' + struct.pack('<QQ', states.shape[1], states.shape[0]))
        f.write(states.astype('<i8').tobytes())


def export(d, T, steps, out, seed=0):
    """The program and a run's states for the prover. The batch is written by the host between ticks, so a proof of
    tick s is a proof from S_s (batch s in the slot) to the raw output of tick s; the chain S_s -> S_{s+1} of the
    states file would differ in the batch slot, so each tick's states go to a file of their own (s.states: two
    rows, the input and the raw output)."""
    from .packed_reglu import PackedNetwork, pack
    from .reglu_stark_export import write_program
    cfg = L.Config(m=d, n=d, T=T)
    net = L.build(cfg)
    packed = PackedNetwork(pack(net))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sha = write_program(packed, out.with_suffix('.rprog'))
    W0, batches = L.make_task(cfg, seed, steps)
    states, outs = L.run_circuit(net, cfg, W0, batches)
    spec = L.run_spec(cfg, W0, batches)
    files = []
    for s in range(steps):
        raw = packed.step(states[s])[:len(states[s])]
        assert np.array_equal(raw, outs[s][:len(states[s])])
        cs = L.circuit_state(net, raw)
        assert all(np.array_equal(np.asarray(v), np.asarray(cs[k])) for k, v in spec[s]['state'].items())
        write_states(out / f'tick{s}.states', [states[s], raw])
        files.append(str(out / f'tick{s}.states'))
    info = dict(program=str(out.with_suffix('.rprog')), rprog_sha256=sha, program_sha256=program_sha(net),
                gates=L.gate_kinds(net), state_values=len(states[0]), states=files, config=net.meta['config'],
                layout=net.layout)
    (out / 'export.json').write_text(json.dumps(info, indent=1) + '\n')
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('scale', 'export', 'trace'))
    ap.add_argument('--sizes', default='4,8,16,32')
    ap.add_argument('--d', type=int, default=16)
    ap.add_argument('--T', type=int, default=4)
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    if a.action == 'scale':
        rows = scale([int(x) for x in a.sizes.split(',')], a.T, a.steps, a.seeds)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rows, indent=1) + '\n')
    elif a.action == 'export':
        info = export(a.d, a.T, a.steps, a.out or ROOT / 'build' / 'reglu_learn' / f'd{a.d}', a.seed)
        print(json.dumps({k: v for k, v in info.items() if k != 'layout'}))
    else:
        from .reglu_learn_trace import trace
        print(json.dumps(trace(a.d, a.T, a.steps, a.seed), indent=1))


if __name__ == '__main__':
    main()
