"""Export a packed recurrent ReGLU archive and one real run of it for wire_stark's per-tick proofs (docs/wire_stark.md,
"Per-tick proofs of the recurrent ReGLU toy").

    uv run python -m tfs.reglu_stark_export program [--mode inline] [--out build/reglu_stark/inline.rprog]
    uv run python -m tfs.reglu_stark_export run '["leaf",2,3,0]' [--mode inline] [--out build/reglu_stark/leaf.states]
    uv run python -m tfs.reglu_stark_export toy [--ticks 6] [--out build/reglu_stark/toy]   # a small test program

`program` writes the archive's arrays unchanged (uint32 wiring, one sign bit per edge, sparse int64 constants and initial
state) in a flat little-endian file the Rust prover reads, plus the state-port table (names, offsets, dtypes) and the
token constants the chain verifier needs to build S_0 from a prompt and read the answer from S_T. `run` executes one
conversation with IncrementalPackedNetwork (the executor the proofs are cross-checked against) and writes every
microtick's flat int64 state S_0 .. S_T, checking that each S_{t+1} is the raw output prefix of the step from S_t
(the Run shell's per-port dtype narrowing is lossless on this run).

Python, not tern: this is glue that reads the .npz (ZIP + NumPy) archives and drives the Python Run shell and its C
executor, none of which tern can load; the prover and verifier themselves are Rust (wire_stark/).
"""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
from ternary.paths import ROOT

MAGIC = b'RGLUPRG1'
DTYPES = {'bool': 0, 'int8': 1, 'int32': 2, 'int64': 3}


def archive(mode):
    from tfs import reglu_weights
    return reglu_weights.ensure(modes=[mode]) / f'{mode}.npz'


def write_program(net, path):
    p = net.packed
    out = bytearray(MAGIC)
    u64 = lambda v: out.extend(struct.pack('<Q', int(v)))
    def arr(a, dt):
        a = np.ascontiguousarray(a, dtype=dt)
        u64(len(a))
        out.extend(a.tobytes())
    u64(int(p['wire_count'][0]))
    for key, dt in (('fw', '<u4'), ('ow', '<u4'), ('lp', '<u4'), ('li', '<u4'), ('lc_sign', 'u1'), ('gp', '<u4'),
                    ('gi', '<u4'), ('gc_sign', 'u1'), ('yw', '<u4'), ('constant_index', '<u4'),
                    ('constant_value', '<i8'), ('state_index', '<u4'), ('state_value', '<i8')):
        arr(p[key], dt)
    u64(int(p['lc_length'][0]))
    u64(int(p['gc_length'][0]))
    # state ports: name, start, stop, dtype (the verifier builds S_0 from a prompt and reads the answer by name)
    u64(len(net.layout))
    for name, v in net.layout.items():
        b = name.encode()
        u64(len(b))
        out.extend(b)
        u64(v['start'])
        u64(v['stop'])
        u64(DTYPES[v['dtype']])
    from tfs import region_data as D
    for v in (net.meta.get('capacity', 0), net.meta.get('vocabulary', 0), net.meta.get('ticks_per_token', 1), D.PUBLISH, D.RET):
        u64(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    import hashlib
    return hashlib.sha256(bytes(out)).hexdigest()


def toy_network():
    """A small recurrent program from tfs/flat_reglu.py's Builder (products, shifts, int8 / bool casts, selects; the
    shifts and casts bring the 2^62 constants of the arithmetic circuits) with int32 / int64 / bool / int8 state
    ports: the fast test case for the per-tick prover (tests/test_reglu_stark.py)."""
    from tfs.flat_reglu import Builder, Network
    b = Builder()
    ports = (('x', 4, 'int32'), ('acc', 2, 'int64'), ('flag', 1, 'bool'), ('small', 3, 'int8'))
    n = sum(k for _, k, _ in ports)
    inp = b.allocate(n)
    x, acc, flag, small = inp[0:4], inp[4:6], inp[6:7], inp[7:10]
    s = b.reduce_sum(small, 0)
    x2 = b.cast(b.add(b.mul(x, b.const(3)), s), 'int8')
    prod = b.mul(x[:2], x[2:4])
    acc2 = b.shift(b.add(acc, b.select(flag, prod, b.neg(prod))), 1, rounded=True)
    flag2 = b.cast(b.sub(b.reduce_max(x2, 0), b.const(10)), bool)[None]
    small2 = b.cast(b.add(small, b.maximum(x2[:3], b.relu(x2[1:4]))), 'int8')
    obs = b.reduce_sum(acc2, 0)[None]
    prog = b.finish(inp, np.concatenate([x2, acc2, flag2, small2, obs]))
    layout, start = {}, 0
    for name, k, dt in ports:
        layout[name] = dict(start=start, stop=start + k, shape=[k], dtype=dt)
        start += k
    observers = {'sum': dict(start=n, stop=n + 1, shape=[1], dtype='int64')}
    initial = {'x': np.array([1, 2, 3, 4], np.int32), 'acc': np.array([5, -7], np.int64),
               'flag': np.array([1], bool), 'small': np.array([-3, 2, 100], np.int8)}
    meta = dict(capacity=0, vocabulary=0, ticks_per_token=1, mode='toy')
    return Network(prog, initial, layout, observers, meta)


def toy(out, ticks):
    from tfs.packed_reglu import PackedNetwork, pack
    net = PackedNetwork(pack(toy_network()))
    net.meta.setdefault('capacity', 0)
    write_program(net, out.with_suffix('.rprog'))
    flat = np.concatenate([np.asarray(v, np.int64).ravel() for v in net.initial.values()])
    states = [flat]
    for _ in range(ticks):
        states.append(net.step(states[-1])[:len(flat)].copy())
    states = np.stack(states)
    with out.with_suffix('.states').open('wb') as f:
        f.write(b'RGLUSTS1' + struct.pack('<QQ', states.shape[1], states.shape[0]))
        f.write(states.astype('<i8').tobytes())
    return states


def run_states(net, case):
    """Run one conversation; return the flat states S_0..S_T (int64, T+1 rows) and the run."""
    from tfs.recurrent_actor import Run
    from tfs.actor_mid_data import prompt
    states, outs = [], []
    step = net.step

    def recording(flat):
        states.append(np.array(flat, np.int64))
        out = step(flat)
        outs.append(out[:len(flat)].copy())
        return out
    net.step = recording
    r = Run(net)
    toks = prompt(case)
    r.run(toks, net.meta['capacity'])
    net.step = step
    final = np.concatenate([np.asarray(r.state[k], np.int64).ravel() for k in net.initial])
    states.append(final)
    for t in range(len(outs)):
        if not np.array_equal(outs[t], states[t + 1]):
            raise AssertionError(f'tick {t}: the fed-back state differs from the raw output prefix')
    return np.stack(states), r, toks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('program', 'run', 'toy'))
    ap.add_argument('case', nargs='?', default='["leaf",2,3,0]')
    ap.add_argument('--mode', default='inline')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--ticks', type=int, default=6)
    a = ap.parse_args()
    if a.action == 'toy':
        out = a.out or ROOT / 'build/reglu_stark/toy'
        states = toy(out, a.ticks)
        print(json.dumps(dict(program=str(out.with_suffix('.rprog')), states=str(out.with_suffix('.states')),
                              final=states[-1].tolist())))
        return
    from tfs.packed_reglu_fast import IncrementalPackedNetwork
    net = IncrementalPackedNetwork.load(archive(a.mode))
    if a.action == 'program':
        out = a.out or ROOT / 'build/reglu_stark' / f'{a.mode}.rprog'
        h = write_program(net, out)
        print(json.dumps(dict(path=str(out), bytes=out.stat().st_size, sha256=h)))
        return
    case = json.loads(a.case)
    states, r, toks = run_states(net, case)
    out = a.out or ROOT / 'build/reglu_stark' / f'{case[0]}.states'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('wb') as f:
        f.write(b'RGLUSTS1' + struct.pack('<QQ', states.shape[1], states.shape[0]))
        f.write(states.astype('<i8').tobytes())
    info = dict(path=str(out), case=case, prompt=toks, limit=net.meta['capacity'], ticks=r.ticks,
                answer=r.public_answer(), tokens=r.tokens, owners=r.owners)
    out.with_suffix('.json').write_text(json.dumps(info) + '\n')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
