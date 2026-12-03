"""The agent's inference circuit with its weights as state (docs/reglu_selfimprove.md, "Inference with weights as
state"): the paper's recurrent ReGLU program rebuilt by the same pipeline (tfs/recurrent_actor.py compile_graph ->
tfs/lower_arithmetic.py -> tfs/lower_reglu.py), with

  - every learned value the forward reads as a state port (`w_*`, passed through unchanged by every tick), so one
    program serves every weight version and adopting weights is a state write;
  - round32 at 63 bits (PR #429's width) and the checked decompositions (arithmetic_circuits.export(checked=True)),
    whose faults are summed into the state `dom`.

    build ROOT [--checkpoint STEP]   graphs (base: the tensor reference; arith), the lowered program (packed), report
    check ROOT                        the program against the shipped one, every microtick of the conversations

Python: it drives the Python lowering pipeline and the shipped executors.
"""
import argparse
import gc
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np

from ternary.paths import ROOT as REPO

WEIGHT_KEYS = ('w_qkv', 'w_o', 'w_xy', 'w_C', 'w_qkv.e', 'w_o.e', 'w_xy.e', 'w_C.e', 'w_ga', 'w_gm',
               'w_E', 'w_E.e', 'w_E.table', 'w_gf')


def peak_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)


def sources():
    from . import reglu_lens as RL
    return {k: RL.source(k) for k in RL.SOURCES}


def weight_state(step, capacity=None):
    """the w_* ports of a checkpoint: exactly the values compile_graph reads (through the reference Decoder)."""
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    cfg, params = HD.load_params(str(step))
    ref = HD.Decoder(cfg, params, tmax=capacity or 192)
    L = cfg.NL

    def stack(d, k):
        return np.stack([np.asarray(d[f'{i}.{k}']) for i in range(L)]).reshape(L, -1).astype(np.int64)
    out = {f'w_{k}': stack(ref.W8, k) for k in ('qkv', 'o', 'xy', 'C')}
    out.update({f'w_{k}.e': stack(ref.e, k) for k in ('qkv', 'o', 'xy', 'C')})
    out.update({f'w_{k}': stack(ref.g, k) for k in ('ga', 'gm')})
    out['w_E'] = np.asarray(ref.W8['E'], np.int64)
    out['w_E.e'] = np.asarray(ref.e['E'], np.int64)
    out['w_E.table'] = np.asarray(H.embed(ref.W8['E'], ref.e['E'], np.arange(cfg.V)), np.int64)
    out['w_gf'] = np.asarray(ref.g['gf'], np.int64)
    return out


def weights_sha(w):
    h = hashlib.sha256()
    for k in WEIGHT_KEYS:
        h.update(k.encode() + np.ascontiguousarray(np.asarray(w[k], np.int64)).tobytes())
    return h.hexdigest()


def build(root, checkpoint=None, mode='inline'):
    from tern import intref_hybrid_decode as HD
    from . import actor_mid_data as D
    from . import recurrent_actor as RA
    from . import lower_arithmetic as LA
    from .actor_mid import Skill
    from .region import Nets as Actors
    from .compiled_clock import Nets
    from .arithmetic_circuits import export, load
    from .lower_reglu import lower
    from .packed_reglu import PackedNetwork, pack, save
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    src = sources()
    t0 = time.time()
    if not (root / 'arithmetic' / 'round32').exists():
        export(root / 'arithmetic', round_bits=63, checked=True)
    cfg, params = HD.load_params(str(checkpoint or src['checkpoint']))
    base = RA.compile_graph(cfg, params, Actors(src['data'] / 'actors', D.V), Skill(src['data']), Nets(src['clock']),
                            src['phase'], mode, weights_as_state=True)
    nets = load(root / 'arithmetic')
    arith = LA.lower(base, nets)
    base.save(root / f'graph-{mode}')
    arith.save(root / f'arithmetic-graph-{mode}')
    t1 = time.time()
    net = lower(arith, nets['div63'].program, progress=False)
    net.meta.update(round32_input_bits=63, checked_decompositions=True, weights_as_state=True)
    packed = PackedNetwork(pack(net))
    save(packed, root / f'{mode}.npz')
    from .reglu_lens import program_digest
    report = dict(mode=mode, gates=int(net.meta['scalar_gates']), wires=int(net.meta['scalar_wires']),
                  nonzero_trits=int(net.meta['nonzero_trits']), shipped_gates=5908241,
                  program_sha256=program_digest(net.program),
                  state_values=int(sum(v.size for v in base.initial.values())) + 1,
                  weight_values=int(sum(base.initial[k].size for k in WEIGHT_KEYS)),
                  graph_s=round(t1 - t0, 1), lower_s=round(time.time() - t1, 1), peak_gb=peak_gb())
    (root / f'build-{mode}.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report), flush=True)
    del net, packed
    gc.collect()
    return report


def conversations():
    """the conversations of the bit-exactness gate: the paper's recorded traces (docs/results/actor_mid_cpu/
    traces.json: nested and chain, both modes' cases), its out-of-range counterexample (ood_counterexample.json), and the
    first two held-out tasks of every family (actor_mid_data.cases() tests)."""
    from . import actor_mid_data as D
    res = REPO / 'docs/results/actor_mid_cpu'
    cases = [tuple(v['case']) for v in json.loads((res / 'traces.json').read_text()).values()]
    ood = json.loads((res / 'ood_counterexample.json').read_text())
    cases.append(tuple(ood['case']) if 'case' in ood else ('nested', 0, 16, 0))
    _, tests = D.cases()
    for fam in ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings'):
        cases += [tuple(c) for c in tests[fam][:2]]
    out = []
    for c in cases:
        if c not in out:
            out.append(c)
    return out


def lockstep(new, old, case, weights=None, limit=80):
    """run `case` on both programs tick by tick (new: weights as state, `weights` written into its w_* ports, or its
    initial ones); every state value both have and every observer must be equal at every microtick, the new one's w_*
    unchanged and dom = 0. Returns (ticks, tokens, the new run)."""
    from . import actor_mid_data as D
    from .recurrent_actor import Run
    a, b = Run(new), Run(old)
    if weights is not None:
        for r in (a, b):
            if WEIGHT_KEYS[0] in r.state:
                for k in WEIGHT_KEYS:
                    assert r.state[k].shape == np.asarray(weights[k]).shape, k
                    r.state[k] = np.asarray(weights[k]).astype(r.state[k].dtype)
    w0 = {k: a.state[k].copy() for k in WEIGHT_KEYS}
    prompt = np.asarray(D.prompt(case), np.int64)
    for r in (a, b):
        r.state['p'][:len(prompt)] = prompt
        r.state['prompt_length'][:] = len(prompt)
        r.state['budget'][:] = limit
    shared = [k for k in b.state if k in a.state]
    assert set(a.state) - set(shared) <= set(WEIGHT_KEYS) | {'dom'} and set(b.state) <= set(a.state), \
        set(a.state) ^ set(b.state)
    for tick in range(limit * new.meta['ticks_per_token'] + 1):
        oa, ob = a.tick(), b.tick()
        for k in shared:
            if not np.array_equal(a.state[k], b.state[k]):
                raise AssertionError(f'{case}: state {k} differs at microtick {tick + 1}')
        for k in ob:
            if not np.array_equal(oa[k], ob[k]):
                raise AssertionError(f'{case}: observer {k} differs at microtick {tick + 1}')
        if int(a.state['dom'][0]) != 0:
            raise AssertionError(f'{case}: dom {int(a.state["dom"][0])} at microtick {tick + 1}')
        for k in WEIGHT_KEYS:
            assert np.array_equal(a.state[k], w0[k]), k
        if ob['stopped'][0]:
            break
    return a.ticks, a.tokens, a


def check(root, shipped=None, out=None, mode='inline'):
    """the bit-exactness gate: the new program with step_06000's weights against the shipped program."""
    from .packed_reglu import PackedNetwork
    from .reglu_weights import ensure
    root = Path(root)
    new = PackedNetwork.load(root / f'{mode}.npz')
    old = PackedNetwork.load(Path(shipped) if shipped else ensure(modes=[mode]) / f'{mode}.npz')
    rows = []
    for case in conversations():
        t0 = time.time()
        ticks, tokens, _ = lockstep(new, old, case)
        rows.append(dict(case=list(case), microticks=ticks, tokens=len(tokens), equal=True,
                         token_sha256=hashlib.sha256(np.array(tokens, '<i8').tobytes()).hexdigest(),
                         seconds=round(time.time() - t0, 1)))
        print(json.dumps(rows[-1]), flush=True)
    res = dict(mode=mode, program_gates=len(new.packed['ow']), shipped_gates=len(old.packed['ow']),
               conversations=len(rows), microticks=sum(r['microticks'] for r in rows), all_equal=True, rows=rows,
               weights_sha256=weights_sha(new.initial))
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + '\n')
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('root')
    b.add_argument('--checkpoint')
    b.add_argument('--mode', default='inline', choices=['inline', 'token'])
    c = sub.add_parser('check')
    c.add_argument('root')
    c.add_argument('--shipped')
    c.add_argument('--out')
    c.add_argument('--mode', default='inline', choices=['inline', 'token'])
    a = p.parse_args()
    if a.cmd == 'build':
        build(a.root, a.checkpoint, a.mode)
    else:
        check(a.root, a.shipped, a.out, a.mode)


if __name__ == '__main__':
    main()
