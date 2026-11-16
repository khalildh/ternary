"""Repeated dependent graph structures with disjoint constant assignments.

The graph fuzzer supplies structures and rendering; its oracle and compiled-skill
specifications verify every trace. No handwritten answer templates are added.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from . import graphs as G
from . import tooleval as TE
from .graph_rl import dump
from .tooleval_native import layouts


def references(arg):
    if isinstance(arg, tuple):
        return [arg[1]]
    if isinstance(arg, list):
        return [j for a in arg for j in references(a)]
    return []


def dependent(graph):
    return all(n.skill != 'lit' for n in graph.nodes) and all(
        i - 1 in [j for a in n.args for j in references(a)]
        for i, n in enumerate(graph.nodes, 1) if i > 1)


def assignment(graph):
    # Includes references for an unambiguous family-specific input identity.
    return json.dumps([n.args for n in graph.nodes], separators=(',', ':'))


def resample(graph, rng, tries=200):
    for _ in range(tries):
        g = copy.deepcopy(graph)
        values = {}
        valid = True
        for i, n in enumerate(g.nodes, 1):
            def change(a):
                if isinstance(a, tuple):
                    return a
                if isinstance(a, list):
                    return [change(x) for x in a]
                if n.skill == 'sort':
                    return int(rng.integers(1000))
                nd = (G.BIG_MUL_ND - 1 if n.op == 'mul' else G.BIG_ND - 1) if n.skill == 'big' else 4
                return G.const(rng, nd)
            if n.skill == 'vm':
                bound = {'sum': G.VM_SUM, 'fact': 9, 'fib': G.VM_FIB, 'gcd': G.VM_MAX}[n.op]
                n.args = [int(rng.integers(1, bound + 1)) for _ in n.args]
            else:
                n.args = [change(a) for a in n.args]
            if n.skill == 'sort' and n.op == 'kth' and isinstance(n.args[1], int):
                items = values[n.args[0][1]] if isinstance(n.args[0], tuple) else n.args[0]
                n.args[1] = int(rng.integers(1, len(items) + 1))
            if n.skill == 'calc' and n.op == 'div' and isinstance(n.args[1], int):
                a = n.args[0]
                if isinstance(a, tuple):
                    previous = G.value_of(values[a[1]])
                    if a[2] > len(previous):
                        valid = False
                        break
                    numerator = previous[a[2]-1]
                else:
                    numerator = a
                divisors = [k for k in range(1, 100) if numerator % k == 0]
                n.args[1] = int(rng.choice(divisors))
            v = G.oracle(n, values)
            if v is None or not G._ok_value(v, i == len(g.nodes)):
                valid = False
                break
            n.value = v
            values[i] = v
        if valid:
            assert G.shape(g.nodes) == G.shape(graph.nodes)
            return g
    return None


def prepare(step, out, development, exclusions=(), families_per_cell=4, ntrain=64, ndev=4, nfinal=8, seed=2026111605,
            latest_result=False, lengths=(2, 3, 4)):
    if min(families_per_cell, ntrain, ndev, nfinal) < 1:
        raise ValueError('family and split counts must be positive')
    lengths = tuple(lengths)
    if not lengths or len(set(lengths)) != len(lengths) or any(type(n) is not int or not 2 <= n <= G.LMAX for n in lengths):
        raise ValueError(f'dependent family lengths must be distinct integers in 2..{G.LMAX}')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ts = G.restrict(layouts(step))
    _, tm, enc, prompt = G._real(ts, Path(step)/'tokenizer.json')
    rng = np.random.default_rng(seed)
    used_keys = set()
    for p in exclusions:
        used_keys.update(TE.keys_json(p))
    seen_shapes, seen_prompts = set(), set()
    groups, trains, devs, finals = [], [], [], []
    for length in lengths:
        for root in G.SKILLS:
            found = 0
            for attempt in range(20000):
                graph = G.random_graph(rng, length, p_lit=0.0)
                if graph is None or graph.nodes[0].skill != root or not dependent(graph):
                    continue
                if G.split_of(graph.nodes) != 'train':
                    continue
                sh = G.sha(G.shape(graph.nodes))
                if sh in seen_shapes:
                    continue
                # A VM-only input has too few distinct bindings for these splits.
                if root == 'vm' and sum(G.nconsts(n) for n in graph.nodes[1:]) == 0:
                    continue
                rows, bindings, local_keys, local_prompts = [], set(), set(), set()
                for trial in range(100 * (ntrain + ndev + nfinal)):
                    g = resample(graph, rng)
                    if g is None:
                        continue
                    identity = assignment(g)
                    keys = G.keys_of(g)
                    if identity in bindings or not keys.isdisjoint(used_keys) or not keys.isdisjoint(local_keys):
                        continue
                    d = G.document(ts, g, prompt, enc, tm, rng, hold=False, latest_result=latest_result)
                    if d is None:
                        continue
                    ids, mask, sub, info = d
                    assert not sub
                    p = tuple(ids[:info['prompt']])
                    if p in seen_prompts or p in local_prompts:
                        continue
                    bindings.add(identity); local_keys.update(keys); local_prompts.add(p)
                    rows.append(dict(id=f'family-{len(groups):02d}-{len(rows):03d}',
                                     prompt=list(p), teacher=ids[info['prompt']:], teacher_mask=mask[info['prompt']:],
                                     calls=G.calls(ts, g), value=info['value'], shape=info['shape'], text=info['text'],
                                     length=info['length'], skills=info['skills'], keys=info['keys'],
                                     family=len(groups), assignment=identity))
                    if len(rows) == ntrain + ndev + nfinal:
                        break
                if len(rows) != ntrain + ndev + nfinal:
                    continue
                seen_shapes.add(sh); seen_prompts.update(local_prompts); used_keys.update(local_keys)
                groups.append(dict(family=len(groups), root=root, length=length, shape=G.shape(graph.nodes),
                                   shape_hash=rows[0]['shape'], train=ntrain, development=ndev, final=nfinal))
                trains += rows[:ntrain]; devs += rows[ntrain:ntrain+ndev]; finals += rows[ntrain+ndev:]
                found += 1
                print(f'family {len(groups)} root {root} calls {length}', flush=True)
                if found == families_per_cell:
                    break
            if found != families_per_cell:
                raise RuntimeError(f'could not fill dependent families for {root}/{length}')
    trains = [trains[i] for i in rng.permutation(len(trains))]
    devs = [devs[i] for i in rng.permutation(len(devs))]
    finals = [finals[i] for i in rng.permutation(len(finals))]
    test = json.loads(Path(development).read_text())
    assert not {x['shape'] for x in trains} & {x['shape'] for x in test}
    for label, rows in [('train', trains), ('test', test), ('id_development', devs), ('id_final', finals)]:
        dump(out/f'{label}.json', rows)
    manifest = dict(seed=seed, train=len(trains), test=len(test), families=groups,
                    lengths=list(lengths), callable_skills=list(G.SKILLS),
                    holdout='Family development/final: disjoint constant assignments, operand keys and prompts; same accepted wording distribution. test.json: prior OOD structures and phrasing.',
                    exclusions=list(map(str, exclusions)), final_reserved=True,
                    reference_lowering="latest-result" if latest_result else "indexed")
    for name in ['train', 'test', 'id_development', 'id_final']:
        manifest[name+'_sha256'] = hashlib.sha256((out/f'{name}.json').read_bytes()).hexdigest()
    for name in ['tokenizer', 'tools']:
        manifest[name+'_sha256'] = hashlib.sha256((Path(step)/f'{name}.json').read_bytes()).hexdigest()
    dump(out/'manifest.json', manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step', required=True); p.add_argument('--out', required=True)
    p.add_argument('--development', required=True)
    p.add_argument('--exclude', action='append', default=[])
    p.add_argument('--families-per-cell', type=int, default=4)
    p.add_argument('--train-per-family', type=int, default=64)
    p.add_argument('--dev-per-family', type=int, default=4)
    p.add_argument('--final-per-family', type=int, default=8)
    p.add_argument('--seed', type=int, default=2026111605)
    p.add_argument('--latest-result', action='store_true', help='use compiled latest-result references for immediate dependencies')
    p.add_argument('--lengths', type=int, nargs='+', default=[2, 3, 4],
                   help='dependent call counts, up to the graph/binder limit (default: 2 3 4)')
    a = p.parse_args()
    prepare(a.step, a.out, a.development, a.exclude, a.families_per_cell,
            a.train_per_family, a.dev_per_family, a.final_per_family, a.seed, a.latest_result, a.lengths)


if __name__ == '__main__':
    main()
