"""Register one joint chain/native/language run using independent whole examples."""
import argparse
import json
import os
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_diverse_train as T
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash
from tfs import native_abi2 as ABI

STAGE = P.STAGE
CHAINS = STAGE / 'model_call_chain_data_v1'
REPLAY = T.REPLAY


def numeric_operands(tokens, schema):
    """Canonical positive calculator pairs and sort lists, independent of op/order."""
    bases = {t['kind']: t['lo'] for t in schema['tools']}
    tokens = list(map(int, tokens)); calc = set(); sort = set()
    for i, token in enumerate(tokens):
        if token == bases['calc']:
            lo = bases['calc']; values = []; digits = ''; j = i + 1
            while j < len(tokens) and j - i < 24:
                v = tokens[j]
                if lo + 6 <= v < lo + 16: digits += str(v - lo - 6)
                elif lo + 1 <= v <= lo + 5 and digits:
                    values.append(int(digits)); digits = ''
                    if v == lo + 5:
                        if len(values) == 2: calc.add(tuple(sorted(values)))
                        break
                else: break
                j += 1
        if bases['sort'] <= token < bases['sort'] + 8:
            lo = bases['sort']; values = []; digits = ''; j = i + 1
            while j < len(tokens) and j - i < 160:
                v = tokens[j]
                if lo + 11 <= v <= lo + 20: digits += str(v - lo - 11)
                elif v in (lo + 8, lo + 10) and digits:
                    values.append(int(digits)); digits = ''
                    if v == lo + 10:
                        sort.add(tuple(sorted(values))); break
                else: break
                j += 1
    return calc, sort


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    original = P.verify(STAGE / 'model_call_seed_pilot_v1')
    chain_plan = D.verify(CHAINS)
    protected = dict(original['protected_pins'])
    def pin(path): protected[str(path)] = file_hash(path)
    roots = {'chain': CHAINS / 'dataset', 'seed': P.SEED / 'dataset',
             'diverse': STAGE / 'model_call_diverse_v2/dataset', 'replay': REPLAY}
    manifests = {name: D.read(root / 'manifest.json') for name, root in roots.items()}
    for name, manifest in manifests.items():
        root = roots[name]; pin(root / 'manifest.json')
        assert file_hash(root / 'manifest.json') == (root / 'SEALED.sha256').read_text().strip()
        assert manifest['split'] == 'train' and manifest['tokenizer_sha256'] == file_hash(P.PACKAGE / 'tokenizer.json')
        assert not any(manifest[k] for k in ('packing', 'padding', 'clipping', 'repeated_filler'))
    for name, digest in manifests['chain']['source_pins'].items():
        assert file_hash(name) == digest; protected[name] = digest
    for path in (Path(__file__), Path(D.__file__), CHAINS / 'plan.json', CHAINS / 'teacher_audit.json',
                 Path(T.__file__), Path(P.__file__), Path(D.C.__file__),
                 Path(__file__).with_name('model_call_chain_eval_v1.py'),
                 Path(__file__).with_name('model_call_chain_result_v1.py'),
                 Path(__file__).with_name('model_call_first_turn.py'),
                 STAGE / 'model_call_sort_provider_v3/chain_study/plan.json',
                 STAGE / 'model_call_diverse_training_v1/preregister.json'):
        pin(path)
    frozen_study = D.read(D.PROFILE / 'chain_study/plan.json')
    for name, digest in frozen_study['pins'].items():
        assert file_hash(name) == digest; protected[name] = digest
    for name, entry in D.read(original['source_inventory']).items():
        assert file_hash(P.RAW / name) == entry['sha256']; pin(P.RAW / name)
    for artifact in ('model_call_seed_pilot_v1', 'model_call_diverse_training_v1'):
        inventory_path = STAGE / artifact / 'checkpoint.json'; pin(inventory_path)
        inventory = D.read(inventory_path)
        for name, digest in inventory['files'].items():
            path = Path(inventory['path']) / name
            assert file_hash(path) == digest; protected[str(path)] = digest
    gold_path = Path(D.read(original['evaluate']['tool_plan'])['assets']['gold']['path'])
    gold = D.read(gold_path); schema = D.read(P.PACKAGE / 'tools.json'); pin(gold_path)
    valid_ids = {r['document_id'] for r in gold}; valid_calc = set(); valid_sort = set()
    for row in gold:
        for call in row['expected_calls']:
            a, b = numeric_operands(call['supplied_native_input'], schema); valid_calc |= a; valid_sort |= b
    dev_pairs = set().union(*(D.pairs(r) for r in chain_plan['rows'] if r['split'] == 'heldout'))
    old = D.read(P.SEED / 'plan.json'); diverse = D.read(STAGE / 'model_call_diverse_v2/plan.json')
    forbidden = {tuple(p) for p in old['excluded_pairs'] + diverse['development_pairs']} | dev_pairs | valid_calc
    frozen_lists = {tuple(sorted(r['values'])) for r in old['frozen_workload']['cases']}
    forbidden_lists = frozen_lists | valid_sort | {tuple(sorted(r['values'])) for r in chain_plan['rows'] if r['split'] == 'heldout'}
    for row in chain_plan['rows']:
        if row['split'] == 'train':
            assert not D.pairs(row) & forbidden
            assert tuple(sorted(row['values'])) not in forbidden_lists
    data = out / 'dataset'; data.mkdir()
    pools = {p: dict(source_records=0, supervised_targets=0, shards=[]) for p in D.POOL_ORDER}
    refs = {}; cache = {}; seen_documents = set(); rejection = Counter()
    def load(name, shard):
        root = roots[name]; key = (name, shard['path'])
        if key not in cache:
            folder = root / shard['path']
            for f, digest in shard['files'].items():
                assert file_hash(folder / f) == digest; pin(folder / f)
            cache[key] = (np.load(folder / 'tokens.npy'), np.load(folder / 'targets.npy'),
                          [json.loads(line) for line in (folder / 'records.jsonl').read_text().splitlines()])
        return cache[key]
    def add(name, shard, index, pool, identity, kind):
        tokens, targets, records = load(name, shard); record = records[index]
        assert record['split'] == 'train'
        x = tokens[index:index + 1]; y = targets[index:index + 1]
        assert x.shape == (1, shard['N']) and y.shape == (1, 1, shard['N']) and x[0, 0] == 0
        assert np.all((y[0, 0, :-1] < 0) | (y[0, 0, :-1] == x[0, 1:]))
        assert identity not in refs
        folder = data / pool / f'row_{len(pools[pool]["shards"]):05d}'; folder.mkdir(parents=True)
        np.save(folder / 'tokens.npy', x); np.save(folder / 'targets.npy', y)
        record = {**record, 'training_identity': identity, 'training_kind': kind,
                  'source_manifest_sha256': file_hash(roots[name] / 'manifest.json'),
                  'source_shard': shard['path'], 'source_row': index}
        (folder / 'records.jsonl').write_text(json.dumps(record, sort_keys=True) + '\n')
        count = int(np.count_nonzero(y >= 0)); local = len(pools[pool]['shards'])
        pools[pool]['shards'].append(dict(path=str(folder.relative_to(data)), N=shard['N'], S=1, K=0,
                                        supervised_targets=count, files={f.name: file_hash(f) for f in folder.iterdir()}))
        pools[pool]['source_records'] += 1; pools[pool]['supervised_targets'] += count
        refs[identity] = dict(pool=pool, local_shard=local, row=0, N=shard['N'], id=identity, targets=count, kind=kind)
        return identity
    signed = {'chain': [], 'single': []}
    for name in ('chain', 'seed', 'diverse'):
        for shard in manifests[name]['pools']['native']['shards']:
            _, _, records = load(name, shard)
            for i, record in enumerate(records):
                kind = 'chain' if name == 'chain' else 'single'
                identity = name + ':' + record['id']
                if kind == 'single': assert tuple(sorted((record['a'], record['b']))) not in forbidden
                signed[kind].append(add(name, shard, i, 'native', identity, kind))
    assert len(signed['chain']) == 64 and len(signed['single']) == 48
    rng = random.Random(20261114); candidates = defaultdict(list)
    for shard in manifests['replay']['pools']['native']['shards']:
        if shard['N'] > 1024: continue
        for index, line in enumerate((REPLAY / shard['path'] / 'records.jsonl').read_text().splitlines()):
            record = json.loads(line); family = record['family']
            group = 'calc_echo' if '->echo' in family else family.split('.')[0]
            candidates[group].append((shard, index, record))
    assert len(candidates) == 11
    for choices in candidates.values(): rng.shuffle(choices)
    native = []; groups = sorted(candidates); group_counts = Counter()
    while len(native) < 1024:
        group = groups[len(native) % len(groups)]
        while candidates[group]:
            shard, index, record = candidates[group].pop(); identity = record['document_id']
            if identity in valid_ids or identity in seen_documents:
                rejection['document_identity'] += 1; continue
            tokens, _, _ = load('replay', shard)
            calc, sort = numeric_operands(tokens[index], schema)
            if calc & forbidden or sort & forbidden_lists:
                rejection['reserved_numeric_operands'] += 1; continue
            seen_documents.add(identity); group_counts[group] += 1
            native.append(add('replay', shard, index, 'native', 'native:' + identity, 'native_replay')); break
        else: raise AssertionError('insufficient distinct native TRAIN replay: ' + group)
    prior = D.read(STAGE / 'model_call_diverse_training_v1/preregister.json')
    used_language = {r['id'].split(':', 1)[1] for r in prior['rows'] if r['pool'] in ('assistant', 'general')}
    language = {}; language_choices = {}
    for pool in ('assistant', 'general'):
        choices = []
        for shard in manifests['replay']['pools'][pool]['shards']:
            if not 500 <= shard['N'] <= 1200: continue
            for index, line in enumerate((REPLAY / shard['path'] / 'records.jsonl').read_text().splitlines()):
                record = json.loads(line)
                if record['document_id'] not in used_language: choices.append((shard, index, record))
        rng.shuffle(choices); language_choices[pool] = choices; language[pool] = []
    def next_language(pool):
        while language_choices[pool]:
            shard, index, record = language_choices[pool].pop(); identity = record['document_id']
            if identity in seen_documents or identity in valid_ids: continue
            seen_documents.add(identity)
            return add('replay', shard, index, pool, pool + ':' + identity, 'language_replay')
        raise AssertionError('insufficient distinct language TRAIN documents')
    for pool in language:
        language[pool] = [next_language(pool) for _ in range(128)]
    schedule = []
    for epoch in range(8):
        identities = signed['chain'] + signed['single'] + native[epoch * 128:(epoch + 1) * 128]
        for pool in language: identities += language[pool][epoch * 16:(epoch + 1) * 16]
        rng.shuffle(identities)
        schedule.extend(dict(refs[i], epoch=epoch) for i in identities)
    groups = []; positions = 0
    for index, row in enumerate(schedule):
        positions += row['N']
        if positions >= 2048:
            groups.append(dict(update=len(groups) + 1, cursor=index + 1, positions=positions)); positions = 0
    extras = []
    while positions:
        pool = ('assistant', 'general')[len(extras) % 2]; identity = next_language(pool); extras.append(identity)
        row = dict(refs[identity], epoch=8); schedule.append(row); positions += row['N']
        if positions >= 2048:
            groups.append(dict(update=len(groups) + 1, cursor=len(schedule), positions=positions)); positions = 0
    offset = 0
    for pool in D.POOL_ORDER:
        for row in schedule:
            if row['pool'] == pool: row['shard'] = offset + row['local_shard']
        offset += len(pools[pool]['shards'])
    visits = Counter(r['id'] for r in schedule)
    assert all(visits[i] == 8 for i in signed['chain'] + signed['single'])
    assert all(n == 1 for identity, n in visits.items() if refs[identity]['kind'] in ('native_replay', 'language_replay'))
    manifest = dict(format='tern-stage1-individual-whole-problems-v2', split='train', pools=pools,
                    records=sum(p['source_records'] for p in pools.values()),
                    supervised_targets=sum(p['supervised_targets'] for p in pools.values()),
                    packing=False, padding=False, clipping=False, repeated_filler=False,
                    tokenizer_sha256=file_hash(P.PACKAGE / 'tokenizer.json'),
                    source_manifests={name: file_hash(root / 'manifest.json') for name, root in roots.items()},
                    scope='64 real signed chains and 48 single calls presented eight times; distinct native/language TRAIN replay once each.',
                    native_replay_groups=dict(group_counts), native_replay_rejections=dict(rejection),
                    reserved_calc_pairs=sorted(forbidden), reserved_sort_lists=sorted(forbidden_lists))
    D.save(data / 'manifest.json', manifest); (data / 'SEALED.sha256').write_text(file_hash(data / 'manifest.json') + '\n'); pin(data / 'manifest.json')
    for pool in pools.values():
        for shard in pool['shards']:
            for name in shard['files']: pin(data / shard['path'] / name)
    np.save(out / 'order.npy', np.array([[r['shard'], r['row']] for r in schedule], np.int64)); pin(out / 'order.npy')
    binary = STAGE / 'individual_mixed_pilot_v1/individual_problem_train'; pin(binary)
    pin(STAGE / 'individual_mixed_pilot_v1/verify_individual_problems')
    for name, source, chat in [('development', STAGE / 'model_call_diverse_v2', True), ('frozen_remote', P.SEED, False)]:
        T.clone_cases(source, out / name, chat, pin)
        cloned = D.read(out / name / 'plan.json'); cloned['comparison_arm'] = 'joint_chain_v1'
        (out / name / 'plan.json').write_text(json.dumps(cloned, indent=2) + '\n')
        (out / name / 'plan.sha256').write_text(file_hash(out / name / 'plan.json') + '\n')
        pin(out / name / 'plan.json')
    output = P.MAIN / 'runs/stage1-signed-chain-joint-v1'; assert not output.exists()
    updates = len(groups)
    command = [str(binary), 'individual-train', str(P.RAW), str(data), str(out / 'order.npy'), str(output),
               'manifest_sha256=' + file_hash(data / 'manifest.json'), 'order_sha256=' + file_hash(out / 'order.npy'),
               f'updates={updates}', f'ckpt_every={updates}', 'update_positions=2048', 'lr=67109', 'seed=20261108',
               'etrit=1', 'attn=recompute', 'attn_chunk=32', 'layer_recompute=1']
    plan = dict(format='signed-chain-joint-v1', source=str(P.RAW), source_inventory=original['source_inventory'],
                source_reason='New registered mix from RAW896 with its carried optimizer; no reset or changed-order resume of step_64.',
                output=str(output), candidate=str(output / f'step_{updates}'), command=command, rows=schedule, groups=groups,
                records=len(schedule), unique_records=manifest['records'], input_positions=sum(r['N'] for r in schedule),
                supervised_targets=sum(r['targets'] for r in schedule), updates=updates, threshold=2048,
                unique_chains=64, chain_presentations=512, unique_single_calls=48, single_presentations=384,
                distinct_native_replay=1024, distinct_language_replay=256 + len(extras),
                native_replay_groups=dict(group_counts), final_group_extra_whole_documents=extras,
                evaluate=original['evaluate'], env=original['env'], protected_pins=protected,
                frozen_chain_source=str(D.PROFILE / 'chain_study'), chain_development_source=str(CHAINS),
                acceptance=dict(frozen_chain_successes=8, frozen_single_call_successes=4,
                                first_turn_single_call_successes=4, native_answers=58, native_exact_calls=67,
                                native_both=49, max_language_ce_delta=.03, development='diagnostic only'),
                policy='One final candidate. Existing frozen chain, remote, native and language gates unchanged. No automatic promotion, retries or second run.',
                promoted=False)
    D.save(out / 'preregister.json', plan); (out / 'PREREGISTERED.sha256').write_text(file_hash(out / 'preregister.json') + '\n')
    print(json.dumps({k: plan[k] for k in ('updates', 'records', 'unique_records', 'input_positions', 'supervised_targets', 'candidate')}), flush=True)


def train(out, plan):
    assert not Path(plan['output']).exists()
    reader = STAGE / 'individual_mixed_pilot_v1/verify_individual_problems'
    result = subprocess.run([str(reader), str(out / 'dataset'), file_hash(out / 'dataset/manifest.json')],
                            capture_output=True, text=True, env={**os.environ, 'TERN_DEVICE': 'cpu', 'TERN_NO_GPU': '1'}, timeout=180)
    D.save(out / 'native_reader.json', dict(code=result.returncode, stdout=result.stdout, stderr=result.stderr, binary_sha256=file_hash(reader)))
    assert result.returncode == 0, result.stderr
    with P.lease():
        guard = P.run_child(plan['command'], cwd=P.WORK, env={**os.environ, **plan['env']},
                            log=out / 'train.log', seconds=1800, cap_kib=12 * 1024 * 1024, require_metal=True)
        D.save(out / 'training_guard.json', guard)
    assert guard['code'] == 0 and guard['stop'] is None and not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
    dest = Path(plan['candidate']); updates = plan['updates']
    rows = [json.loads(l) for l in (dest.parent / 'records.jsonl').read_text().splitlines()]
    metrics = [json.loads(l) for l in (dest.parent / 'metrics.jsonl').read_text().splitlines()]
    assert len(rows) == plan['records'] and len(metrics) == updates
    for actual, wanted in zip(rows, plan['rows']): assert all(actual[k] == wanted[k] for k in ('shard', 'row', 'N'))
    assert [m['positions'] for m in metrics] == [g['positions'] for g in plan['groups']]
    assert sum(m['targets'] for m in metrics) == plan['supervised_targets']
    counters = []
    for f in P.RAW.glob('*.ct.npy'):
        before = np.load(f); after = np.load(dest / f.name)
        if before[1] > 0:
            assert int(after[1]) - int(before[1]) == updates; counters.append(f.name)
    assert len(counters) == 75
    assert int(np.load(dest / 'E.tst.npy')[0]) - int(np.load(P.RAW / 'E.tst.npy')[0]) == updates
    meta = np.load(dest / 'individual.meta.npy')
    assert meta[2:4].tolist() == [updates, len(rows)] and meta[5] == plan['input_positions']
    losses = {}
    for kind in ('chain', 'single', 'native_replay', 'language_replay'):
        losses[kind] = []
        for epoch in range(9):
            subset = [(a, w) for a, w in zip(rows, plan['rows']) if w['kind'] == kind and w['epoch'] == epoch]
            if subset: losses[kind].append(dict(epoch=epoch, records=len(subset),
                loss=sum(a['loss_q16'] for a, w in subset) / 65536 / sum(a['targets'] for a, w in subset)))
    for name, entry in D.read(plan['source_inventory']).items(): assert file_hash(P.RAW / name) == entry['sha256']
    D.save(out / 'checkpoint.json', dict(path=str(dest), files={f.name: file_hash(f) for f in dest.iterdir() if f.is_file()}))
    descriptor = ABI.build_descriptor(dest, P.PACKAGE, P.SERVICE, binary=P.SERVICE / 'native_skill_rpc')
    D.save(out / 'candidate_descriptor.json', descriptor)
    D.save(out / 'training.json', dict(completed=True, updates=updates, records=len(rows), input_positions=plan['input_positions'],
           targets=plan['supervised_targets'], seconds=guard['seconds'], metal=guard['metal'], source_unchanged=True,
           optimizer_counters_advanced=len(counters), etrit_counter_advanced=True, individual_meta=meta.tolist(), losses=losses,
           loss_scope='Chain/single epochs revisit TRAIN examples; native/language rows differ between epochs. These are not held-out learning scores.',
           promoted=False))
    P.verify(out)
    print(json.dumps(dict(candidate=str(dest), updates=updates, seconds=guard['seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'train', 'remote', 'gates'))
    parser.add_argument('--out', type=Path, required=True); args = parser.parse_args()
    if args.action == 'prepare': prepare(args.out)
    else:
        plan = P.verify(args.out)
        if args.action == 'train': train(args.out, plan)
        elif args.action == 'remote': T.evaluate_remote(args.out, plan)
        else: P.frozen_gates(args.out, plan)
