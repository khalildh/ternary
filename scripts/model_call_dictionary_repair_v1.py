"""Separate, budget-matched replay repair; previous artifacts are read-only."""
import argparse
import copy
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_chain_mix_v1 as M
from scripts import model_call_chain_result_v1 as R
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash
from tfs.skill_data_contract import document_sha256

OLD = P.STAGE / 'model_call_chain_joint_v1'
SOURCE = P.STAGE / 'native_corpus_250k_v1'
DEFINE, EQ, DONE, ACCORDING = 178605, 178606, 178607, 7897


def body_hash(body):
    return hashlib.sha256(np.asarray(body, dtype='<u4').tobytes()).hexdigest()


def positives(pin):
    manifest = D.read(SOURCE / 'manifest.json')
    assert file_hash(SOURCE / 'manifest.json') == (SOURCE / 'SEALED.sha256').read_text().strip()
    assert file_hash(SOURCE / 'documents.jsonl') == manifest['provenance']['documents_sha256']
    assert manifest['tokenizer_sha256'] == file_hash(P.PACKAGE / 'tokenizer.json')
    for name, key in [('train.bin', 'tokens_sha256'), ('train.mask.bin', 'mask_sha256')]:
        assert file_hash(SOURCE / name) == manifest['splits']['train'][key]
    for name in ('manifest.json', 'SEALED.sha256', 'documents.jsonl', 'train.bin', 'train.mask.bin'):
        pin(SOURCE / name)
    pin(P.PACKAGE / 'tools.json')
    schema = D.read(P.PACKAGE / 'tools.json')
    entries = {tuple(k): v for k, v in next(t for t in schema['tools'] if t['kind'] == 'dictionary')['entries']}
    gold_path = P.STAGE / 'native_corpus_250k_eval_v1/valid.gold.json'
    pin(gold_path); gold = D.read(gold_path)
    heldout = set(); valid_ids = {r['document_id'] for r in gold}; successful_cases = set()
    for index, row in enumerate(gold):
        for call in row['expected_calls']:
            tokens = call['supplied_native_input']
            if tokens and tokens[0] == DEFINE:
                assert tokens[-1] == EQ
                body = entries.get(tuple(tokens[1:-1]))
                if body is not None:
                    heldout.add(body_hash(body)); successful_cases.add(index)
    assert len(heldout) == 15 and len(successful_cases) == 21
    tokens = np.fromfile(SOURCE / 'train.bin', dtype='<u4')
    masks = np.fromfile(SOURCE / 'train.mask.bin', dtype='u1')
    assert len(tokens) == len(masks) == manifest['splits']['train']['tokens']
    assert set(np.unique(masks)) == {0, 1}
    result = []; offset = 0; documents = 0
    for line_number, line in enumerate((SOURCE / 'documents.jsonl').read_text().splitlines(), 1):
        row = json.loads(line)
        if row['split'] != 'train': continue
        verification = row['verification']; size = verification['tokens']
        ids = tokens[offset:offset + size]; mask = masks[offset:offset + size]
        start = offset; offset += size; documents += 1
        assert len(ids) == size and ids[0] == 0 and ids[-1] == 4
        assert document_sha256(ids, 'chat-v1-bos') == row['document_sha256']
        assert int(mask.sum()) == verification['supervised_tokens']
        if row['family'] != 'dictionary.lookup' or DONE not in ids: continue
        assert verification['artifact_verified'] and verification['call_ledger_verified']
        assert len(verification['calls']) == 1
        call = verification['calls'][0]
        assert call['capability'] == 14 and call['status'] == 1 and call['error'] == 0
        invocation = [DEFINE, *row['arguments']['key'], EQ]
        begin, end = call['start'], call['terminal']
        assert ids[begin:begin + len(invocation)].tolist() == invocation == call['arguments']
        body = entries[tuple(row['arguments']['key'])]; digest = body_hash(body)
        assert ids[begin + len(invocation):end].tolist() == body and ids[end] == DONE
        assert digest in row['provenance']['entity_ids'] and digest not in heldout
        assert row['document_sha256'] not in valid_ids
        expected = np.zeros(size, dtype='u1')
        expected[begin:begin + len(invocation)] = 1; expected[end + 1:] = 1
        assert np.array_equal(mask, expected)
        assert mask[end] == 0 and mask[end + 1] == 1 and ids[end + 1] == ACCORDING
        assert np.count_nonzero(ids == DEFINE) == 1 and np.count_nonzero(ids == DONE) == 1
        result.append(dict(record=row, N=size - 1, body_sha256=digest, offset=start,
                           metadata_line=line_number, tokens=ids[:-1].astype(np.int64)[None, :],
                           targets=np.where(mask[1:], ids[1:].astype(np.int64), -1)[None, None, :]))
    assert offset == len(tokens) and documents == 3000
    assert len(result) == 106 and len({r['body_sha256'] for r in result}) == 70
    return result, dict(source=str(SOURCE), verified_train_documents=documents, positive_candidates=106,
                       canonical_bodies=70, valid_success_cases=sorted(successful_cases),
                       excluded_valid_body_sha256=sorted(heldout), heldout_body_overlap=0,
                       heldout_document_overlap=0, forced_done_mask=0, next_policy_token=ACCORDING,
                       source_verification='Artifact-verified offline circuits; not new GPU teacher captures.')


def select(candidates, count=33, budget=5238):
    """Grouped subset sum: at most one alias per canonical body, no outcomes."""
    grouped = defaultdict(list)
    for row in sorted(candidates, key=lambda r: r['record']['document_sha256']):
        grouped[row['body_sha256']].append(row)
    groups = [grouped[key] for key in sorted(grouped)]
    dp = [1] + [0] * count; history = [dp]; cap = (1 << (budget + 1)) - 1
    for group in groups:
        nxt = dp.copy()
        for k in range(1, count + 1):
            for n in sorted({r['N'] for r in group}): nxt[k] |= (dp[k - 1] << n) & cap
        dp = nxt; history.append(dp)
    if not (dp[count] >> budget) & 1: return None
    rows = []; k = count; remaining = budget
    for i in range(len(groups), 0, -1):
        prev = history[i - 1]
        if (prev[k] >> remaining) & 1: continue
        row = next(r for r in groups[i - 1]
                   if r['N'] <= remaining and (prev[k - 1] >> (remaining - r['N'])) & 1)
        rows.append(row); remaining -= row['N']; k -= 1
    assert k == remaining == 0 and len({r['body_sha256'] for r in rows}) == count
    return sorted(rows, key=lambda r: r['record']['document_sha256'])


def group_schedule(rows):
    groups = []; pending = 0
    for i, row in enumerate(rows):
        pending += row['N']
        if pending >= 2048:
            groups.append(dict(update=len(groups) + 1, cursor=i + 1, positions=pending)); pending = 0
    return groups, pending


def prepare(out):
    old = P.verify(OLD); protected = dict(old['protected_pins'])
    def pin(path): protected[str(path)] = file_hash(path)
    for name in ('preregister.json', 'PREREGISTERED.sha256', 'result.json', 'checkpoint.json',
                 'candidate_descriptor.json', 'training.json', 'dictionary_transition_audit.json'):
        pin(OLD / name)
    inventory = D.read(OLD / 'checkpoint.json')
    for name, digest in inventory['files'].items():
        path = Path(inventory['path']) / name
        assert file_hash(path) == digest; pin(path)
    for module in (__file__, M.__file__, D.__file__, P.__file__, R.__file__, M.T.__file__): pin(Path(module))
    for name in ('model_call_chain_eval_v1.py', 'model_call_first_turn.py', 'model_call_matched_receipt.py'):
        pin(Path(__file__).with_name(name))
    candidates, source_audit = positives(pin)
    assert select(candidates, 31) is None, 'Revisit the documented cardinality constraint'
    selected = select(candidates); assert selected is not None
    original = D.read(OLD / 'dataset/manifest.json'); manifest = copy.deepcopy(original)
    removed = set(); original_shards = {}
    for pool, contents in original['pools'].items():
        for shard in contents['shards']:
            record = json.loads((OLD / 'dataset' / shard['path'] / 'records.jsonl').read_text())
            identity = record['training_identity']; original_shards[identity] = (pool, shard, record)
            if record.get('family') == 'dictionary.compare_known_and_missing': removed.add(identity)
    removed_rows = [r for r in old['rows'] if r['id'] in removed]
    assert len(removed) == len(removed_rows) == 31 and sum(r['N'] for r in removed_rows) == 5238
    output = P.MAIN / 'runs/stage1-dictionary-repair-v1'
    assert not out.exists() and not output.exists()
    out.mkdir(parents=True); data = out / 'dataset'; data.mkdir()
    pools = {p: dict(source_records=0, supervised_targets=0, shards=[]) for p in D.POOL_ORDER}
    refs = {}
    def add(identity, pool, record, x, y, kind):
        n = x.shape[1]; assert x.shape == (1, n) and y.shape == (1, 1, n)
        assert x[0, 0] == 0 and np.all((y[0, 0, :-1] < 0) | (y[0, 0, :-1] == x[0, 1:]))
        local = len(pools[pool]['shards']); folder = data / pool / f'row_{local:05d}'
        folder.mkdir(parents=True)
        np.save(folder / 'tokens.npy', x); np.save(folder / 'targets.npy', y)
        (folder / 'records.jsonl').write_text(json.dumps(record, sort_keys=True) + '\n')
        targets = int(np.count_nonzero(y >= 0))
        pools[pool]['shards'].append(dict(path=str(folder.relative_to(data)), N=n, S=1, K=0,
            supervised_targets=targets, files={f.name: file_hash(f) for f in folder.iterdir()}))
        pools[pool]['source_records'] += 1; pools[pool]['supervised_targets'] += targets
        refs[identity] = dict(id=identity, pool=pool, local_shard=local, row=0, N=n, targets=targets, kind=kind)
        return folder
    for identity, (pool, shard, record) in original_shards.items():
        if identity in removed: continue
        src = OLD / 'dataset' / shard['path']
        folder = add(identity, pool, record, np.load(src / 'tokens.npy'), np.load(src / 'targets.npy'), record['training_kind'])
        for name, digest in shard['files'].items():
            assert file_hash(src / name) == digest == file_hash(folder / name), name
    replacement_ids = []; selection = []
    for row in selected:
        doc = row['record']['document_sha256']; identity = 'dictionary_repair:' + doc
        record = dict(document_id=doc, canonical_document_sha256=doc, family='dictionary.lookup', split='train',
                      training_identity=identity, training_kind='native_replay', source_length=row['N'] + 1,
                      source_span=[row['offset'], row['offset'] + row['N'] + 1], source_metadata_line=row['metadata_line'],
                      source_manifest_sha256=file_hash(SOURCE / 'manifest.json'), body_sha256=row['body_sha256'],
                      supervised_targets=int(np.count_nonzero(row['targets'] >= 0)), original_verification=row['record']['verification'])
        add(identity, 'native', record, row['tokens'], row['targets'], 'native_replay')
        replacement_ids.append(identity); selection.append(dict(record, N=row['N']))
    rng = random.Random(20261119); mapping = {}; schedule = []
    slots = [i for i, r in enumerate(old['rows']) if r['id'] in removed]
    for attempt in range(100000):
        shuffled = replacement_ids.copy(); rng.shuffle(shuffled); doubles = set(rng.sample(slots, 2)); cursor = 0
        mapping = {}; schedule = []
        for index, row in enumerate(old['rows']):
            if index in slots:
                count = 2 if index in doubles else 1; ids = shuffled[cursor:cursor + count]; cursor += count
                mapping[str(index)] = ids
            else: ids = [row['id']]
            schedule.extend(dict(refs[identity], epoch=row['epoch']) for identity in ids)
        groups, tail = group_schedule(schedule)
        if len(groups) == old['updates'] and tail == 0: break
    else: raise AssertionError('No complete 238-update structural schedule found')
    assert cursor == 33
    assert [r['id'] for r in schedule if r['id'] not in replacement_ids] == [r['id'] for r in old['rows'] if r['id'] not in removed]
    assert sum(r['N'] for r in schedule) == old['input_positions'] == 560860
    offset = 0
    for pool in D.POOL_ORDER:
        for row in schedule:
            if row['pool'] == pool: row['shard'] = offset + row['local_shard']
        offset += len(pools[pool]['shards'])
    counts = Counter(r['id'] for r in schedule)
    assert all(counts[i] == 1 for i in replacement_ids) and len(schedule) == old['records'] + 2
    group_counts = dict(old['native_replay_groups']); group_counts['dictionary'] += 2
    manifest.update(pools=pools, records=offset, supervised_targets=sum(p['supervised_targets'] for p in pools.values()),
                    native_replay_groups=group_counts, scope='Separate standalone-success dictionary replay repair of signed-chain-joint-v1.')
    manifest['source_manifests']['dictionary_repair'] = file_hash(SOURCE / 'manifest.json')
    D.save(data / 'manifest.json', manifest); (data / 'SEALED.sha256').write_text(file_hash(data / 'manifest.json') + '\n')
    pin(data / 'manifest.json'); pin(data / 'SEALED.sha256')
    for p in pools.values():
        for shard in p['shards']:
            for name in shard['files']: pin(data / shard['path'] / name)
    np.save(out / 'order.npy', np.asarray([[r['shard'], r['row']] for r in schedule], dtype=np.int64)); pin(out / 'order.npy')
    repair = dict(source=source_audit, selection=selection, removed=removed_rows, replacement_input_positions=5238,
                  selection_rule='Lexicographic grouped subset-sum: 33 distinct bodies totaling 5238 positions; 31 infeasible.',
                  schedule_seed=20261119, schedule_attempts=attempt + 1, slot_replacements=mapping,
                  old_groups=old['groups'], new_groups=groups, changed_group_count=sum(a != b for a, b in zip(old['groups'], groups)),
                  old_records=old['records'], new_records=len(schedule), unchanged_other_rows_and_relative_order=True,
                  old_supervised_targets=old['supervised_targets'], new_supervised_targets=sum(r['targets'] for r in schedule),
                  limitation='Global input positions and update count match. Example boundaries, optimizer grouping, target count and per-record backward counters change; this is not a per-example matched intervention.',
                  outcome_based_selection=False)
    D.save(out / 'repair.json', repair); pin(out / 'repair.json')
    for name, source, chat in [('development', P.STAGE / 'model_call_diverse_v2', True), ('frozen_remote', P.SEED, False)]:
        M.T.clone_cases(source, out / name, chat, pin)
        cloned = D.read(out / name / 'plan.json'); cloned['comparison_arm'] = 'dictionary_repair_v1'
        (out / name / 'plan.json').write_text(json.dumps(cloned, indent=2) + '\n')
        (out / name / 'plan.sha256').write_text(file_hash(out / name / 'plan.json') + '\n'); pin(out / name / 'plan.json')
    command = old['command'].copy(); command[3:6] = [str(data), str(out / 'order.npy'), str(output)]
    command[6:8] = ['manifest_sha256=' + file_hash(data / 'manifest.json'), 'order_sha256=' + file_hash(out / 'order.npy')]
    plan = dict(old, format='dictionary-replay-repair-v1', output=str(output), candidate=str(output / 'step_238'),
                command=command, rows=schedule, groups=groups, records=len(schedule), unique_records=offset,
                supervised_targets=sum(r['targets'] for r in schedule), distinct_native_replay=1026,
                native_replay_groups=group_counts, protected_pins=protected, repair_sha256=file_hash(out / 'repair.json'),
                prior_run=str(OLD), source_reason='Separate run from original RAW896 with carried optimizer; prior step_238 remains immutable.',
                policy='One final candidate; unchanged frozen evaluations. No automatic promotion or outcome-driven retry.', promoted=False)
    D.save(out / 'preregister.json', plan); (out / 'PREREGISTERED.sha256').write_text(file_hash(out / 'preregister.json') + '\n')
    P.verify(out)
    print(json.dumps(dict(records=len(schedule), unique_records=offset, input_positions=plan['input_positions'],
        targets=plan['supervised_targets'], updates=len(groups), schedule_attempts=attempt + 1, candidate=plan['candidate'])), flush=True)


def report(out, portable):
    result = R.receipt(out)
    result.update(format='dictionary-replay-repair-result-v1', repair=D.read(out / 'repair.json'),
                  prior_result_sha256=file_hash(OLD / 'result.json'),
                  scope='One separate replay repair from RAW896; only dictionary replay rows replaced. Global input budget and optimizer update count match; example boundaries and target counts differ. Frozen gates unchanged, no automatic promotion.')
    D.save(out / 'result.json', result); D.save(portable, result)
    print(json.dumps(dict(gates=result['gates'], all_gates_pass=result['all_gates_pass'], promoted=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'report'))
    parser.add_argument('--out', required=True, type=Path); parser.add_argument('--portable', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare': prepare(args.out)
    else:
        assert args.portable is not None
        report(args.out, args.portable)
