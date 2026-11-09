"""Fresh balanced chain TRAIN traces from real signed full-model executions."""
import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

from ternary.paths import ROOT, MAIN
from tfs.native_cases import OrdinaryEncoder
from tfs.native_capability import file_hash
from tfs.actor_artifact import WireGraph
from scripts import model_call_chain_v3 as C
from scripts import model_call_seed_pilot as P

STAGE = MAIN / 'build/stage1'
PROFILE = STAGE / 'model_call_sort_provider_v3'
POOL_ORDER = ('native', 'actors', 'browser', 'reason_causal', 'assistant', 'general')


def read(path): return json.loads(Path(path).read_text())
def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def pairs(row):
    a, b = sorted(row['values'])[:2]
    return {tuple(sorted((a, b))), tuple(sorted((a + b, row['factor'])))}


def select_cases(excluded, frozen, count=16, development=2):
    rng = random.Random(20261113)
    frozen_lists = {tuple(sorted(r['values'])) for r in frozen}
    result = []; seen = set(); train_pairs = set(); development_pairs = set()
    for split, per_length in [('heldout', development), ('train', count)]:
        forbidden = set(excluded) | development_pairs
        for length in range(2, 6):
            for index in range(per_length):
                variant = index % 4 if split == 'train' else (index + 2) % 4
                for attempt in range(100000):
                    a, b = sorted((rng.randrange(16), rng.randrange(16)))
                    if variant == 0: a = 0
                    if variant == 1: b = a
                    values = [a, b]
                    for _ in range(length - 2):
                        values.append(rng.randrange(b, 1000 if variant == 2 else 32))
                    if len(','.join(map(str, values))) > 11: continue
                    factor = rng.randrange(32)
                    identity = (tuple(sorted(values)), factor)
                    if identity in seen or identity[0] in frozen_lists: continue
                    rng.shuffle(values)
                    row = dict(values=values, factor=factor, answer=(a + b) * factor)
                    if pairs(row) & forbidden: continue
                    break
                else: raise AssertionError('bounded distinct-chain selection exhausted')
                seen.add(identity)
                if split == 'train': train_pairs |= pairs(row)
                else: development_pairs |= pairs(row)
                name = f'chain-{split}-n{length}-{index:03d}'
                row.update(id=name, case_id=name, split=split, length=length,
                           variant=variant, question=f'Sort {values}, add the two smallest, multiply by {factor}.')
                result.append(row)
    assert not train_pairs & set(excluded)
    assert all(not pairs(r) & train_pairs for r in result if r['split'] == 'heldout')
    return result


def chain_targets(tokens, prompt_end, calls, replies, fixtures, answer):
    """Whole-document origins and next-token targets, with exact disjoint spans."""
    tokens = np.asarray(tokens, dtype=np.int64)
    origin = np.full(len(tokens), -1, np.int64)
    spans = [(0, prompt_end, 0)] + [(a, b, 1) for a, b in calls]
    spans += [(a, b, 2) for a, b in replies] + [(a, b, 4) for a, b in fixtures]
    spans.append((*answer, 3))
    for a, b, role in spans:
        assert 0 <= a <= b <= len(tokens) and np.all(origin[a:b] == -1)
        origin[a:b] = role
    assert np.all(origin >= 0) and len(calls) == len(replies) == 3
    assert answer[1] == len(tokens) and tokens[-1] == 4
    mask = np.isin(origin, [1, 3]).astype(np.int64)
    assert mask[-1] == 1 and mask[0] == 0
    return origin, mask, np.where(mask[1:] == 1, tokens[1:], -1)


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    old = read(P.SEED / 'plan.json'); diverse = read(STAGE / 'model_call_diverse_v2/plan.json')
    excluded = {tuple(p) for p in old['excluded_pairs'] + diverse['development_pairs']}
    excluded |= {tuple(sorted((r['a'], r['b']))) for r in old['rows'] + diverse['rows']}
    rows = select_cases(excluded, old['frozen_workload']['cases'])
    tok = Tokenizer.from_file(str(P.PACKAGE / 'tokenizer.json'))
    enc = OrdinaryEncoder(SimpleNamespace(tok=tok))
    encode = lambda text: enc.encode(text, add_special_tokens=False).ids
    policies = [
        'Use three remote CALLs in order: sort the list; calc add on the first two sorted values; calc mul on that sum and the factor. Wait for each reply. Answer only with the final number. CALL syntax: <|act_call|> JSON <|act_end|>. JSON has tool and arguments fields. Tools: sort(a,b,c?,d?,e?) and calc(a,b,op). Sort optional arguments are contiguous; calc op is add or mul.',
        'Solve this using remote sort followed by two remote calc calls. Read each reply before constructing the next call. Sort arguments a,b,c,d,e hold the input list in order; c,d,e are optional. Calculator arguments a,b,op use add then mul. Enclose each JSON object with tool and arguments fields in <|act_call|> and <|act_end|>. Return only the last result.',
        'Available remote tools are sort and calc. Send JSON {"tool":"sort","arguments":{...}} to order the values, then calc with op add for the two smallest, then calc with op mul for their sum and the multiplier. Tool arguments are named a,b,c,d,e for sort and a,b,op for calc. Use <|act_call|> and <|act_end|> around each JSON request. Await every reply, then give the final number.',
        'Perform the requested sort/add/multiply workflow through exactly three remote tool calls. Use sort with input positions a,b and optional contiguous c,d,e. Use calc with a,b,op for addition and multiplication. Emit <|act_call|>, JSON naming tool and arguments, then <|act_end|>. Build each later call from the earlier reply. After the third reply, answer with its numerical value.'
    ]
    pins = {}
    for name, source in [('teacher', STAGE / 'model_call_chain_teacher_v1_binary'),
                         ('open_loop', PROFILE / 'open_loop')]:
        shutil.copy2(source, out / name); pins[str(out / name)] = file_hash(out / name)
    for index, row in enumerate(rows):
        folder = out / row['split'] / row['id']; case = folder / 'case'; case.mkdir(parents=True)
        row['path'] = str(folder)
        prompt = []
        question = row['question'] if row['variant'] % 2 == 0 else f'Order the list {row["values"]}, sum its two lowest entries, and multiply that sum by {row["factor"]}.'
        for role, text in [('system', policies[row['variant']]), ('user', question)]:
            prompt += [tok.token_to_id(f'<|{role}|>'), *encode(text), tok.token_to_id('<|end|>')]
        prompt.append(tok.token_to_id('<|assistant|>'))
        lo = tok.token_to_id('<|act_tools|>'); assert not any(lo <= t < lo + 10 for t in prompt)
        inputs = dict(prompt=prompt, nonce=[20261113, 700, index, 1], limits=[512, 544], stops=[0, 1, 2, 3, 4])
        if row['split'] == 'train':
            inputs.update(calls=[3], **{'continue': [], 'answer': [*encode(str(row['answer'])), 4]})
            for i, call in enumerate(C.expected_calls(row)):
                items = list(call['arguments'].items())
                random.Random(index * 3 + i).shuffle(items)
                obj = dict(tool=call['tool'], arguments=dict(items))
                if index % 2: obj = dict(arguments=obj['arguments'], tool=obj['tool'])
                text = json.dumps(obj, separators=(', ', ': ') if index % 3 == 0 else (',', ':'))
                inputs[f'call{i}'] = [lo + 1, *encode(text), lo + 9]
        for name, value in inputs.items():
            path = case / f'{name}.npy'; np.save(path, np.array(value, np.int64)); pins[str(path)] = file_hash(path)
        save(folder / 'task.json', row); pins[str(folder / 'task.json')] = file_hash(folder / 'task.json')
    for path in [Path(__file__), ROOT / 'examples/actor_model_provider_chain_teacher_v1.tern',
                 ROOT / 'scripts/model_call_provider_episode_v3.py', ROOT / 'scripts/model_call_chain_v3.py',
                 P.SEED / 'plan.json', STAGE / 'model_call_diverse_v2/plan.json',
                 PROFILE / 'provider/deployment_v3.json', PROFILE / 'chain_study/plan.json']:
        pins[str(path)] = file_hash(path)
    for path in (PROFILE / 'provider').rglob('*.npy'): pins[str(path)] = file_hash(path)
    plan = dict(version=1, rows=rows, train_records=64, development_records=8, seed=20261113,
                excluded_pairs=sorted(excluded), train_pairs=sorted(set().union(*(pairs(r) for r in rows if r['split'] == 'train'))),
                frozen_workload=old['frozen_workload'], pins=pins, source_checkpoint=str(P.RAW),
                source_descriptor=read(PROFILE / 'chain_study/plan.json')['descriptors']['teacher'],
                scope='New real signed chains only; no frozen cases or existing evaluation pairs in TRAIN. CPU feasibility outputs are not training data.',
                mask='Supervise the three CALL spans and final numerical answer plus chat-end; mask prompt, protected replies and any inter-call fixtures.',
                training_started=False, promoted=False)
    save(out / 'plan.json', plan); (out / 'REGISTERED.sha256').write_text(file_hash(out / 'plan.json') + '\n')
    print(json.dumps(dict(train=64, development=8, plan_sha256=file_hash(out / 'plan.json'))), flush=True)


def verify(out):
    assert file_hash(out / 'plan.json') == (out / 'REGISTERED.sha256').read_text().strip()
    plan = read(out / 'plan.json')
    for name, digest in plan['pins'].items(): assert file_hash(name) == digest, name
    return plan


def teacher(out):
    plan = verify(out)
    env = {**os.environ, **read(STAGE / 'model_call_diverse_training_v1/preregister.json')['env']}
    for row in plan['rows']:
        if row['split'] != 'train': continue
        folder = Path(row['path'])
        if (folder / 'guard.json').exists():
            g = read(folder / 'guard.json'); assert g['code'] == 0 and g['stop'] is None
            continue
        assert not (folder / 'execution.json').exists()
        command = [sys.executable, '-m', 'scripts.model_call_provider_episode_v3', '--step', str(P.RAW),
                   '--package', str(P.PACKAGE), '--service', str(P.SERVICE), '--profile', str(PROFILE / 'provider'),
                   '--out', str(folder), '--lock', str(STAGE / 'exclusive_model.lock'), '--model-binary', str(out / 'teacher'),
                   '--service-binary', str(P.SERVICE / 'native_skill_rpc'), '--mode', 'teacher']
        g = P.run_child(command, cwd=ROOT, env=env, log=folder / 'guard.log', seconds=180, cap_kib=12 * 1024 * 1024)
        save(folder / 'guard.json', g)
        print(json.dumps(dict(case=row['id'], code=g['code'], stop=g['stop'], seconds=g['seconds'])), flush=True)
        assert g['code'] == 0 and g['stop'] is None


def seal(out):
    plan = verify(out); root = out / 'dataset'; root.mkdir(exist_ok=False)
    groups = defaultdict(list); sources = {}; audits = []; total = 0
    packet = WireGraph(PROFILE / 'wire/packet')
    for row in plan['rows']:
        if row['split'] != 'train': continue
        folder = Path(row['path']); case = folder / 'case'
        audit = C.score_case(folder, row, 'teacher', plan['source_descriptor'], out / 'teacher')
        assert audit['conformance_pass'] and audit['provider_calls'] == 3
        position = np.load(folder / 'model.positions.npy'); assert position[1] == 0
        tokens = np.load(folder / 'model.arena.npy')[:int(position[0])]
        prompt = np.r_[0, np.load(case / 'prompt.npy')]; assert np.array_equal(tokens[:len(prompt)], prompt)
        calls = []; replies = []; fixtures = []; cursor = len(prompt)
        for i, binding in enumerate(audit['bindings']):
            call = np.load(case / f'call{i}.npy'); a = cursor; b = a + len(call)
            assert np.array_equal(tokens[a:b], call) and b == binding['reply_start']
            calls.append((a, b)); replies.append((b, binding['reply_end'])); cursor = binding['reply_end']
            assert np.array_equal(packet.step(np.load(case / f'call{i}.packet_input.npy')), np.load(case / f'call{i}.packet.npy'))
            for j in range(len(call)):
                t = np.load(case / f'call{i}.token{j}.trace.npy')
                assert t[0] == 0 and t[1] == call[j] and t[2] == 0 and t[12] == 0 and t[13] == 1 and t[14] == 0 and t[6] == a + j + 1
            if i < 2:
                fixture = np.load(case / 'continue.npy'); end = cursor + len(fixture)
                assert np.array_equal(tokens[cursor:end], fixture); fixtures.append((cursor, end)); cursor = end
        start = int(np.load(folder / 'model.answer_start.npy')[0]); answer = np.load(case / 'answer.npy')
        assert start == cursor and np.array_equal(tokens[start:], answer) and answer[-1] == 4
        for j in range(len(answer)):
            t = np.load(case / f'answer{j}.trace.npy')
            assert t[0] == 0 and t[1] == answer[j] and t[2] == 0 and t[12] == 0 and t[13] == 1 and t[14] == 0 and t[6] == start + j + 1
        origin, mask, targets = chain_targets(tokens, len(prompt), calls, replies, fixtures, (start, len(tokens)))
        for name, array in [('tokens', tokens), ('origins', origin), ('mask', mask)]: np.save(folder / f'document.{name}.npy', array)
        metadata = dict(**row, family='signed.sort_add_mul', policy_call_spans=calls, protected_reply_spans=replies,
                        fixture_spans=fixtures, policy_answer_span=[start, len(tokens)], supervised_chat_end=True,
                        signed_frames_sha256=file_hash(folder / 'authenticated_frames.json'),
                        source_origin='actual full-model Metal teacher with three real signed requests and protected replies')
        groups[len(tokens) - 1].append((tokens[:-1], targets, metadata)); total += int(mask.sum()); audits.append(audit)
        for name in ('execution.json', 'guard.json', 'requests.json', 'authenticated_frames.json', 'document.tokens.npy', 'document.origins.npy', 'document.mask.npy'):
            sources[str(folder / name)] = file_hash(folder / name)
    assert len(audits) == 64
    shards = []
    for n, rows in sorted(groups.items()):
        folder = root / 'native' / f'N{n:04d}_000'; folder.mkdir(parents=True)
        np.save(folder / 'tokens.npy', np.stack([r[0] for r in rows])); np.save(folder / 'targets.npy', np.stack([r[1] for r in rows])[:, None, :])
        (folder / 'records.jsonl').write_text(''.join(json.dumps(r[2], sort_keys=True) + '\n' for r in rows))
        shards.append(dict(path=str(folder.relative_to(root)), N=n, S=len(rows), K=0,
                           supervised_targets=sum(int(np.count_nonzero(r[1] >= 0)) for r in rows),
                           files={p.name: file_hash(p) for p in folder.iterdir()}))
    pools = {p: dict(source_records=0, supervised_targets=0, shards=[]) for p in POOL_ORDER}
    pools['native'] = dict(source_records=64, supervised_targets=total, shards=shards)
    manifest = dict(format='tern-stage1-individual-whole-problems-v2', split='train', records=64, pools=pools,
                    supervised_targets=total, supervised_chat_end_targets=64, signed_requests=192, protected_replies=192,
                    by_list_length=dict(Counter(r['length'] for r in plan['rows'] if r['split'] == 'train')),
                    tokenizer_sha256=file_hash(P.PACKAGE / 'tokenizer.json'), source_pins=sources,
                    plan_sha256=file_hash(out / 'plan.json'), packing=False, padding=False, clipping=False, repeated_filler=False,
                    origin_classes={'0': 'prompt', '1': 'policy_call', '2': 'protected_reply', '3': 'policy_answer', '4': 'fixture'},
                    scope=plan['scope'], mask=plan['mask'])
    save(out / 'teacher_audit.json', dict(cases=64, passed=64, signed_requests=192, protected_replies=192, rows=audits))
    save(root / 'manifest.json', manifest); (root / 'SEALED.sha256').write_text(file_hash(root / 'manifest.json') + '\n')
    print(json.dumps(dict(records=64, targets=total, signed_requests=192, manifest_sha256=file_hash(root / 'manifest.json'))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'teacher', 'seal'))
    parser.add_argument('--out', type=Path, required=True); args = parser.parse_args()
    {'prepare': prepare, 'teacher': teacher, 'seal': seal}[args.action](args.out)
