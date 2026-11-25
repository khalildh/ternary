"""Fresh matched schema/operand diagnostic, never a replacement acceptance test."""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_chain_mix_v1 as M
from scripts import model_call_seed_pilot as P
from scripts import model_call_schema_metrics_v1 as S
from tfs.native_cases import OrdinaryEncoder
from tfs.native_capability import file_hash

OLD = P.STAGE / 'model_call_chain_joint_v1'
REPAIR = P.STAGE / 'model_call_dictionary_repair_v1'
CONDITIONS = ('placeholder_chain', 'concrete_chain', 'sort_only', 'arguments_only')
CHAIN = ('Use exactly three remote CALLs. First sort the supplied list with tool sort, using a,b and optional c,d,e in order with no gaps. '
         'Wait for its reply. Then call calc with op add on the two smallest returned values. Wait for its reply. '
         'Finally call calc with op mul on that returned sum and the requested factor. Wait for its reply, then answer only with the number. ')
SORT = ('Use exactly one remote CALL. Sort the supplied list with tool sort, using a,b and optional c,d,e in order with no gaps. '
        'Wait for its reply, then answer only with the sorted values separated by commas. Ignore the multiplier; do not add or multiply. ')
ARGUMENTS = ('The tool has already been fixed to sort. Do not call any tool, sort, or calculate. '
             'Return only the JSON arguments object mapping a,b and optional c,d,e in order with no gaps to the supplied input values. '
             'Do not include tool or arguments wrapper fields, CALL markers, or explanations. Ignore the multiplier. ')
PLACEHOLDER = 'CALL format: <|act_call|>{"tool":NAME,"arguments":ARGS}<|act_end|>. '
CONCRETE = 'CALL format: <|act_call|>{"tool":"sort","arguments":{"a":0,"b":1}}<|act_end|>. '
ARGUMENT_EXAMPLE = 'Argument object format: {"a":0,"b":1}. '
SCHEMA = ('sort accepts 2..5 integers 0..999 with at most eleven result digit/comma tokens; '
          'calc arguments are a,b,op and operands 0..31.')
POLICIES = dict(placeholder_chain=CHAIN + PLACEHOLDER + SCHEMA, concrete_chain=CHAIN + CONCRETE + SCHEMA,
                sort_only=SORT + CONCRETE + SCHEMA, arguments_only=ARGUMENTS + ARGUMENT_EXAMPLE + SCHEMA)


def exclusions(pin):
    manifest_path = OLD / 'dataset/manifest.json'; manifest = D.read(manifest_path); pin(manifest_path)
    pairs = set(map(tuple, manifest['reserved_calc_pairs'])); lists = set(map(tuple, manifest['reserved_sort_lists']))
    for name in ('model_call_learning_v1', 'model_call_diverse_v2'):
        path = P.STAGE / name / 'plan.json'; pin(path); prior = D.read(path)
        for row in prior['rows']: pairs.add(tuple(sorted((row['a'], row['b']))))
        for row in prior.get('frozen_workload', {}).get('cases', []): lists.add(tuple(sorted(row['values'])))
    path = P.STAGE / 'model_call_chain_data_v1/plan.json'; pin(path)
    for row in D.read(path)['rows']:
        pairs |= D.pairs(row); lists.add(tuple(sorted(row['values'])))
    schema = D.read(P.PACKAGE / 'tools.json'); pin(P.PACKAGE / 'tools.json')
    for shard in manifest['pools']['native']['shards']:
        path = OLD / 'dataset' / shard['path'] / 'tokens.npy'; pin(path)
        a, b = M.numeric_operands(np.load(path)[0], schema); pairs |= a; lists |= b
    return pairs, lists


def select_cases(forbidden_pairs, forbidden_lists):
    rng = random.Random(20261120); used_pairs = set(forbidden_pairs); used_lists = set(forbidden_lists); rows = []
    # Reserve the constrained long/mixed-width lists first; outcome-independent.
    for length in (5, 4, 3, 2):
        for index in (1, 0):
            for trial in range(1000000):
                a, b = sorted(rng.sample(range(2, 17), 2))
                if a + b > 31 or (a, b) in used_pairs: continue
                tail = rng.sample(list(range(b + 1, 32)), length - 2)
                if index == 1 and tail: tail[-1] = rng.randrange(100, 1000)
                values = [a, b, *tail]
                if len(set(values)) != length or len(','.join(map(str, values))) > 11: continue
                if tuple(sorted(values)) in used_lists: continue
                choices = [f for f in range(2, 32) if tuple(sorted((a + b, f))) not in used_pairs
                           and tuple(sorted((a + b, f))) != (a, b)]
                if not choices: continue
                factor = rng.choice(choices); rng.shuffle(values)
                if length > 3:
                    values.remove(a); values.append(a)
                if values == sorted(values): values.reverse()
                row = dict(case_id=f'schema-n{length}-{index:03d}', length=length, values=values, factor=factor,
                           answer=(a + b) * factor, mixed_width_variant=index, selection_trials=trial + 1)
                assert not D.pairs(row) & used_pairs
                if length > 3: assert sum(sorted(values[:3])[:2]) * factor != row['answer']
                break
            else: raise AssertionError('Fresh bounded case selection exhausted')
            used_pairs |= D.pairs(row); used_lists.add(tuple(sorted(values))); rows.append(row)
    return sorted(rows, key=lambda r: r['case_id'])


def prepare(out):
    original = P.verify(REPAIR); protected = dict(original['protected_pins'])
    def pin(path): protected[str(path)] = file_hash(path)
    identities = {}
    for arm, root in [('joint', OLD), ('repair', REPAIR)]:
        for name in ('preregister.json', 'PREREGISTERED.sha256', 'checkpoint.json', 'candidate_descriptor.json', 'result.json',
                     'chain_evaluation/plan.json', 'chain_evaluation/frozen_receipt.json', 'chain_evaluation/development_receipt.json'):
            pin(root / name)
        inventory = D.read(root / 'checkpoint.json'); descriptor = D.read(root / 'candidate_descriptor.json')
        for name, digest in inventory['files'].items():
            path = Path(inventory['path']) / name; assert file_hash(path) == digest; pin(path)
        identities[arm] = dict(checkpoint=inventory['path'], checkpoint_sha256=descriptor['pins']['checkpoint_sha256'], descriptor_id=descriptor['descriptor_id'])
    pin(REPAIR / 'dictionary_repair_audit.json')
    for path in (Path(__file__), Path(S.__file__), Path(M.__file__), Path(D.__file__), Path(P.__file__), Path(S.C.__file__), Path(S.FT.__file__),
                 Path(__file__).with_name('model_call_provider_episode_v3.py'), D.PROFILE / 'open_loop', P.SERVICE / 'native_skill_rpc'):
        pin(path)
    for path in (D.PROFILE / 'provider').rglob('*'):
        if path.is_file(): pin(path)
    forbidden_pairs, forbidden_lists = exclusions(pin); cases = select_cases(forbidden_pairs, forbidden_lists)
    assert len(cases) == 8 and Counter(r['length'] for r in cases) == {2: 2, 3: 2, 4: 2, 5: 2}
    assert all(0 not in r['values'] and 1 not in r['values'] for r in cases)
    assert POLICIES['placeholder_chain'].replace(PLACEHOLDER, CONCRETE) == POLICIES['concrete_chain']
    out.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(P.PACKAGE / 'tokenizer.json')); enc = OrdinaryEncoder(SimpleNamespace(tok=tok))
    encode = lambda s: enc.encode(s, add_special_tokens=False).ids
    rows = []; prompt_lengths = []
    for index, case in enumerate(cases):
        user = f"Values: {case['values']}. Multiplier: {case['factor']}."
        for condition in CONDITIONS:
            prompt = []
            for role, text in [('system', POLICIES[condition]), ('user', user)]:
                prompt += [tok.token_to_id(f'<|{role}|>'), *encode(text), tok.token_to_id('<|end|>')]
            prompt.append(tok.token_to_id('<|assistant|>')); prompt_lengths.append(len(prompt))
            lo = tok.token_to_id('<|act_tools|>'); assert not any(lo <= t < lo + 10 for t in prompt)
            assert len(prompt) + 1 + 512 + 3 * 13 < 1024
            common = dict(prompt=prompt, nonce=[20261109, 356, index, 1], limits=[512, 544], stops=[0, 1, 2, 3, 4])
            for checkpoint in ('joint', 'repair'):
                folder = out / 'episodes' / checkpoint / condition / case['case_id']; inputs = folder / 'case'; inputs.mkdir(parents=True)
                row = dict(case, checkpoint=checkpoint, condition=condition, path=str(folder), user=user, policy=POLICIES[condition])
                for name, value in common.items():
                    path = inputs / f'{name}.npy'; np.save(path, np.asarray(value, dtype=np.int64)); pin(path)
                D.save(folder / 'task.json', row); pin(folder / 'task.json'); rows.append(row)
            left, right = rows[-2:]
            for name in common:
                assert file_hash(Path(left['path']) / 'case' / f'{name}.npy') == file_hash(Path(right['path']) / 'case' / f'{name}.npy')
    rng = random.Random(20261121); blocks = [rows[i:i + 2] for i in range(0, len(rows), 2)]
    rng.shuffle(blocks)
    for block in blocks: rng.shuffle(block)
    schedule = [r for block in blocks for r in block]
    plan = dict(format='fresh-schema-operand-diagnostic-v1', cases=cases, rows=schedule, checkpoints=identities,
        policies=POLICIES, conditions=list(CONDITIONS), episodes=64, case_selection_seed=20261120, execution_order_seed=20261121,
        budget=dict(calls=8, tokens=512, context=1024), prompt_lengths=dict(min=min(prompt_lengths), max=max(prompt_lengths)),
        protected_pins=protected, env=original['env'], binary=str(D.PROFILE / 'open_loop'), profile=str(D.PROFILE / 'provider'),
        exclusions=dict(calculator_pairs=sorted(forbidden_pairs), canonical_input_lists=sorted(forbidden_lists),
            source_scope='Known signed TRAIN, development and frozen cases plus selected native replay and reserved VALID operands. No claim of disjointness from unknown pretraining.',
            overlap_calculator_pairs=0, overlap_canonical_lists=0, no_test_data_read=True),
        contrasts=dict(placeholder_vs_concrete='Same task, policy except CALL example, input order, nonce, budget and model. Changes NAME/ARGS placeholders to a valid two-argument example; does not isolate NAME from ARGS or example length.',
            concrete_vs_sort_only='Same concrete example/schema and user data; removes later arithmetic and the need to plan three calls.',
            arguments_only='No tool choice, sorting, service execution or arithmetic is requested. Tests reproducing all operands in a JSON argument map. No autonomous-call or chain success credit.'),
        measurements=['all attempted frames, including malformed/unclosed', 'valid first sort schema plus authenticated admission',
            'all original operands by multiset, even if tool field invalid', 'exact positional arguments', 'exact attempt counts and canonical field-exact attempts (commutative reversal allowed separately by unchanged chain scorer)',
            'three-of-four/five operand coverage and narrower literal prefix truncation separately', 'signed native request and protected reply correspondence',
            'unchanged full-chain dependency/answer scorer for chain arms only'],
        interpretation='Descriptive paired diagnostic, two cases per length; no significance claim or causal attention claim. Invalid syntax remains invalid even when arguments are extractable. Integer a-e coverage ignores unrelated fields; strict schema and exact argument checks do not. Canonical attempt equality preserves operand positions, while the unchanged chain scorer permits reversed commutative calc operands. Truncating to the first three supplied values changes every longer-list answer.',
        future_candidate_gates=dict(native_answers=65, native_exact_calls=67, native_both=59,
            successful_dictionary_answers=14, successful_dictionary_exact_calls=21, successful_dictionary_answer_transitions=21,
            missing_dictionary_cases_preserved=2, max_language_ce_delta_from_RAW=.03,
            existing_frozen_chain_and_single_call_gates_unchanged=True, reference_result_sha256=file_hash(REPAIR / 'result.json'),
            reference_dictionary_audit_sha256=file_hash(REPAIR / 'dictionary_repair_audit.json')),
        policy='Diagnostic only. No training, checkpoint selection, promotion, frozen prompt/case/scorer modifications, outcome-driven retries or additional cases.',
        training_started=False, promoted=False)
    D.save(out / 'plan.json', plan); (out / 'REGISTERED.sha256').write_text(file_hash(out / 'plan.json') + '\n')
    verify(out)
    print(json.dumps(dict(episodes=64, cases=cases, plan_sha256=file_hash(out / 'plan.json'), prompt_lengths=plan['prompt_lengths'])), flush=True)


def verify(out):
    assert file_hash(out / 'plan.json') == (out / 'REGISTERED.sha256').read_text().strip()
    plan = D.read(out / 'plan.json')
    for name, digest in plan['protected_pins'].items(): assert file_hash(name) == digest, name
    return plan


def run(out):
    plan = verify(out); tok = Tokenizer.from_file(str(P.PACKAGE / 'tokenizer.json'))
    bases = {t['kind']: t['lo'] for t in D.read(P.PACKAGE / 'tools.json')['tools']}
    for index, row in enumerate(plan['rows']):
        folder = Path(row['path'])
        if not (folder / 'guard.json').exists():
            assert not (folder / 'execution.json').exists(), 'Partial execution requires inspection, not a retry'
            command = [sys.executable, '-m', 'scripts.model_call_provider_episode_v3', '--step', plan['checkpoints'][row['checkpoint']]['checkpoint'],
                '--package', str(P.PACKAGE), '--service', str(P.SERVICE), '--profile', plan['profile'], '--out', str(folder),
                '--lock', str(P.STAGE / 'exclusive_model.lock'), '--model-binary', plan['binary'],
                '--service-binary', str(P.SERVICE / 'native_skill_rpc'), '--mode', 'open_loop']
            guard = P.run_child(command, cwd=D.ROOT, env={**os.environ, **plan['env']}, log=folder / 'guard.log', seconds=180, cap_kib=12 * 1024 * 1024)
            D.save(folder / 'guard.json', guard)
        result = S.score(folder, row, plan['checkpoints'][row['checkpoint']], Path(plan['binary']), tok, bases)
        if (folder / 'score.json').exists(): assert D.read(folder / 'score.json') == result
        else: D.save(folder / 'score.json', result)
        print(json.dumps(dict(completed=index + 1, total=64, checkpoint=row['checkpoint'], condition=row['condition'], case=row['case_id'],
            valid_first=result['first_valid_sort'], all_operands=result['first_all_operands_even_if_invalid'],
            attempts=result['attempt_count'], full_dependency=result['full_dependency_success'], argument_probe=result['argument_probe'], seconds=result['seconds'])), flush=True)
    verify(out)


def aggregate(rows):
    probe = rows[0]['condition'] == 'arguments_only'; chain = rows[0]['condition'].endswith('_chain')
    keys = ('first_valid_sort', 'first_all_operands_even_if_invalid', 'first_arguments_exact_even_if_invalid',
            'first_exact_request_and_reply', 'first_NAME_derived', 'first_trailing_omission', 'first_three_of_long_list', 'exact_attempt_count')
    return dict(cases=len(rows), **{k: sum(r[k] for r in rows) if not probe else None for k in keys},
        canonical_exact_attempts=sum(r['canonical_exact_attempts'] for r in rows), attempted_frames=sum(r['attempt_count'] for r in rows),
        attempts_distribution=dict(Counter(str(r['attempt_count']) for r in rows)), provider_calls=sum(r['provider_calls'] for r in rows),
        full_dependency_successes=sum(r['full_dependency_success'] for r in rows) if chain else None,
        argument_only_exact=sum(r['argument_probe']['pass'] for r in rows) if probe else None,
        argument_only_all_operands=sum(r['argument_probe']['all_operands'] for r in rows) if probe else None)


def report(out, portable):
    plan = verify(out); results = []; pins = {}
    for row in plan['rows']:
        folder = Path(row['path']); result = D.read(folder / 'score.json')
        assert result['case'] == row['case_id'] and all(result[k] == row[k] for k in ('checkpoint', 'condition'))
        for name, digest in result['evidence_sha256'].items(): assert file_hash(folder / name) == digest
        pins[str(folder / 'score.json')] = file_hash(folder / 'score.json'); results.append(result)
    assert len(results) == 64
    summary = {}; by_length = {}; paired = []
    for checkpoint in plan['checkpoints']:
        summary[checkpoint] = {}; by_length[checkpoint] = {}
        for condition in CONDITIONS:
            rows = [r for r in results if r['checkpoint'] == checkpoint and r['condition'] == condition]
            assert len(rows) == 8; summary[checkpoint][condition] = aggregate(rows)
            by_length[checkpoint][condition] = {str(n): aggregate([r for r in rows if r['length'] == n]) for n in range(2, 6)}
        for case in plan['cases']:
            rows = {r['condition']: r for r in results if r['checkpoint'] == checkpoint and r['case'] == case['case_id']}
            paired.append(dict(checkpoint=checkpoint, case=case['case_id'], length=case['length'],
                conditions={k: {key: r[key] for key in ('first_valid_sort', 'first_all_operands_even_if_invalid', 'first_NAME_derived',
                    'first_trailing_omission', 'first_three_of_long_list', 'full_dependency_success', 'argument_probe')} for k, r in rows.items()}))
    result = dict(format='fresh-schema-operand-diagnostic-result-v1', plan_sha256=file_hash(out / 'plan.json'),
        checkpoints=plan['checkpoints'], cases=plan['cases'], episodes=64, summary=summary, by_length=by_length, paired=paired,
        rows=results, evidence_pins=pins, future_candidate_gates=plan['future_candidate_gates'],
        limitations=plan['interpretation'], contrasts=plan['contrasts'], frozen_acceptance_unchanged=True,
        training_started=False, promoted=False, seconds=sum(r['seconds'] for r in results))
    D.save(out / 'result.json', result); D.save(portable, result)
    print(json.dumps(dict(summary=summary, seconds=result['seconds'], training_started=False, promoted=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'run', 'report'))
    parser.add_argument('--out', required=True, type=Path); parser.add_argument('--portable', type=Path)
    args = parser.parse_args()
    if args.action == 'report':
        assert args.portable is not None
        report(args.out, args.portable)
    else: {'prepare': prepare, 'run': run}[args.action](args.out)
