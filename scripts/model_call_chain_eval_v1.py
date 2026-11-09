"""Candidate-bound fresh development and unchanged frozen chain evaluation."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_chain_v3 as C
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash


def prepare(out):
    plan = P.verify(out)
    target = out / 'chain_evaluation'; target.mkdir(exist_ok=False)
    descriptor = D.read(out / 'candidate_descriptor.json')
    identity = dict(checkpoint=plan['candidate'], checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],
                    descriptor_id=descriptor['descriptor_id'])
    frozen = D.read(Path(plan['frozen_chain_source']) / 'plan.json')
    fresh = D.verify(Path(plan['chain_development_source']))
    arms = {}; pins = {}
    for arm, rows in [('frozen', frozen['arms']['raw']), ('development', [r for r in fresh['rows'] if r['split'] == 'heldout'])]:
        arms[arm] = []
        for row in rows:
            folder = target / arm / row['case_id']; case = folder / 'case'; case.mkdir(parents=True)
            for name in ('prompt.npy', 'nonce.npy', 'limits.npy', 'stops.npy'):
                source = Path(row['path']) / 'case' / name
                shutil.copy2(source, case / name)
                assert file_hash(source) == file_hash(case / name)
                pins[str(source)] = file_hash(source); pins[str(case / name)] = file_hash(case / name)
            clone = {**row, 'path': str(folder)}; D.save(folder / 'task.json', clone)
            pins[str(folder / 'task.json')] = file_hash(folder / 'task.json'); arms[arm].append(clone)
    binary = D.PROFILE / 'open_loop'; pins[str(binary)] = file_hash(binary)
    pins[str(Path(__file__))] = file_hash(Path(__file__))
    for path in (D.PROFILE / 'provider').rglob('*'):
        if path.is_file(): pins[str(path)] = file_hash(path)
    p = dict(arms=arms, identity=identity, binary=str(binary), pins=pins, frozen_plan_sha256=file_hash(Path(plan['frozen_chain_source']) / 'plan.json'),
             development_plan_sha256=file_hash(Path(plan['chain_development_source']) / 'plan.json'),
             budget=frozen['budget'], acceptance=frozen['acceptance'], promoted=False)
    D.save(target / 'plan.json', p); (target / 'REGISTERED.sha256').write_text(file_hash(target / 'plan.json') + '\n')


def run(out):
    train_plan = P.verify(out); target = out / 'chain_evaluation'
    assert file_hash(target / 'plan.json') == (target / 'REGISTERED.sha256').read_text().strip()
    plan = D.read(target / 'plan.json')
    for name, digest in plan['pins'].items(): assert file_hash(name) == digest, name
    for name, digest in D.read(out / 'checkpoint.json')['files'].items(): assert file_hash(Path(train_plan['candidate']) / name) == digest
    for arm, rows in plan['arms'].items():
        results = []
        for row in rows:
            folder = Path(row['path'])
            if not (folder / 'guard.json').exists():
                command = [sys.executable, '-m', 'scripts.model_call_provider_episode_v3', '--step', train_plan['candidate'],
                           '--package', str(P.PACKAGE), '--service', str(P.SERVICE), '--profile', str(D.PROFILE / 'provider'),
                           '--out', str(folder), '--lock', str(P.STAGE / 'exclusive_model.lock'), '--model-binary', plan['binary'],
                           '--service-binary', str(P.SERVICE / 'native_skill_rpc'), '--mode', 'open_loop']
                guard = P.run_child(command, cwd=D.ROOT, env={**os.environ, **train_plan['env']}, log=folder / 'guard.log', seconds=180, cap_kib=12 * 1024 * 1024)
                D.save(folder / 'guard.json', guard)
            else: guard = D.read(folder / 'guard.json')
            assert guard['code'] == 0 and guard['stop'] is None
            result = C.score_case(folder, row, arm, plan['identity'], Path(plan['binary']))
            results.append(result)
            print(json.dumps(dict(arm=arm, case=row['case_id'], passed=result['autonomous_pass'], calls=result['provider_calls'], seconds=guard['seconds'])), flush=True)
        receipt = dict(arm=arm, checkpoint=plan['identity'], cases=len(results), passes=sum(r['autonomous_pass'] for r in results),
                       provider_calls=sum(r['provider_calls'] for r in results), rows=results,
                       evaluation_plan_sha256=file_hash(target / 'plan.json'), promoted=False)
        D.save(target / f'{arm}_receipt.json', receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('prepare', 'run')); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(); {'prepare': prepare, 'run': run}[args.action](args.out)
