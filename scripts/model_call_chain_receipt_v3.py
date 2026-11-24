"""Publish completed v3 chain evidence without modifying registered inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts.model_call_chain_v3 import PACKAGE, verify
from tfs.native_capability import file_hash


def build(out):
    plan = verify(out)
    study = out / 'chain_study'
    tokenizer = Tokenizer.from_file(str(PACKAGE / 'tokenizer.json'))
    arms = {}
    for arm in ('teacher', 'raw', 'lab64'):
        source = study / f'{arm}_receipt.json'
        receipt = json.loads(source.read_text())
        assert receipt['study_plan_sha256'] == file_hash(study / 'plan.json')
        assert receipt['cases'] == 8 and receipt['promoted'] is False
        assert receipt['checkpoint'] == plan['descriptors'][arm]
        rows = {row['case']: row for row in receipt['rows']}
        assert set(rows) == {case['case_id'] for case in plan['arms'][arm]}
        resources = []
        for case in plan['arms'][arm]:
            folder = Path(case['path'])
            execution = json.loads((folder / 'execution.json').read_text())
            guard = json.loads((folder / 'guard.json').read_text())
            assert guard['code'] == 0 and guard['stop'] is None
            assert not guard['leftover_owned_pids'] and not guard['leftover_group_pids']
            row = rows[case['case_id']]
            assert row['execution_sha256'] == file_hash(folder / 'execution.json')
            assert row['guard_sha256'] == file_hash(folder / 'guard.json')
            resource = dict(
                case=case['case_id'], seconds=guard['seconds'],
                sampled_tokens=execution.get('sampled_tokens'),
                provider_calls=execution['provider_calls'],
                termination=np.load(folder / 'model.termination.npy').tolist()
                if arm != 'teacher' else None,
                evidence_sha256={name: file_hash(folder / name) for name in (
                    'authenticated_frames.json', 'requests.json',
                    'model.arena.npy', 'model.calls.npy',
                )},
            )
            if arm != 'teacher':
                traces = np.load(folder / 'model.sampled.npy')
                policy = [int(t[1]) for t in traces
                          if t[0] == 0 and t[2] == 0 and t[13] == 1 and t[14] == 0]
                resource.update(
                    committed_policy_tokens=len(policy),
                    policy_prefix=tokenizer.decode(policy[:32], skip_special_tokens=False),
                    policy_suffix=tokenizer.decode(policy[-16:], skip_special_tokens=False),
                    sampled_trace_sha256=file_hash(folder / 'model.sampled.npy'),
                )
            resources.append(resource)
        arms[arm] = dict(receipt=receipt, receipt_sha256=file_hash(source), resources=resources)
    return dict(
        version=3, study_plan_sha256=file_hash(study / 'plan.json'),
        frozen_workload=plan['frozen_workload'], budget=plan['budget'],
        acceptance=plan['acceptance'], scope=plan['scope'],
        device='Apple M4 Pro Metal',
        implementation=dict(
            tools=['calc', 'sort'], sort_items=[2, 5], sort_integer_range=[0, 999],
            contiguous_optional_fields=True, max_sort_result_tokens=11,
            request_body_limit=256, reply_body_limit=64, transport_byte_budget=512,
            native_service='combined calc/sort signed service',
            capability_separated_discovery=False,
        ),
        focused_tests=dict(compiled_v3_adapter_packet=22, chain_boundary_regressions=2),
        arms=arms, promoted=False,
        limitations=[
            'Teacher CALL tokens and inter-call operands are supplied fixtures, not learned decisions.',
            'Autonomous success requires all three signed requests, protected replies and the final answer before the first committed chat boundary.',
            'Matching the frozen chain alone does not establish general multi-step coordination.',
            'Lab64 previously failed native retention gates and remains an unpromoted laboratory checkpoint.',
            'Frozen workflow cases are evaluation/conformance only; no training or selection uses these cases.',
        ],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.out)
    with args.receipt.open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps({arm: data['receipt']['passes'] for arm, data in result['arms'].items()}))
