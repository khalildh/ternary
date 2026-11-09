"""Read-only observation of dictionary replay labels and post-reply behavior."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash


def audit(out):
    plan = P.verify(out)
    data = out / 'dataset'; manifest = D.read(data / 'manifest.json')
    tokenizer = Tokenizer.from_file(str(P.PACKAGE / 'tokenizer.json'))
    define = tokenizer.token_to_id('<|define|>'); done = tokenizer.token_to_id('<|dict_done|>')
    missing = tokenizer.token_to_id('<|dict_none|>')
    replay = []; families = Counter(); transition_targets = Counter(); missing_targets = Counter()
    for shard in manifest['pools']['native']['shards']:
        folder = data / shard['path']; records = [json.loads(l) for l in (folder / 'records.jsonl').read_text().splitlines()]
        for index, record in enumerate(records):
            if record['training_kind'] != 'native_replay' or not record['family'].startswith('dictionary.'): continue
            x = np.load(folder / 'tokens.npy')[index]; y = np.load(folder / 'targets.npy')[index, 0]
            positions = np.flatnonzero(x == done).tolist()
            transitions = [int(y[i]) for i in positions]
            missing_positions = np.flatnonzero(x == missing).tolist()
            after_missing = [int(y[i]) for i in missing_positions]; missing_targets.update(after_missing)
            families[record['family']] += 1; transition_targets.update(transitions)
            replay.append(dict(document_id=record['document_id'], family=record['family'], shard=shard['path'],
                               successful_reply_positions=positions, supervised_next_tokens=transitions,
                               missing_reply_positions=missing_positions, supervised_next_after_missing=after_missing,
                               tokens_sha256=file_hash(folder / 'tokens.npy'), targets_sha256=file_hash(folder / 'targets.npy')))
    gate = out / 'gates/tools'; gate_plan = D.read(gate / 'plan.json'); cases = []
    lengths = np.load(gate_plan['assets']['lengths']['path'])
    for row in gate_plan['selected']:
        if not row['family'].startswith('dictionary.'): continue
        case = row['case']; arrays = {}; bounds = {}
        for arm in ('start', 'seed2'):
            folder = gate / arm / f'case{case:03d}'; a = np.load(folder / 'actual.npy')
            progress = int((folder / 'actual.npy.progress').read_text())
            a = a[:progress]; starts = np.flatnonzero((a[:, 0] == define) & (a[:, 1] == 0) & (np.arange(len(a)) >= int(lengths[case])))
            start = int(starts[0]); end = next(i for i in range(start, len(a)) if a[i, 0] in (done, missing) and a[i, 1] == 1)
            assert end + 1 < len(a)
            arrays[arm] = a; bounds[arm] = (start, end)
        a = arrays['start']; b = arrays['seed2']; sa, ea = bounds['start']; sb, eb = bounds['seed2']
        same = np.array_equal(a[sa:ea + 1, :2], b[sb:eb + 1, :2])
        same_scope = np.array_equal(a[sa, 6:9], b[sb, 6:9]) and np.array_equal(a[ea, 9:12], b[eb, 9:12])
        assert same and same_scope and a[ea, 10] == 1 and b[eb, 10] == 1
        success = int(b[eb, 0]) == done
        assert b[eb + 1, 1] == 0
        if success: assert b[eb + 1, 0] == define
        else: assert b[eb + 1, 0] == a[ea + 1, 0] and b[eb + 1, 0] != define
        cases.append(dict(case=case, successful_lookup=success, first_call_token_role_span_identical=True, first_call_scope_status_identical=True,
            baseline_span=[sa, ea + 1], candidate_span=[sb, eb + 1],
            baseline_next_token=int(a[ea + 1, 0]), candidate_next_token=int(b[eb + 1, 0]),
            baseline_trace_sha256=file_hash(gate / 'start' / f'case{case:03d}' / 'actual.npy'),
            candidate_trace_sha256=file_hash(gate / 'seed2' / f'case{case:03d}' / 'actual.npy')))
    assert len(replay) == 93 and len(cases) == 23
    assert sum(c['successful_lookup'] for c in cases) == 21
    assert families == {'dictionary.lookup': 62, 'dictionary.compare_known_and_missing': 31}
    assert transition_targets == {define: 31}
    assert sum(missing_targets.values()) == 93 and missing_targets[define] == 0
    assert all(not r['successful_reply_positions'] for r in replay if r['family'] == 'dictionary.lookup')
    return dict(format='dictionary-transition-observation-v1', candidate=plan['candidate'],
        preregister_sha256=file_hash(out / 'preregister.json'), define_token=define, dict_done_token=done, dict_none_token=missing,
        replay_rows=93, replay_families=dict(families), successful_reply_transitions=31,
        supervised_define_after_success=31, supervised_direct_answer_after_success=0,
        missing_reply_transitions=93, missing_reply_next_token_counts=dict(missing_targets),
        valid_dictionary_cases=23, successful_valid_lookups=21, missing_valid_lookups=2,
        identical_first_call_and_result=23, candidate_immediate_second_define_after_success=21,
        candidate_second_define_after_missing=0,
        rows=replay, validation=cases,
        scope='Observed sealed-data/behavior match, not a causal intervention. Original training, checkpoints and gates remain unchanged. Any later repair must use holdout-disjoint TRAIN examples.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True); p.add_argument('--portable', type=Path, required=True)
    args = p.parse_args(); result = audit(args.out)
    D.save(args.out / 'dictionary_transition_audit.json', result); D.save(args.portable, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'validation')}))
