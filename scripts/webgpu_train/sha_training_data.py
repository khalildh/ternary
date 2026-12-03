"""Bounded, provenance-preserving policy windows from verified SHA teachers.

The full supplied trace must pass the compiled artifact verifier first. Windows
are literal contiguous slices, without rewriting tokens or loss masks. They
teach short contexts; equivalence to full-history model states is not claimed.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from crowd import agent_package as P
from scripts.webgpu_train.workflow_data import import_verified


def policy_windows(record, max_tokens=256, context_tokens=128):
    if record['split'] != 'train' or record['family'] != 'sha_retention':
        raise ValueError('only new SHA training records may be windowed')
    ids, masks, origins = (record[k] for k in ('token_ids', 'loss_mask', 'origins'))
    if (max_tokens < 2 or context_tokens < 1 or not ids or masks[0] != 0 or
            len(ids) != len(masks) or len(ids) != len(origins) or
            any(m != int(o == 'policy') for m, o in zip(masks, origins))):
        raise ValueError('invalid source masks or window bounds')
    windows = []
    position = previous_end = 0
    while position < len(ids):
        if not masks[position]:
            position += 1
            continue
        start = position
        while position < len(ids) and masks[position]:
            position += 1
        end = position
        if end - start >= max_tokens:
            raise ValueError('policy span exceeds bounded context; do not silently drop targets')
        left = max(previous_end, start - min(context_tokens, max_tokens - (end - start)))
        if left >= start or masks[left] != 0:
            raise ValueError('window must start with an existing untrained context token')
        row = copy.deepcopy(record)
        for key in ('token_ids', 'loss_mask', 'origins'):
            row[key] = record[key][left:end]
        row.update(trace_id=record['trace_id'] + ':policy-window:' + str(len(windows)),
                   source_trace_id=record['trace_id'], source_record_sha256=P.digest(record),
                   source_token_start=left, source_token_end=end,
                   training_scope='contiguous short-context policy window from a fully verified supplied trace')
        windows.append(row)
        previous_end = end
    if not windows or sum(sum(r['loss_mask']) for r in windows) != sum(masks):
        raise ValueError('windowing lost or duplicated supervised tokens')
    return windows


def augment(campaign, source, proof, proof_pin, output):
    campaign, output = Path(campaign), Path(output)
    if json.loads((Path(source) / 'manifest.json').read_text())['split'] != 'train':
        raise ValueError('augmentation source must be the generated train split')
    original = json.loads((campaign / 'source-package.json').read_text())
    existing = json.loads((campaign / 'curriculum.json').read_text())
    if existing['package_id'] != original['package_id']:
        raise ValueError('source curriculum binding differs')
    imported = import_verified(source, proof, proof_pin, original, 'train')
    if any(item['record']['family'] != 'sha_retention' for item in imported):
        raise ValueError('unexpected augmentation family')
    pin = P.J.file_sha(__file__)
    rows, receipts = [], {}
    for item in imported:
        for row in policy_windows(item['record']):
            rid = P.digest(row)
            rows.append(row)
            receipts[rid] = dict(record_sha256=rid, package_id=original['package_id'],
                verifier_sha256=pin, evidence_class='fixture',
                source_proof_sha256=proof_pin, case_proof_sha256=item['case_proof_sha256'],
                scope=row['training_scope'])
    admitted = P.select_curriculum(rows, receipts, original,
        verifier_pins={'verified_sha_policy_windows': pin},
        receipt_verifier=lambda r, receipt, _: receipt == receipts.get(P.digest(r)))
    result = copy.deepcopy(existing)
    old_ids = {x['record']['trace_id'] for x in result['examples']}
    if old_ids.intersection(r['trace_id'] for r in rows):
        raise ValueError('training records already present')
    result['examples'].extend(admitted['examples'])
    output.mkdir(parents=True, exist_ok=False)
    (output / 'curriculum.json').write_bytes(P.canonical(result))
    report = dict(source_proof_sha256=proof_pin, source_curriculum_sha256=P.J.file_sha(campaign / 'curriculum.json'),
        implementation_sha256=pin, cases=len(imported), windows=len(rows),
        max_context=max(len(r['token_ids']) for r in rows),
        supervised_tokens=sum(sum(r['loss_mask']) for r in rows),
        original_masks_preserved=True, all_policy_tokens_covered_once=True,
        scope='new training-only SHA coverage; original validation and heldout inputs unchanged')
    (output / 'report.json').write_bytes(P.canonical(report))
    return report


def audit(campaign, source, proof, proof_pin, output):
    campaign, output = Path(campaign), Path(output)
    if json.loads((Path(source) / 'manifest.json').read_text())['split'] != 'final':
        raise ValueError('audit source must be the generated final split')
    model = P.check_package(campaign / 'package')
    items = import_verified(source, proof, proof_pin, model, 'heldout')
    rows = [x['record'] for x in items]
    if not rows or any(r['family'] != 'sha_retention' for r in rows):
        raise ValueError('expected complete SHA audit records')
    output.mkdir(parents=True, exist_ok=False)
    # Preserve full traces and each example's score, rather than short windows.
    groups = []
    for index, row in enumerate(rows):
        family = f'sha.audit.{index:03d}'
        directory = output / family
        directory.mkdir()
        np.asarray(row['token_ids'] + [0], '<u4').tofile(directory / 'valid.bin')
        np.asarray(row['loss_mask'] + [0], np.uint8).tofile(directory / 'valid.mask.bin')
        (directory / 'meta.json').write_bytes(P.canonical(dict(dtype='uint32', token_files=['valid.bin'])))
        groups.append(dict(family=family, seq=len(row['token_ids']), eval_tokens=len(row['token_ids']),
                           supervised_tokens=sum(row['loss_mask']), rows=1, record_sha256=P.digest(row)))
    (output / 'groups.json').write_bytes(P.canonical(groups))
    report = dict(cases=len(rows), source_proof_sha256=proof_pin, full_traces=True,
                  scope='fresh independent full-history SHA retention audit; never used for training')
    (output / 'provenance.json').write_bytes(P.canonical(report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['augment', 'audit'])
    for name in ('campaign', 'source', 'proof', 'proof_pin', 'output'):
        parser.add_argument(name)
    args = vars(parser.parse_args())
    mode = args.pop('mode')
    print(json.dumps((augment if mode == 'augment' else audit)(**args), indent=2))
