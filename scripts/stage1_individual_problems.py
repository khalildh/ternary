"""Materialize complete TRAIN problems as independent, exact-length integer rows.

Length grouping is storage only. Each row is one full problem, with its own BOS;
the consumer must reset context per row. This command never trains a model.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def canonical_digest(tokens):
    tokens = np.asarray(tokens, dtype='<u4')
    assert len(tokens) > 1 and tokens[0] == 0, 'complete BOS-first problem required'
    return hashlib.sha256(np.concatenate([tokens[1:], tokens[:1]]).tobytes()).hexdigest()


def whole_row(tokens, mask, expected_digest):
    """One next-token row; neither clip nor pad nor concatenate documents."""
    tokens = np.asarray(tokens, dtype='<i8')
    mask = np.asarray(mask, dtype='u1')
    assert len(tokens) == len(mask) and len(tokens) > 1
    assert canonical_digest(tokens) == expected_digest, 'whole-problem digest differs'
    assert np.all(mask <= 1) and mask[0] == 0
    assert tokens.min() >= 0 and tokens.max() < 179334
    inputs = tokens[:-1].copy()
    targets = np.where(mask[1:] == 1, tokens[1:], -1).astype('<i8')
    assert np.any(targets >= 0), 'all-masked problem'
    return inputs, targets


def unique_spans(path):
    spans = {}
    repeats = 0
    for line in Path(path).read_text().splitlines():
        _, start, length, digest = line.split('\t')
        start, length = int(start), int(length)
        value = (length, digest)
        if start in spans:
            assert spans[start] == value, 'conflicting repeated source offset'
            repeats += 1
        else:
            spans[start] = value
    return dict(sorted(spans.items())), repeats


def source_info(root, pool, receipt, pin):
    command = receipt['command']
    tokens, mask, spans = map(Path, [command[1], command[2], command[4]])
    assert sha(spans) == command[5], 'pack index pin differs'
    source = tokens.parent
    manifest_path = source/'manifest.json'
    assert sha(manifest_path) == receipt['source_manifest_sha256']
    manifest = read(manifest_path)
    pin(manifest_path, receipt['source_manifest_sha256'])
    pin(spans, command[5])
    if 'splits' in manifest:
        train = manifest['splits']['train']
        pin(tokens, train['tokens_sha256'])
        pin(source/'train.mask.bin', train['mask_sha256'])
        metadata = source/('contexts.jsonl' if pool == 'actors' else 'train.jsonl')
        digest = manifest['contexts_sha256'] if pool == 'actors' else manifest['provenance']['train_jsonl_sha256']
        pin(metadata, digest)
    else:
        for name in ['train.bin','train.mask.bin','train.jsonl']:
            pin(source/name, manifest['files'][name])
        metadata = source/'train.jsonl'
    if pool == 'reason_causal':
        pin(mask, receipt['causal_source_mask_sha256'])
        for name, digest in receipt['teacher_file_pins'].items():
            pin(source/name, digest)
    else:
        assert mask == source/'train.mask.bin'
    target_classes = None
    if pool == 'actors':
        target_classes = source/'train.targets.bin'
        pin(target_classes, manifest['splits']['train']['target_classes_sha256'])
    return dict(source=str(source),tokens=str(tokens),mask=str(mask),metadata=str(metadata),
                span_index=str(spans),target_classes=str(target_classes) if target_classes else None)


def metadata_index(path, pool):
    rows = {}
    heldout_ids = set()
    for line_number, line in enumerate(Path(path).open()):
        record = json.loads(line)
        if record['split'] != 'train':
            heldout_ids.add(record['id'])
            continue
        span = record['token_span'] if pool == 'reason_causal' else record['span']
        assert span[0] not in rows
        rows[span[0]] = (line_number, record, span)
    return rows, heldout_ids


def build(root, index_path, output):
    assert not output.exists(), 'preserve prior output; select a fresh directory'
    index = read(index_path)
    assert sha(index_path) == (index_path.parent/'SEALED.sha256').read_text().strip().split()[0]
    output.mkdir(parents=True)
    pins = {}
    def pin(path, digest=None):
        path = Path(path)
        actual = sha(path)
        assert digest is None or actual == digest, str(path)
        pins[str(path)] = actual
    pin(index_path)
    pin(Path(__file__))
    pools = {}
    for pool in ['native','actors','browser','reason_causal']:
        parent = index['data_pools'][pool]
        receipt_path = Path(parent['receipt_path'])
        pin(receipt_path, parent['receipt_sha256'])
        receipt = read(receipt_path)
        info = source_info(root, pool, receipt, pin)
        spans, repeats = unique_spans(info['span_index'])
        metadata, heldout_ids = metadata_index(info['metadata'], pool)
        assert set(metadata) == set(spans), 'TRAIN source/metadata span inventory differs'
        assert len(spans) == receipt['source_documents']
        tokens = np.memmap(info['tokens'], dtype='<u4', mode='r')
        mask = np.memmap(info['mask'], dtype='u1', mode='r')
        assert len(tokens) == len(mask)
        classes = np.memmap(info['target_classes'], dtype='u1', mode='r') if info['target_classes'] else None
        if classes is not None: assert len(classes) == len(tokens)
        groups = defaultdict(list)
        families = Counter()
        owners = set()
        seen_ids = set()
        cursor = 0
        for start, (length, digest) in spans.items():
            line_number, record, span = metadata[start]
            assert span == [start,start+length]
            assert start == cursor, 'source coverage has a gap, overlap or missing whole record'
            cursor += length
            assert record['id'] not in heldout_ids and record['id'] not in seen_ids
            seen_ids.add(record['id'])
            doc = tokens[start:start+length]
            assert canonical_digest(doc) == digest
            # Preserve, and independently authenticate, each historical identity format.
            if pool in ['native','reason_causal']:
                original = record.get('document_sha256',record.get('document_id'))
                assert original == digest
            elif pool == 'browser':
                original = record['document_sha256']
                assert original == hashlib.sha256(doc.astype('<u4').tobytes()).hexdigest()
            else:
                original = record['document_sha256']
                assert original == hashlib.sha256(doc.astype('<i8').tobytes()).hexdigest()
            # Native call offsets are relative to this uncut document.
            for call in record.get('calls',[]):
                if 'start' in call:
                    assert 0 <= call['start'] <= call['terminal'] < length
            family = record['family']
            families[family] += 1
            if 'owner' in record: owners.add(record['owner'])
            groups[length-1].append(dict(source_offset=start,source_length=length,
                source_metadata_line=line_number,document_id=record['id'],original_document_sha256=original,
                canonical_document_sha256=digest,family=family,owner=record.get('owner'),
                split='train',source_span=[start,start+length]))
        assert cursor == len(tokens), 'not all source tokens covered exactly once'
        folder = output/pool
        folder.mkdir()
        shards = []
        total_targets = 0
        class_counts = Counter()
        for n, records in sorted(groups.items()):
            # Bound both file size and metadata; grouping never joins rows in a context.
            for part, begin in enumerate(range(0,len(records),128)):
                rows = records[begin:begin+128]
                shard = folder/f'N{n:04d}_{part:03d}'
                shard.mkdir()
                inputs = np.empty((len(rows),n),dtype='<i8')
                targets = np.empty((len(rows),1,n),dtype='<i8')
                tc = np.empty((len(rows),n),dtype='u1') if classes is not None else None
                for i,row in enumerate(rows):
                    start,length=row['source_offset'],row['source_length']
                    inputs[i],targets[i,0]=whole_row(tokens[start:start+length],mask[start:start+length],row['canonical_document_sha256'])
                    row.update(index=i,supervised_targets=int(np.count_nonzero(targets[i,0]>=0)),last_source_token=int(tokens[start+length-1]))
                    total_targets += row['supervised_targets']
                    if tc is not None:
                        tc[i] = classes[start+1:start+length]
                        class_counts.update(map(int,tc[i]))
                np.save(shard/'tokens.npy',inputs)
                np.save(shard/'targets.npy',targets)
                if tc is not None: np.save(shard/'target_classes.npy',tc)
                with (shard/'records.jsonl').open('x') as f:
                    for row in rows:f.write(json.dumps(row,sort_keys=True)+'\n')
                files={p.name:sha(p) for p in sorted(shard.iterdir()) if p.is_file()}
                shards.append(dict(path=str(shard.relative_to(output)),N=n,S=len(rows),K=0,
                    files=files,supervised_targets=int(np.count_nonzero(targets>=0))))
        lengths=[n+1 for n,rows in groups.items() for _ in rows]
        pools[pool]=dict(**info,source_records=len(spans),unique_owners=len(owners) if owners else None,
            repeated_pack_entries_removed=repeats,source_tokens=len(tokens),input_positions=sum(lengths)-len(lengths),
            supervised_targets=total_targets,min_problem_tokens=min(lengths),median_problem_tokens=statistics.median(lengths),
            max_problem_tokens=max(lengths),problems_over_1024=sum(n>1024 for n in lengths),
            families=dict(families),target_class_counts=dict(class_counts),shards=shards)
        print(json.dumps({'pool':pool,'records':len(spans),'shards':len(shards),'supervised_targets':total_targets}),flush=True)
    history=root/'runs/stage1-reason-history-plan.num6igpe/manifest.json'
    pin(history)
    old_recipe=root/'build/stage1/quality_continuation_v1/manifest.json'
    pin(old_recipe)
    manifest=dict(format='tern-stage1-individual-whole-problems-v1',split='train',pools=pools,source_pins=pins,
        tokenizer_sha256=index['tokenizer_sha256'],frozen_gates=index['frozen_gates'],
        records=sum(p['source_records'] for p in pools.values()),
        source_token_positions=sum(p['source_tokens'] for p in pools.values()),
        supervised_targets=sum(p['supervised_targets'] for p in pools.values()),
        per_row='One full source problem; exact N=source_length-1; BOS retained; signed int64 targets with -1 masking.',
        attention_contract='Independent fresh context for every row. Same-length shards are storage, not concatenation or permission to share KV state.',
        packing=False,clipping=False,padding=False,repeated_filler=False,
        actor_scope='Causal actor contexts preserve owner/actor source identities and original target classes; this is not numeric latent-history capture.',
        reason_scope='Causal companion preserves reserved first-decision masks; separate latent supervision remains required.',
        history_plan=str(history),separate_first_decision_latent=index['separate_first_decision_latent'],
        later_history_aware_decisions_pending=index['later_history_aware_decisions_pending'],
        language_replay='Not repacked by this materializer; language schedule and per-record framing must be selected separately.',
        optimizer='No new settings selected and no optimizer instantiated; inspect carried state and effective step scaling before training.',
        checkpoint_source=str(root/'runs/stage1-local-native-20261108-v3/step_00896'),
        reference_inherited_optimizer=read(old_recipe)['inherited_optimizer'],
        training_started=False,native_schedule_built=False)
    write(output/'manifest.json',manifest)
    (output/'SEALED.sha256').write_text(sha(output/'manifest.json')+'\n')


def verify(output):
    manifest=read(output/'manifest.json')
    assert sha(output/'manifest.json') == (output/'SEALED.sha256').read_text().strip()
    for name,digest in manifest['source_pins'].items():assert sha(name)==digest,name
    verified=0
    total_targets=0
    for pool,info in manifest['pools'].items():
        source=np.memmap(info['tokens'],dtype='<u4',mode='r')
        mask=np.memmap(info['mask'],dtype='u1',mode='r')
        classes=np.memmap(info['target_classes'],dtype='u1',mode='r') if info['target_classes'] else None
        expected,_=unique_spans(info['span_index'])
        seen=set()
        for entry in info['shards']:
            folder=output/entry['path']
            for name,digest in entry['files'].items():assert sha(folder/name)==digest
            inputs=np.load(folder/'tokens.npy',mmap_mode='r')
            targets=np.load(folder/'targets.npy',mmap_mode='r')
            assert inputs.dtype==np.dtype('<i8') and targets.dtype==np.dtype('<i8')
            assert inputs.shape==(entry['S'],entry['N']) and targets.shape==(entry['S'],1,entry['N'])
            tc=np.load(folder/'target_classes.npy',mmap_mode='r') if classes is not None else None
            rows=[json.loads(line) for line in (folder/'records.jsonl').open()]
            assert len(rows)==entry['S']
            for i,row in enumerate(rows):
                start=row['source_offset'];length=row['source_length']
                assert start not in seen and expected[start]==(length,row['canonical_document_sha256'])
                seen.add(start)
                assert entry['N']==length-1 and row['index']==i and row['split']=='train'
                # Independent comparisons against original spans, not the writer's helper.
                assert np.array_equal(inputs[i],source[start:start+length-1])
                expected_mask=mask[start+1:start+length].astype(bool)
                assert np.array_equal(targets[i,0]>=0,expected_mask)
                assert np.all(targets[i,0][~expected_mask]==-1)
                assert np.array_equal(targets[i,0][expected_mask],source[start+1:start+length][expected_mask])
                assert inputs[i,0]==0 and row['last_source_token']==int(source[start+length-1])
                if tc is not None:assert np.array_equal(tc[i],classes[start+1:start+length])
                verified+=1;total_targets+=int(expected_mask.sum())
        assert seen==set(expected)
    assert verified==manifest['records'] and total_targets==manifest['supervised_targets']
    receipt=dict(manifest_sha256=sha(output/'manifest.json'),verified_records=verified,
        verified_supervised_targets=total_targets,all_rows_match_whole_source_spans=True,
        no_context_crosses_a_problem_boundary=True,all_masks_preserved=True,
        original_actor_target_classes_preserved=True,packing=False,clipping=False,padding=False,
        training_started=False,scope='CPU exact data verification; does not certify an optimizer schedule or learned capability')
    write(output/'verification.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['build','verify'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--index',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='build':
        assert args.index is not None
        build(args.root.resolve(),args.index.resolve(),args.out.resolve())
    else:verify(args.out.resolve())
