"""Build independently circuit-verified, whole-problem TRAIN contrasts.

A pair shares the complete first invocation and forced response, but one user
asks for a final answer and the other requests a dependent calculator call.
No TEST tapes, questions, answers or generation outputs are opened. Existing
provenance ledgers supply opaque document/argument/family exclusion hashes.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from ternary.tokens import Tokenizer
from tfs.native_cases import Factory, Case
from tfs.native_corpus import leaf_arguments
from tfs.native_trace import Description
from tfs.native_trace_verify import Verifier
from tfs.session2 import layouts
from tfs.skill_data_contract import document_sha256
from tfs.skill_manifest import digest
from tfs import task_fuzz as F

OPS = ('sort', 'desc', 'uniq', 'rev', 'min', 'max', 'kth', 'count')
SEED = 2026110901


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def exclusions(root):
    docs, args, leaves, families = set(), set(), set(), set()
    pins = {}
    # Only the opaque provenance fields are consumed; no heldout task arguments,
    # verification traces or question/answer content are inspected.
    for name in ('native_corpus_250k_v1', 'native_corpus_pilot_v3'):
        folder = root/'build/stage1'/name
        m = read(folder/'manifest.json')
        p = folder/'documents.jsonl'
        assert sha(p) == m['provenance']['documents_sha256']
        pins[str(p)] = sha(p)
        pins[str(folder/'manifest.json')] = sha(folder/'manifest.json')
        for line in p.open():
            r = json.loads(line)
            q = r['provenance']
            docs.add(r['document_sha256'])
            args.add(q['argument_sha256'])
            leaves.update(q['leaf_argument_sha256s'])
            if r['split'] != 'train' and q['split_axis'] == 'dag':
                families.add(q['family_sha256'])
    folder = root/'build/stage1/full_skill_curriculum_v1'
    m = read(folder/'manifest.json')
    p = folder/'train.jsonl'
    assert sha(p) == m['provenance']['train_jsonl_sha256']
    pins[str(p)] = sha(p)
    for line in p.open():
        r = json.loads(line)
        docs.add(r['document_sha256']); args.add(r['id']); leaves.update(r['leaf_sha256'])
    for name in ('retention_v3', 'assistant_validation_v1'):
        p = root/'build/stage1'/name/'manifest.json'
        m = read(p); pins[str(p)] = sha(p)
        docs.update(m.get('retention_document_hashes', m.get('evaluation_document_hashes', [])))
    p = root/'build/fuzzer_policy_training/verified_250k/manifest.json'
    m = read(p); pins[str(p)] = sha(p)
    families.update(k for k, split in m['families'].items() if split != 'train')
    return docs, args, leaves, families, pins


def first_value(op, xs, arg):
    # Semantic oracle is independent of native protocol emission/replay.
    if op in ('sort', 'uniq', 'min'): return min(xs)
    if op in ('desc', 'max'): return max(xs)
    if op == 'rev': return xs[-1]
    if op == 'kth': return sorted(xs, reverse=True)[arg-1]
    if op == 'count': return xs.count(arg)
    raise ValueError(op)


def pair_cases(f, rng, op, index):
    xs = list(map(int, rng.integers(20, 1000, int(rng.integers(3, 9)))))
    xs[-1] = xs[0]  # Exercise repeat-sensitive operations.
    arg = int(rng.integers(1, len(xs)+1)) if op == 'kth' else xs[1] if op == 'count' else None
    first = f.sort(op, xs, arg)
    value = first_value(op, xs, arg)
    # Retain the existing fuzzer topology split; never move max->add or another
    # heldout topology into TRAIN. First-element projection extends list results.
    graph = dict(nodes=[dict(id='n0', skill='sort', op=op, args=[xs] + ([] if arg is None else [arg])),
                        dict(id='n1', skill='calc', op='add', args=[F.ref('n0'), 1])])
    second_op = None
    for candidate in ('add', 'mul', 'sub'):
        graph['nodes'][1]['op'] = candidate
        if F.split_of(graph) == 'train':
            second_op = candidate; break
    if second_op is None: raise ValueError('no TRAIN dependent operation for '+op)
    b = int(rng.integers(20, 1000)) if second_op != 'sub' else int(rng.integers(1, max(2, value+1)))
    graph['nodes'][1]['args'][1] = b
    second = f.calc(second_op, value, b)
    action = {'add': f'add {b} to', 'mul': f'multiply {b} by', 'sub': f'subtract {b} from'}[second_op]
    standalone = replace(first, question=first.question+' Give this result as your final answer without another tool call.')
    continuation = Case('sort.'+op+'->calc.'+second_op,
        first.question+f' Next, use the calculator to {action} the first number returned. Give that new result as your final answer.',
        second.answer, first.calls+second.calls,
        dict(first=first.arguments, next_op=second_op, next_operand=b, projection='first returned integer'))
    return standalone, continuation, graph


def first_segment(trace):
    c = trace.calls[0]
    return np.array([[r['token'], r['role'], r['outer']] for r in trace.rows[c['start']:c['terminal']+1]], dtype='<i8')


def build(root, out, per_op):
    assert not out.exists()
    docs, args, leaves, families, pins = exclusions(root)
    package = root/'build/stage1/local_native_prepared_v2/step_00224'
    m = read(package/'tools.json'); binding = m['native_runtime']; bundle = package/'native_session'
    catalog = root/'build/stage1/actor_registry_catalog_v1.json'
    d = Description(layouts(m), read(catalog), available=np.load(bundle/'available.npy'),
                    blocked_ranges=np.load(bundle/'blocked_ranges.npy'), fs_profile=bundle/'canonical_fs')
    tok = Tokenizer(package/'tokenizer.json'); f = Factory(d, tok)
    verifier = Verifier(bundle, binding['bundle_manifest_sha256'], calls=package/'native_calls',
                        calls_identity=binding['call_manifest_sha256'])
    for p in (Path(__file__).resolve(), package/'tools.json', package/'tokenizer.json', catalog,
              bundle/'manifest.json', package/'native_calls/manifest.json'):
        pins[str(p)] = sha(p)
    # Existing native/fuzzer heldout prompts use their original generator forms.
    # The new instruction suffixes cannot equal those forms; native leaf exclusion
    # additionally excludes identical first native input from all native splits.
    # Legacy PR289 literal operands are 0..19; every new list has values >=20.
    valid = read(root/'build/stage1/native_corpus_250k_eval_v1/valid.gold.json')
    valid_rows = valid['records'] if isinstance(valid, dict) and 'records' in valid else valid
    if isinstance(valid_rows, dict): raise ValueError('unknown VALID gold schema')
    valid_questions = {r['question'] for r in valid_rows}
    rng = np.random.default_rng(SEED)
    out.mkdir(parents=True)
    rows = []; groups = defaultdict(list); rejected = Counter(); seen = set(); used_first = set()
    started = time.monotonic()
    with (out/'train.jsonl').open('x') as ledger, (out/'train.bin').open('xb') as tf, (out/'train.mask.bin').open('xb') as mf:
        offset = 0
        for op in OPS:
            accepted = 0
            for attempt in range(per_op*200):
                a, b, graph = pair_cases(f, rng, op, accepted)
                first_hash = leaf_arguments(a, f)[0]
                pair_leaves = leaf_arguments(b, f)
                if first_hash in leaves or first_hash in used_first or any(h in leaves for h in pair_leaves):
                    rejected['existing_leaf'] += 1; continue
                family = F.family(graph)
                assert F.split_of(graph) == 'train' and family not in families
                ah = [digest(dict(family=c.family, arguments=c.arguments)) for c in (a,b)]
                if any(h in args for h in ah): rejected['existing_arguments'] += 1; continue
                if a.question in valid_questions or b.question in valid_questions:
                    rejected['valid_prompt'] += 1; continue
                traces = [c.trace(d, tok) for c in (a,b)]
                hashes = [document_sha256(t.ids, 'chat-v1-bos') for t in traces]
                if any(h in docs or h in seen for h in hashes): rejected['existing_document'] += 1; continue
                np.testing.assert_array_equal(first_segment(traces[0]), first_segment(traces[1]))
                reports = [verifier.verify(t) for t in traces]
                assert len(traces[0].calls) == 1 and len(traces[1].calls) == 2
                pair_id = f'{op}-{accepted:04d}'
                for variant, c, tr, report, dh, arg_hash in zip(('answer','continue'), (a,b), traces, reports, hashes, ah):
                    ids = np.array(tr.ids, dtype='<u4'); mask = np.array(tr.mask, dtype='u1')
                    assert ids[0] == 0 and ids[-1] == tok.tok.token_to_id('<|end|>')
                    assert not mask[0] and all(not mask[i] for i,r in enumerate(tr.rows) if r['role'] != 0)
                    boundary = tr.calls[0]['terminal']
                    # Token layout names vary; the actual canonical invocation is authoritative.
                    expected = 538 if variant == 'answer' else c.calls[1].tokens[0]
                    assert ids[boundary+1] == expected and mask[boundary+1] == 1
                    row = dict(id=dh, pair_id=pair_id, variant=variant, split='train', family=c.family,
                        graph_family_sha256=family, graph_split='train', graph=graph, projection='first returned integer',
                        seed=SEED, operation=op, prompt=c.question, prompt_sha256=hashlib.sha256(c.question.encode()).hexdigest(),
                        arguments=c.arguments, argument_sha256=arg_hash, leaf_sha256=leaf_arguments(c,f),
                        document_sha256=dh, first_call_reply_sha256=hashlib.sha256(first_segment(tr).tobytes()).hexdigest(),
                        first_reply_boundary=boundary, next_supervised_token=expected,
                        source_span=[offset,offset+len(ids)], N=len(ids)-1, verified=report)
                    ids.tofile(tf); mask.tofile(mf); offset += len(ids)
                    ledger.write(json.dumps(row, sort_keys=True)+'\n')
                    rows.append(row); groups[len(ids)-1].append((row, ids, mask)); seen.add(dh)
                used_first.add(first_hash); accepted += 1
                if accepted == per_op: break
            assert accepted == per_op, (op,accepted)
            print(json.dumps(dict(operation=op,pairs=accepted,seconds=round(time.monotonic()-started,2))),flush=True)
    shards = []; locations = {}
    for n, items in sorted(groups.items()):
        for part, start in enumerate(range(0,len(items),128)):
            batch = items[start:start+128]; folder = out/'native'/f'N{n:04d}_{part:03d}'; folder.mkdir(parents=True)
            x=np.array([v[1][:-1] for v in batch], dtype='<i8')
            y=np.array([np.where(v[2][1:],v[1][1:].astype('<i8'),-1) for v in batch],dtype='<i8')[:,None,:]
            np.save(folder/'tokens.npy',x); np.save(folder/'targets.npy',y)
            with (folder/'records.jsonl').open('x') as fmeta:
                for i,(r,ids,mask) in enumerate(batch):
                    fmeta.write(json.dumps(dict(r,index=i),sort_keys=True)+'\n')
                    locations[r['id']]=[len(shards),i]
            shards.append(dict(path=str(folder.relative_to(out)),N=n,S=len(batch),K=0,
                supervised_targets=int((y>=0).sum()),files={p.name:sha(p) for p in folder.iterdir()}))
    parent=read(root/'build/stage1/individual_problems_replay_v3/manifest.json')
    pools={p:dict(source_records=0,supervised_targets=0,shards=[]) for p in ('native','actors','browser','reason_causal','assistant','general')}
    pools['native']=dict(source_records=len(rows),supervised_targets=sum(s['supervised_targets'] for s in shards),shards=shards)
    manifest=dict(format='tern-stage1-individual-whole-problems-v2',split='train',pools=pools,
        records=len(rows),supervised_targets=pools['native']['supervised_targets'],packing=False,clipping=False,padding=False,repeated_filler=False,
        source_pins=pins,tokenizer_sha256=binding['tokenizer_sha256'],frozen_gates=parent['frozen_gates'],
        seed=SEED,pairs=len(rows)//2,per_operation_pairs=per_op,rejected=dict(rejected),
        raw_files={n:sha(out/n) for n in ('train.bin','train.mask.bin','train.jsonl')},
        exclusions=dict(documents=len(docs),argument_groups=len(args),leaves=len(leaves),heldout_families=len(families),
            test_content_opened=False,prompt_proof='New explicit instruction suffixes differ from pinned native/fuzzer generators; first native input disjoint from native provenance; PR289 literals 0..19 versus new lists20..999; direct VALID exact prompt check.',
            limitations='No semantic near-duplicate guarantee. Existing cross-split native metadata used only for opaque hashes. Extended list-to-first-integer projection recorded explicitly.'),
        independent_verification='All complete traces checked against normalized compiled int64 graphs, router, ownership, call ledger, admissibility and independent semantic oracle. Offline CPU check; not learned behavior or GPU certification.')
    write(out/'manifest.json',manifest); (out/'SEALED.sha256').write_text(sha(out/'manifest.json')+'\n')
    write(out/'locations.json',locations)
    verify(out)


def verify(out):
    m=read(out/'manifest.json'); assert sha(out/'manifest.json')==(out/'SEALED.sha256').read_text().strip()
    for p,h in m['source_pins'].items(): assert sha(p)==h
    for name,h in m['raw_files'].items(): assert sha(out/name)==h
    t=np.memmap(out/'train.bin',dtype='<u4',mode='r'); mask=np.memmap(out/'train.mask.bin',dtype='u1',mode='r')
    pairs=defaultdict(list); checked=0
    for s in m['pools']['native']['shards']:
        folder=out/s['path']
        for name,h in s['files'].items(): assert sha(folder/name)==h
        x=np.load(folder/'tokens.npy'); y=np.load(folder/'targets.npy')
        for i,line in enumerate((folder/'records.jsonl').open()):
            r=json.loads(line); a,b=r['source_span']; ids=t[a:b]; mm=mask[a:b]
            np.testing.assert_array_equal(x[i],ids[:-1]); np.testing.assert_array_equal(y[i,0],np.where(mm[1:],ids[1:].astype('<i8'),-1))
            assert document_sha256(ids,'chat-v1-bos')==r['document_sha256']
            k=r['first_reply_boundary']; assert y[i,0,k]==r['next_supervised_token']
            assert r['verified']['artifact_verified'] and r['verified']['call_ledger_verified']
            pairs[r['pair_id']].append(r); checked+=1
    for pair,rs in pairs.items():
        assert len(rs)==2 and {r['variant'] for r in rs}=={'answer','continue'}
        assert rs[0]['first_call_reply_sha256']==rs[1]['first_call_reply_sha256']
        assert rs[0]['prompt_sha256']!=rs[1]['prompt_sha256']
    assert checked==m['records']
    write(out/'verification.json',dict(passed=True,rows=checked,matched_pairs=len(pairs),raw_to_whole_row_all_cells_equal=True,
        all_complete_traces_compiled_verified=True,all_first_calls_and_replies_byte_equal=True,forced_reply_loss_mask_preserved=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--per-op',type=int,default=24)
    a=p.parse_args();build(a.root,a.out,a.per_op)
