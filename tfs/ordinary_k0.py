"""Independent reference/metadata glue for native ordinary K0 production.

This module never produces training arrays. The Tern writer reads raw documents,
derives masks/origins, selects windows and emits arrays. An audit is evidence for
an independent gate to pin, not an authorization or trusted admission itself.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .skill_data_contract import document_sha256

SLOTS = ('tokens.npy', 'targets.npy', 'ledger.npy', 'initial_z.npy',
         'sft_metadata.jsonl', 'sft_manifest.json', 'phase_metadata.jsonl', 'phase_manifest.json')
FIVE = ('renderer_sha256', 'tokenizer_sha256', 'package_sha256', 'runtime_sha256', 'operator_sha256')
PROFILE_KEYS = {'version', 'kind', *FIVE, 'latent_think_id'}
DECODER_KEYS = {'query_levels', 'rope_int', 'trained_T0', 'yarn_length', 'probability_bits', 'KVQ'}
MANIFEST_KEYS = {'version', 'kind', 'split', 'class', 'N', 'K', 'S', 'D', 'V', 'state_encoding',
                 *FIVE, 'source_sha256', 'certified_zero_history', 'successful_latent_steps',
                 'latent_think_id', 'decoder_profile'}
ROW_KEYS = {'index', 'document_id', 'document_sha256', 'span', 'origin', 'mask', 'successful_latent_steps', 'initial_state'}
DOC_KEYS = {'document_id', 'document_sha256', 'token_offset', 'length', 'question_offset',
            'question_length', 'body_offset', 'body_length'}
SOURCE_PINS = {'native-skill-v1':'50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff',
               'assistant-replay-v1':'6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921'}
BASELINE = {'package_sha256':'4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6',
            'runtime_sha256':'7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76',
            'operator_sha256':'4ba50f2c770026d762997af8a71bfff759af77f8a3871f2b60e54467117be25f',
            'tokenizer_sha256':'010108602544f60adcd8ae2fad24fa3a62d4770ca588f54b5acb3f6c50527077'}
DECODER = dict(query_levels=4, rope_int=1, trained_T0=1024, yarn_length=8192, probability_bits=15, KVQ=4)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate metadata key: ' + key)
        obj[key] = value
    return obj


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_object)


def _keys(obj, keys):
    if set(obj) != set(keys):
        raise ValueError('metadata keys differ')


def _digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('malformed digest')


def content_pin(path, kind, state='implicit_zero'):
    """Independent implementation of the exact frozen321 eight-slot domain."""
    path = Path(path)
    lines = [f'phase-mixed-bucket-v1\nclass:{kind}\nstate_encoding:{state}\n']
    for name in SLOTS:
        p = path / name
        if not p.exists():
            lines.append(name + ':absent\n')
            continue
        if p.stat().st_size > 8388608:
            raise ValueError('bucket file exceeds frozen bound')
        dtype, shape = 'utf8', '-'
        if name.endswith('.npy'):
            a = np.load(p, mmap_mode='r', allow_pickle=False)
            dtype, shape = a.dtype.str, json.dumps(list(a.shape))
        lines.append(f'{name}:{dtype}:{shape}:{p.stat().st_size}:{sha(p)}\n')
    return hashlib.sha256(''.join(lines).encode()).hexdigest()


def window_starts(length,n,recipe):
    """Independent recipe reference; end alignment never invents source tokens."""
    if not 1<=n<=512 or length<=1:raise ValueError('window bounds')
    if recipe=='whole-document-v1':
        if length!=n+1:raise ValueError('exact whole-document N differs')
        return [0]
    if recipe not in ('grid-only-v1','grid-and-end-v1'):raise ValueError('unsupported window recipe')
    starts=list(range(0,length-n,n))
    if recipe=='grid-and-end-v1' and starts and starts[-1]!=length-1-n:starts.append(length-1-n)
    return starts


def _assistant_origins(ids):
    """Independent strict role traversal, compared also with phase0's mask."""
    from phase0.sft_data import chat_mask
    if ids[-1] != 0 or np.count_nonzero(ids == 0) != 1 or np.max(ids) >= 177147:
        raise ValueError('original assistant document framing differs')
    state = previous = count = users = 0
    origins = ['prompt'] * len(ids)
    for at, token in enumerate(ids[:-1]):
        token = int(token)
        if token in (1, 2, 3):
            if state or (token == 1 and previous) or (token == 2 and previous == 2) or (token == 3 and previous != 2):
                raise ValueError('invalid original role transitions')
            state, count = token, 0
            users += token == 2
        elif token == 4:
            if not state or (state in (2, 3) and not count):
                raise ValueError('invalid original role terminator')
            if state == 3:
                origins[at] = 'policy'
            previous, state = state, 0
        else:
            if not state:
                raise ValueError('original content without role')
            count += 1
            if state == 3:
                origins[at] = 'policy'
    if state or previous != 3 or not users or 'policy' not in origins:
        raise ValueError('incomplete original conversation')
    expected = np.array([x == 'policy' for x in origins], np.uint8)
    np.testing.assert_array_equal(expected, chat_mask(ids))
    return origins, expected


def source_document(plan, desc, questions=None, body=None):
    """Read the entire original document, never an output's claimed last token."""
    _keys(desc, DOC_KEYS | ({'first_window','window_count'} if plan['version']==2 else set()))
    source = plan['source']
    off, length = desc['token_offset'], desc['length']
    if off < 0 or not 1 < length <= 65536:
        raise ValueError('document span bounds')
    with Path(source['tokens_path']).open('rb') as stream:
        stream.seek(4 * off)
        ids = np.frombuffer(stream.read(4 * length), '<u4').astype(np.int64)
    with Path(source['mask_path']).open('rb') as stream:
        stream.seek(off)
        mask = np.frombuffer(stream.read(length), np.uint8)
    if len(ids) != length or len(mask) != length or np.any(ids >= plan['V']) or plan['profile']['latent_think_id'] in ids:
        raise ValueError('source bounds/vocabulary/whole-document THINK')
    digest = document_sha256(ids, source['framing'])
    if digest != desc['document_sha256']:
        raise ValueError('source whole-document identity differs')
    recipe = source['recipe']
    if recipe == 'native-skill-v1':
        if plan['class'] != 'skill_sft' or source['framing'] != 'chat-v1-bos':
            raise ValueError('native recipe profile differs')
        q, nq, b, nb = (desc[k] for k in ('question_offset', 'question_length', 'body_offset', 'body_length'))
        if q < 0 or nq < 1 or b < 0 or nb < 1 or q+nq > len(questions) or b+nb > len(body):
            raise ValueError('verified native source bounds')
        section = body[b:b+nb]
        expected = np.r_[0, 2, questions[q:q+nq], 4, 3, section[:, 0]]
        np.testing.assert_array_equal(ids, expected)
        if ids[-1] != 4 or np.any(~np.isin(section[:, 1], (0, 1))) or np.any(section[:, 2] != 1):
            raise ValueError('native source framing/role/outer differs')
        expected_mask = np.r_[np.zeros(nq+4, np.uint8), section[:, 1] == 0].astype(np.uint8)
        np.testing.assert_array_equal(section[:, 3], expected_mask[nq+4:])
        origins = ['prompt'] * (nq+4) + ['policy' if role == 0 else 'tool' for role in section[:, 1]]
    elif recipe == 'assistant-replay-v1':
        if plan['class'] != 'language_sft' or source['framing'] != 'uint32-le-eot0-v1':
            raise ValueError('assistant recipe profile differs')
        origins, expected_mask = _assistant_origins(ids)
    else:
        raise ValueError('unsupported source recipe; general plaintext not admitted')
    np.testing.assert_array_equal(mask, expected_mask)
    return ids, mask, origins, digest


def audit(stage, bucket, *, expected_plan_sha256, expected_source_sha256, full_source_inventory=True):
    """Recompute independent producer evidence; caller must authenticate its inputs.

    Full source-file hashing is only for a leased real run or tiny fixtures.
    Disabling it produces selected-document-only diagnostic evidence, explicitly
    marked incomplete. Neither return value is a gate admission token/signature.
    """
    stage, bucket = Path(stage), Path(bucket)
    if sha(stage/'plan.json') != expected_plan_sha256:
        raise ValueError('externally expected plan differs')
    plan = read(stage/'plan.json'); source = plan['source']
    complete=plan['version']==2
    _keys(plan, {'version','kind','class','N','limit_records','D','V','profile','decoder_profile','source','documents','exclusions_sha256'} | ({'window_recipe'} if complete else set()))
    _keys(source, {'manifest_sha256','manifest_path','recipe','framing','tokens_path','mask_path','questions_path','body_path'})
    _keys(plan['profile'], PROFILE_KEYS); _keys(plan['decoder_profile'], DECODER_KEYS)
    if (plan['version'],plan['kind']) not in ((1,'ordinary-k0-source-plan'),(2,'ordinary-k0-complete-source-shard')) or plan['profile']['version'] != 1 or plan['profile']['kind'] != 'exact-phase-mixed-data-profile':
        raise ValueError('plan/profile version differs')
    if source['manifest_sha256'] != expected_source_sha256 or sha(source['manifest_path']) != expected_source_sha256:
        raise ValueError('externally expected source differs')
    if sha(stage/'excluded.txt') != plan['exclusions_sha256']:
        raise ValueError('exclusion inventory differs')
    exclusions = set((stage/'excluded.txt').read_text().split())
    for digest in [*exclusions, expected_plan_sha256, expected_source_sha256, *(plan['profile'][x] for x in FIVE)]:
        _digest(digest)
    if plan['decoder_profile']['probability_bits'] != 15:
        raise ValueError('Q15 decoder required')
    if not (1 <= plan['N'] <= 512 and 1 <= plan['limit_records'] and plan['limit_records']*plan['N']<=131072 and (complete or plan['limit_records']<=32) and plan['D'] > 0 and plan['V'] > 0
            and 0 <= plan['profile']['latent_think_id'] < plan['V'] and 1 <= len(plan['documents']) <= 4096):
        raise ValueError('bounded ordinary profile differs')
    questions = body = None
    if source['recipe'] == 'native-skill-v1':
        questions = np.load(source['questions_path'], mmap_mode='r', allow_pickle=False)
        body = np.load(source['body_path'], mmap_mode='r', allow_pickle=False)
    tokens = np.load(bucket/'tokens.npy', allow_pickle=False) if (bucket/'tokens.npy').exists() else np.empty((0,plan['N']),'<i8')
    targets = np.load(bucket/'targets.npy', allow_pickle=False) if (bucket/'targets.npy').exists() else np.empty((0,1,plan['N']),'<i8')
    rows = [json.loads(line, object_pairs_hook=_object) for line in (bucket/'sft_metadata.jsonl').read_text().splitlines()]
    witnesses = [json.loads(line, object_pairs_hook=_object) for line in (bucket/'producer_windows.jsonl').read_text().splitlines()]
    manifest = read(bucket/'sft_manifest.json') if (bucket/'sft_manifest.json').exists() else None
    if manifest is not None:_keys(manifest, MANIFEST_KEYS)
    n, maximum = plan['N'], plan['limit_records']
    expected_rows, expected_tokens, expected_targets, inventory = [], [], [], []
    seen = set(); documents = []; diagnostics = []; cells = masked = checked = skipped = tails = 0
    for desc in plan['documents']:
        if not complete and len(expected_rows) == maximum:
            break
        ids, mask, origins, digest = source_document(plan, desc, questions, body)
        if digest in seen or digest in exclusions:
            raise ValueError('whole-document duplicate/exclusion')
        seen.add(digest); documents.append(digest); checked += 1
        positions=window_starts(len(ids),n,plan['window_recipe'] if complete else 'grid-only-v1')
        first,count=(desc['first_window'],desc['window_count']) if complete else (0,len(positions))
        if first<0 or count<0 or first+count>len(positions):raise ValueError('complete window range differs')
        after = visited = 0; before_rows = len(expected_rows); before_skipped = skipped; before_masked = masked
        for start in positions[first:first+count]:
            if not complete and len(expected_rows)==maximum:break
            source_mask = mask[start+1:start+n+1]
            if np.any(source_mask):
                if len(expected_rows)>=maximum:raise ValueError('complete shard would truncate')
                index = len(expected_rows)
                record = dict(index=index, document_id=desc['document_id'], document_sha256=digest,
                              span=[start, start+n+1], origin=origins[start+1:start+n+1], mask=source_mask.tolist(),
                              successful_latent_steps=0, initial_state='zero')
                expected_rows.append(record); expected_tokens.append(ids[start:start+n])
                expected_targets.append(np.where(source_mask, ids[start+1:start+n+1], -1))
                expected_witness = dict(index=index, source_manifest_sha256=expected_source_sha256,
                                        source_document_offset=desc['token_offset'], document_length=len(ids),
                                        framing=source['framing'], recipe=source['recipe'], record=record)
                if index >= len(witnesses) or witnesses[index] != expected_witness:
                    raise ValueError('producer source-window witness differs')
                inventory.append(dict(index=index, document_sha256=digest, span=record['span'],
                                      raw_source_window_sha256=hashlib.sha256(ids[start:start+n+1].astype('<u4').tobytes()).hexdigest()))
                cells += n+1; masked += int(np.count_nonzero(source_mask == 0))
            else:
                skipped += 1
            after=start+n;visited+=1
        tails += max(0, len(ids)-after-1)
        diagnostics.append(dict(document_sha256=digest,length=len(ids),possible_windows=len(positions),
                                selected_windows=len(expected_rows)-before_rows,all_masked_windows=skipped-before_skipped,
                                masked_targets=masked-before_masked,
                                supervised_targets=(len(expected_rows)-before_rows)*n-(masked-before_masked),
                                unvisited_windows_after_record_limit=len(positions)-visited,
                                incomplete_window_remainder_tokens=(len(ids)-1)%n,
                                unprocessed_tail_tokens=max(0,len(ids)-after-1)))
    if (not complete and not expected_rows) or rows != expected_rows or len(witnesses) != len(rows):
        raise ValueError('metadata selection/target origins differ')
    np.testing.assert_array_equal(tokens, np.array(expected_tokens, dtype='<i8').reshape(-1,n))
    np.testing.assert_array_equal(targets, np.array(expected_targets, dtype='<i8').reshape(-1,1,n))
    if tokens.dtype != np.dtype('<i8') or targets.dtype != np.dtype('<i8'):
        raise ValueError('bucket dtype differs')
    expected_manifest = dict(version=1, kind='ordinary-zero-state-sft-bucket', split='train',
                             **{'class':plan['class']}, N=n, K=0, S=len(rows), D=plan['D'], V=plan['V'],
                             state_encoding='implicit_zero', **{k:plan['profile'][k] for k in FIVE},
                             source_sha256=expected_source_sha256, certified_zero_history=True, successful_latent_steps=0,
                             latent_think_id=plan['profile']['latent_think_id'], decoder_profile=plan['decoder_profile'])
    if expected_rows and manifest != expected_manifest:
        raise ValueError('frozen manifest differs')
    if not expected_rows and any((bucket/name).exists() for name in ('tokens.npy','targets.npy','sft_manifest.json','bucket.pin')):
        raise ValueError('empty source shard cannot masquerade as an admitted bucket')
    for name in ('ledger.npy', 'initial_z.npy', 'phase_metadata.jsonl', 'phase_manifest.json'):
        if (bucket/name).exists():
            raise ValueError('ordinary bucket has dense/actor state')
    pin = content_pin(bucket, plan['class']) if expected_rows else None
    if expected_rows and (bucket/'bucket.pin').read_text() != pin+'\n':
        raise ValueError('native bucket pin differs')
    native = read(bucket/'producer_summary.json')
    if (native['S'], native['documents_checked'], native['all_masked_windows_skipped'], native['unwindowed_tail_tokens']) != (len(rows), checked, skipped, tails):
        raise ValueError('native producer coverage counters differ')
    return dict(version=1, kind='verified-ordinary-k0-producer-audit', authority='independent-gate-must-pin-receipt-and-verifier',
                trusted_admission=False, plan_sha256=expected_plan_sha256, source_manifest_sha256=expected_source_sha256,
                profile=plan['profile'], decoder_profile=plan['decoder_profile'], source_recipe=source['recipe'],
                source_framing=source['framing'], full_source_inventory=full_source_inventory,
                source_files={k:sha(source[k]) for k in
                    (('manifest_path','tokens_path','mask_path','questions_path','body_path') if full_source_inventory else ('manifest_path',)) if source[k]},
                source_documents=documents, document_diagnostics=diagnostics, exclusion_inventory_sha256=plan['exclusions_sha256'],
                output_bucket_pin=pin, output_inventory={p.name:sha(p) for p in sorted(bucket.iterdir()) if p.is_file()},
                window_inventory=inventory, windows=len(rows), source_window_cells_checked=cells,
                supervised_targets=int(np.count_nonzero(targets >= 0)), masked_targets=masked,
                complete_document_history='static-source-recipe-no-runtime-or-latent-transition', successful_latent_steps=0,
                no_added_think_entire_checked_documents=True, verifier_source_sha256=sha(Path(__file__)),
                native_source_sha256=sha(Path(__file__).parents[1]/'examples/build_ordinary_k0.tern'),
                format_source_sha256=sha(Path(__file__).parents[1]/'examples/ordinary_k0_format.tern'),
                independent_reference_inventory={name:sha(Path(__file__).parents[1]/name) for name in
                    ('tfs/skill_data_contract.py','phase0/sft_data.py','ternary/tokens.py','docs/canonical_document_hash_v1.json',
                     'tests/fixtures/phase_mixed_bucket_v1_golden.json')},
                limits=['source authenticity needs independently pinned original manifests/inventories',
                        'no model/actor/latent rollout certification', 'general plaintext disabled under this chat-renderer profile'])


def prepare(recipe, source_root, profile, decoder, out, *, n, records=1, documents=64):
    """Metadata-only staging; no token/mask/full source-file scan or hash.

    Document descriptors preserve source TRAIN order; native Tern independently
    accepts complete windows. Initial skills include N64/128, language N256/512.
    Producing the final source receipt still requires leased inventory validation.
    """
    if recipe not in SOURCE_PINS or not 1<=n<=512 or not 1 <= records <= 32 or not 1 <= documents <= 4096:
        raise ValueError('unsupported initial producer recipe/limits')
    source_root, out = Path(source_root).resolve(), Path(out)
    if out.exists():
        raise FileExistsError(out)
    capture_profile(profile,decoder)
    manifest_path = source_root/'manifest.json'
    if sha(manifest_path) != SOURCE_PINS[recipe]:
        raise ValueError('frozen source manifest differs')
    descriptors = []
    if recipe == 'native-skill-v1':
        root = source_root/'verified_records'
        index = np.load(root/'index.npy',mmap_mode='r',allow_pickle=False)
        offset = 0
        with (source_root/'documents.jsonl').open() as lineage:
            for source_index,line in enumerate(lineage):
                row = json.loads(line)
                if row['split'] != 'train':
                    continue
                split,q,nq,b,nb = map(int,index[source_index])
                if split != 0:
                    raise ValueError('TRAIN lineage/index mismatch')
                length = nq+4+nb
                descriptors.append(dict(document_id='native:'+row['document_sha256'],document_sha256=row['document_sha256'],
                                        token_offset=offset,length=length,question_offset=q,question_length=nq,body_offset=b,body_length=nb))
                offset += length
                if len(descriptors) == documents:
                    break
        token_path, mask_path = source_root/'train.bin', source_root/'train.mask.bin'
        questions, body = str(root/'questions.npy'), str(root/'body.npy')
        framing, kind = 'chat-v1-bos','skill_sft'
        exclusions = root/'excluded.txt'
    else:
        with (source_root/'accepted_documents.jsonl').open() as lineage:
            for line in lineage:
                row = json.loads(line); start,end = row['output_token_span']
                descriptors.append(dict(document_id='assistant:'+row['document_sha256'],document_sha256=row['document_sha256'],
                                        token_offset=start,length=end-start,question_offset=0,question_length=0,body_offset=0,body_length=0))
                if len(descriptors) == documents:
                    break
        token_path, mask_path = source_root/'corpus/train.bin', source_root/'corpus/train.mask.bin'
        questions = body = ''
        framing, kind = 'uint32-le-eot0-v1','language_sft'
        exclusions = source_root/'excluded_hashes.txt'
    if not descriptors:
        raise ValueError('no TRAIN document descriptors')
    out.mkdir(parents=True)
    (out/'excluded.txt').write_bytes(exclusions.read_bytes())
    plan = dict(version=1,kind='ordinary-k0-source-plan',**{'class':kind},N=n,limit_records=records,D=768,V=179334,
                profile=profile,decoder_profile=decoder,source=dict(manifest_sha256=SOURCE_PINS[recipe],manifest_path=str(manifest_path),
                recipe=recipe,framing=framing,tokens_path=str(token_path),mask_path=str(mask_path),questions_path=questions,body_path=body),
                documents=descriptors,exclusions_sha256=sha(out/'excluded.txt'))
    (out/'plan.json').write_text(json.dumps(plan,sort_keys=True,separators=(',',':'))+'\n')
    return sha(out/'plan.json')


def capture_profile(profile,decoder):
    """Metadata-only capture identity, shared by staging and the independent gate."""
    _keys(profile, PROFILE_KEYS); _keys(decoder, DECODER_KEYS)
    if profile['version'] != 1 or profile['kind'] != 'exact-phase-mixed-data-profile':
        raise ValueError('frozen mixed profile version differs')
    if any(profile[k] != v for k,v in BASELINE.items()) or profile['latent_think_id'] != 178363:
        raise ValueError('baseline capture/profile identity differs')
    if profile['renderer_sha256'] != sha(Path(__file__).parents[1]/'ternary/tokens.py'):
        raise ValueError('shared chat rendering reference differs')
    if decoder != DECODER:
        raise ValueError('actual source decoder profile differs')


def validate_parent_source(plan):
    """Leased full-source inventory checks against the sealed original recipes.

    This authenticates these two exact source layouts against already-pinned
    manifests; external admission must additionally authenticate the baseline
    package/profile and the receipt/verifier identity. It never opens model data.
    """
    source = plan['source']; recipe = source['recipe']
    capture_profile(plan['profile'],plan['decoder_profile'])
    if recipe not in SOURCE_PINS or sha(source['manifest_path']) != SOURCE_PINS[recipe]:
        raise ValueError('unrecognized source identity')
    root = Path(source['manifest_path']).parent
    manifest = read(source['manifest_path'])
    if source['manifest_sha256'] != SOURCE_PINS[recipe] or manifest['tokenizer_sha256'] != plan['profile']['tokenizer_sha256']:
        raise ValueError('source manifest/tokenizer binding differs')
    checks = {'manifest.json':SOURCE_PINS[recipe]}
    if recipe == 'native-skill-v1':
        original = manifest['provenance']
        expected_tokens,expected_mask = (manifest['splits']['train'][key] for key in ('tokens_sha256','mask_sha256'))
        inventory = root/'verified_records/inventory.tsv'
        checks['verified_records/inventory.tsv'] = original['verified_record_inventory_sha256']
        checks['documents.jsonl'] = original['documents_sha256']
        for relative,expected in checks.items():
            if sha(root/relative) != expected:
                raise ValueError('sealed native source auxiliary inventory differs: '+relative)
        entries = dict(line.split('\t') for line in inventory.read_text().splitlines())
        # The dataset provenance uses skill_manifest.digest(plan), not raw JSON
        # bytes. The immutable TSV separately binds the exact pretty-printed
        # plan passed to the original native producer. Authenticate BOTH.
        checks['plan.json'] = entries['plan.json']
        checks['verified_records/plan.json'] = entries['plan.json']
        for relative in ('plan.json','verified_records/plan.json'):
            if sha(root/relative) != entries['plan.json']:
                raise ValueError('sealed native raw plan inventory differs: '+relative)
        if sha(root/'verified_records/index.npy') != entries['index.npy']:
            raise ValueError('sealed native descriptor index differs')
        for field,name in [('questions_path','questions.npy'),('body_path','body.npy')]:
            if sha(source[field]) != entries[name]:
                raise ValueError('sealed native semantic source differs')
        original_plan = read(root/'plan.json')
        semantic_plan=hashlib.sha256(json.dumps(original_plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if semantic_plan != original['plan_sha256']:
            raise ValueError('sealed native semantic plan provenance differs')
        for actual,declared in [('package_sha256','package_binding_sha256'),('runtime_sha256','runtime_manifest_sha256'),
                                ('operator_sha256','profile_sha256'),('tokenizer_sha256','tokenizer_sha256')]:
            if original_plan[declared] != plan['profile'][actual]:
                raise ValueError('native source/profile differs')
        expected_exclusions = entries['excluded.txt']
        evaluation_pins = original_plan['evaluation_manifests']
        index = np.load(root/'verified_records/index.npy',mmap_mode='r',allow_pickle=False)
        membership = {}; annotations = {}; offset = 0
        with (root/'documents.jsonl').open() as lineage:
            for position,line in enumerate(lineage):
                row = json.loads(line)
                if row['split'] != 'train':
                    continue
                split,q,nq,b,nb = map(int,index[position])
                if split != 0:
                    raise ValueError('source lineage/index TRAIN mismatch')
                membership[(row['document_sha256'],offset)] = (nq+4+nb,q,nq,b,nb)
                annotations[(row['document_sha256'],offset)] = dict(family=row['family'],original_index=position)
                offset += nq+4+nb
    else:
        expected_tokens,expected_mask = manifest['train_sha256'],manifest['mask_sha256']
        checks['accepted_documents.jsonl'] = manifest['accepted_documents_sha256']
        checks['excluded_hashes.txt'] = manifest['excluded_hashes_sha256']
        for relative,expected in checks.items():
            if sha(root/relative) != expected:
                raise ValueError('sealed assistant source auxiliary inventory differs')
        expected_exclusions = manifest['excluded_hashes_sha256']
        evaluation_pins = {'retention_v3':manifest['retention_manifest_sha256']}
        membership = {}; annotations = {}
        with (root/'accepted_documents.jsonl').open() as lineage:
            for position,line in enumerate(lineage):
                row = json.loads(line); start,end = row['output_token_span']
                membership[(row['document_sha256'],start)] = (end-start,0,0,0,0)
                annotations[(row['document_sha256'],start)] = dict(family='assistant-replay-v1',original_index=position)
    if sha(source['tokens_path']) != expected_tokens or sha(source['mask_path']) != expected_mask:
        raise ValueError('sealed TRAIN token/mask bytes differ')
    if plan['exclusions_sha256'] != expected_exclusions:
        raise ValueError('source exclusion inventory differs')
    for desc in plan['documents']:
        identity = (desc['document_sha256'],desc['token_offset'])
        fields = tuple(desc[k] for k in ('length','question_offset','question_length','body_offset','body_length'))
        if identity not in membership or membership[identity] != fields:
            raise ValueError('descriptor is not an original whole TRAIN document')
    return dict(source_manifest_sha256=SOURCE_PINS[recipe],train_sha256=expected_tokens,mask_sha256=expected_mask,
                source_auxiliary_inventory=checks,evaluation_manifest_pins=evaluation_pins,
                original_train_document_count=manifest['splits']['train']['unique_documents'] if recipe=='native-skill-v1' else manifest['documents'],
                whole_train_document_membership_checked=len(plan['documents']),
                document_annotations=[dict(document_sha256=d['document_sha256'],token_offset=d['token_offset'],length=d['length'],
                                            **annotations[(d['document_sha256'],d['token_offset'])]) for d in plan['documents']],
                trust_scope='original source token/mask/lineage/exclusion bytes; independent gate still required')


def coverage(plan,receipt,parent):
    """Metadata report only. Never infer coverage from the tool catalogue size."""
    groups={}
    def group(name):
        if name not in groups:
            groups[name]=dict(prepared_documents=0,shorter_than_Nplus1=0,checked_documents=0,selected_documents=0,
                              windows=0,supervised_targets=0,masked_targets=0,all_masked_windows=0,
                              unvisited_windows_after_record_limit=0,incomplete_window_remainder_tokens=0,unprocessed_tail_tokens=0)
        return groups[name]
    lookup={row['document_sha256']:row['family'] for row in parent['document_annotations']}
    for row in parent['document_annotations']:
        g=group(row['family']);g['prepared_documents']+=1;g['shorter_than_Nplus1']+=int(row['length']<plan['N']+1)
    for row in receipt['document_diagnostics']:
        g=group(lookup[row['document_sha256']]);g['checked_documents']+=1;g['selected_documents']+=int(row['selected_windows']>0)
        for key in ('supervised_targets','masked_targets','all_masked_windows','unvisited_windows_after_record_limit','incomplete_window_remainder_tokens','unprocessed_tail_tokens'):
            g[key]+=row[key]
    # Target roles come from the independently reconstructed rows, whose raw
    # metadata bytes are already inventoried by the audit.
    by_document={row['document_sha256']:row['selected_windows'] for row in receipt['document_diagnostics']}
    for digest,count in by_document.items():group(lookup[digest])['windows']+=count
    return dict(scope='only prepared TRAIN descriptors and actually checked/emitted source windows',families=groups,
                total_windows=receipt['windows'],total_supervised_targets=receipt['supervised_targets'],
                total_masked_targets=receipt['masked_targets'],catalogue_wide_coverage=False)
