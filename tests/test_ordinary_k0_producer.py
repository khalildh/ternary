"""Small source fixtures only; no compiler, model, or trusted source admission."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tfs.ordinary_k0 import audit, content_pin, coverage, sha, validate_parent_source
from tfs.skill_data_contract import document_sha256

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path, recipe='native-skill-v1', *, think_suffix=False):
    source = tmp_path/'source'; source.mkdir()
    stage = tmp_path/'stage'; stage.mkdir()
    if recipe == 'native-skill-v1':
        question = [50, 51]
        body_ids = [600, 88, *range(70, 87), 4]
        body = [[token, int(i in (1, 7)), 1, int(i not in (1, 7))] for i, token in enumerate(body_ids)]
        ids = [0, 2, *question, 4, 3, *body_ids]
        mask = [0]*6 + [row[3] for row in body]
        np.save(source/'questions.npy', np.array(question, np.int64))
        np.save(source/'body.npy', np.array(body, np.int64))
        framing, kind = 'chat-v1-bos', 'skill_sft'
    else:
        question, body = [], []
        ids = [2, *([50]*12), 4, 3, *([80]*12), 4, 0]
        mask = [0]*15 + [1]*13 + [0]
        framing, kind = 'uint32-le-eot0-v1', 'language_sft'
    if think_suffix:
        ids[-2] = 178363
        if body:
            body[-2][0] = 178363
            np.save(source/'body.npy', np.array(body, np.int64))
    np.array(ids, '<u4').tofile(source/'tokens.bin')
    np.array(mask, np.uint8).tofile(source/'mask.bin')
    (source/'manifest.json').write_text('{"synthetic_fixture_not_admitted":true}\n')
    (stage/'excluded.txt').write_text('')
    desc = dict(document_id='fixture0', document_sha256=document_sha256(np.array(ids), framing),
                token_offset=0, length=len(ids), question_offset=0, question_length=len(question),
                body_offset=0, body_length=len(body))
    plan = dict(version=1, kind='ordinary-k0-source-plan', **{'class':kind}, N=8, limit_records=3, D=768, V=179334,
                profile=dict(version=1, kind='exact-phase-mixed-data-profile',
                             **{k:letter*64 for k,letter in zip(('renderer_sha256','tokenizer_sha256','package_sha256','runtime_sha256','operator_sha256'),'abcde')},
                             latent_think_id=178363),
                decoder_profile=dict(query_levels=4, rope_int=1, trained_T0=1024, yarn_length=8192, probability_bits=15, KVQ=4),
                source=dict(manifest_sha256=sha(source/'manifest.json'), manifest_path=str(source/'manifest.json'),
                            recipe=recipe, framing=framing, tokens_path=str(source/'tokens.bin'), mask_path=str(source/'mask.bin'),
                            questions_path=str(source/'questions.npy') if body else '', body_path=str(source/'body.npy') if body else ''),
                documents=[desc], exclusions_sha256=sha(stage/'excluded.txt'))
    save_plan(stage, plan)
    return stage, plan, ids


def save_plan(stage, plan):
    (stage/'plan.json').write_text(json.dumps(plan, sort_keys=True, separators=(',', ':'))+'\n')


def run(stage, out):
    return subprocess.run([sys.executable, '-m', 'tern', str(ROOT/'examples/build_ordinary_k0.tern'),
                           str(stage), str(out), sha(stage/'plan.json')],
                          cwd=ROOT, env={**os.environ, 'TERN_PATH':str(ROOT/'examples'), 'TERN_NO_GPU':'1', 'TERN_DEVICE':'cpu'},
                          capture_output=True, text=True, timeout=20)


@pytest.mark.parametrize('recipe', ['native-skill-v1', 'assistant-replay-v1'])
def test_native_source_windows_match_every_independent_target_and_origin(tmp_path, recipe):
    stage, plan, ids = fixture(tmp_path, recipe)
    out = tmp_path/'bucket'
    result = run(stage, out)
    assert result.returncode == 0, result.stdout+result.stderr
    receipt = audit(stage, out, expected_plan_sha256=sha(stage/'plan.json'),
                    expected_source_sha256=plan['source']['manifest_sha256'])
    assert receipt['trusted_admission'] is False and receipt['windows'] > 0
    assert receipt['source_window_cells_checked'] == 9*receipt['windows']
    rows = [json.loads(row) for row in (out/'sft_metadata.jsonl').read_text().splitlines()]
    for row in rows:
        assert row['span'][1]-row['span'][0] == 9
        assert sum(row['mask']) > 0 and all((o == 'policy') == bool(m) for o,m in zip(row['origin'],row['mask']))
    if recipe == 'native-skill-v1':
        assert any('tool' in row['origin'] for row in rows)
        assert np.load(out/'tokens.npy').shape == (3,8)
    else:
        assert json.loads((out/'producer_summary.json').read_text())['all_masked_windows_skipped'] == 1
        assert np.load(out/'tokens.npy').shape == (2,8)
    # The native321 structural check cannot prove this last target; the source audit does.
    target = np.load(out/'targets.npy'); target[0,0,-1] += 1; np.save(out/'targets.npy', target)
    with pytest.raises(AssertionError):
        audit(stage, out, expected_plan_sha256=sha(stage/'plan.json'), expected_source_sha256=plan['source']['manifest_sha256'])


@pytest.mark.parametrize('mutation', ['whole_document_think','wrong_mask','excluded','plaintext','duplicate','false_origin'])
def test_native_producer_rejects_source_controls_before_claiming_evidence(tmp_path, mutation):
    stage, plan, ids = fixture(tmp_path, think_suffix=mutation=='whole_document_think')
    if mutation == 'wrong_mask':
        mask = np.fromfile(plan['source']['mask_path'],np.uint8); mask[7] = 1; mask.tofile(plan['source']['mask_path'])
    elif mutation == 'excluded':
        (stage/'excluded.txt').write_text(plan['documents'][0]['document_sha256']+'\n')
        plan['exclusions_sha256'] = sha(stage/'excluded.txt')
    elif mutation == 'plaintext':
        plan['source']['recipe'] = 'general-pretrain-v1'
    elif mutation == 'duplicate':
        plan['limit_records'] = 4; plan['documents'] *= 2
    elif mutation == 'false_origin':
        body = np.load(plan['source']['body_path']); body[1,1] = 0; np.save(plan['source']['body_path'],body)
    save_plan(stage, plan)
    result = run(stage, tmp_path/'bad')
    assert result.returncode != 0, result.stdout+result.stderr
    assert not (tmp_path/'bad/bucket.pin').exists()


def test_frozen321_golden_pin_matches_lightweight_native_format(tmp_path):
    golden = json.loads((ROOT/'tests/fixtures/phase_mixed_bucket_v1_golden.json').read_text())
    for name, row in golden['files'].items():
        (tmp_path/name).write_bytes(bytes.fromhex(row['bytes_hex']))
    expected = '82e81ac0ca0bd53b6d1dc856fdd450056e82f8a23e7474ec14f27dfdcf4930a0'
    assert content_pin(tmp_path, 'language_sft') == expected
    result = subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/ordinary_k0_pin_probe.tern'),
                             str(tmp_path),'language_sft','implicit_zero'],cwd=ROOT,
                            env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_NO_GPU':'1'},
                            capture_output=True,text=True,timeout=10)
    assert result.returncode == 0, result.stdout+result.stderr
    assert result.stdout.strip() == expected


def test_selected_diagnostic_does_not_hash_full_source_or_claim_inventory(tmp_path,monkeypatch):
    import tfs.ordinary_k0 as ref
    stage,plan,_ = fixture(tmp_path,'assistant-replay-v1')
    out=tmp_path/'bucket';result=run(stage,out)
    assert result.returncode == 0,result.stdout+result.stderr
    original=ref.sha
    forbidden={plan['source']['tokens_path'],plan['source']['mask_path']}
    def watched(path):
        assert str(path) not in forbidden,'diagnostic must not hash whole source'
        return original(path)
    monkeypatch.setattr(ref,'sha',watched)
    receipt=ref.audit(stage,out,expected_plan_sha256=sha(stage/'plan.json'),
                      expected_source_sha256=plan['source']['manifest_sha256'],full_source_inventory=False)
    assert receipt['full_source_inventory'] is False
    assert set(receipt['source_files']) == {'manifest_path'}
    assert receipt['trusted_admission'] is False


def test_parent_reference_checks_whole_train_membership_and_original_byte_pins(tmp_path,monkeypatch):
    # Replace the allowlisted SOURCE_PINS only inside this synthetic reference
    # fixture. These bytes never become an eligible real source or admission.
    import tfs.ordinary_k0 as ref
    stage,plan,_=fixture(tmp_path,'assistant-replay-v1')
    plan['profile'].update(ref.BASELINE)
    plan['profile']['renderer_sha256']=sha(ROOT/'ternary/tokens.py')
    source=plan['source'];root=Path(source['manifest_path']).parent
    row=dict(document_sha256=plan['documents'][0]['document_sha256'],output_token_span=[0,plan['documents'][0]['length']])
    (root/'accepted_documents.jsonl').write_text(json.dumps(row)+'\n')
    (root/'excluded_hashes.txt').write_text('')
    manifest=dict(documents=1,tokenizer_sha256=plan['profile']['tokenizer_sha256'],train_sha256=sha(source['tokens_path']),
                  mask_sha256=sha(source['mask_path']),accepted_documents_sha256=sha(root/'accepted_documents.jsonl'),
                  excluded_hashes_sha256=sha(root/'excluded_hashes.txt'),retention_manifest_sha256='f'*64)
    (root/'manifest.json').write_text(json.dumps(manifest)+'\n')
    source['manifest_sha256']=sha(root/'manifest.json')
    monkeypatch.setitem(ref.SOURCE_PINS,'assistant-replay-v1',source['manifest_sha256'])
    proof=validate_parent_source(plan)
    assert proof['whole_train_document_membership_checked'] == 1
    plan['documents'][0]['length']-=1
    with pytest.raises(ValueError,match='original whole TRAIN'):
        validate_parent_source(plan)
    plan['documents'][0]['length']+=1
    ids=np.fromfile(source['tokens_path'],'<u4');ids[1]+=1;ids.tofile(source['tokens_path'])
    with pytest.raises(ValueError,match='TRAIN token/mask'):
        validate_parent_source(plan)


def test_native_parent_membership_and_family_target_tail_counts(tmp_path,monkeypatch):
    import tfs.ordinary_k0 as ref
    stage,plan,_=fixture(tmp_path)
    plan['profile'].update(ref.BASELINE)
    plan['profile']['renderer_sha256']=sha(ROOT/'ternary/tokens.py')
    source=plan['source'];root=Path(source['manifest_path']).parent
    records=root/'verified_records';records.mkdir()
    desc=plan['documents'][0]
    np.save(records/'index.npy',np.array([[0,0,desc['question_length'],0,desc['body_length']]],np.int64))
    for name in ('questions.npy','body.npy'):(records/name).write_bytes((root/name).read_bytes())
    (records/'excluded.txt').write_text('')
    original_plan=dict(package_binding_sha256=plan['profile']['package_sha256'],
        runtime_manifest_sha256=plan['profile']['runtime_sha256'],profile_sha256=plan['profile']['operator_sha256'],
        tokenizer_sha256=plan['profile']['tokenizer_sha256'],evaluation_manifests={'fixture':'f'*64})
    # Deliberately pretty/noncanonical raw JSON: semantic and byte identities
    # must differ and BOTH must be authenticated by the source auditor.
    (root/'plan.json').write_text(json.dumps(original_plan,indent=3)+'\n')
    (records/'plan.json').write_bytes((root/'plan.json').read_bytes())
    (records/'inventory.tsv').write_text(''.join(p.name+'\t'+sha(p)+'\n' for p in sorted(records.iterdir())))
    semantic_plan=hashlib.sha256(json.dumps(original_plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert semantic_plan != sha(root/'plan.json')
    (root/'documents.jsonl').write_text(json.dumps(dict(document_sha256=desc['document_sha256'],split='train',family='fixture.native'))+'\n')
    manifest=dict(tokenizer_sha256=plan['profile']['tokenizer_sha256'],splits={'train':dict(unique_documents=1,tokens_sha256=sha(source['tokens_path']),mask_sha256=sha(source['mask_path']))},
                  provenance=dict(plan_sha256=semantic_plan,documents_sha256=sha(root/'documents.jsonl'),
                                  verified_record_inventory_sha256=sha(records/'inventory.tsv')))
    (root/'manifest.json').write_text(json.dumps(manifest)+'\n')
    source['manifest_sha256']=sha(root/'manifest.json')
    monkeypatch.setitem(ref.SOURCE_PINS,'native-skill-v1',source['manifest_sha256'])
    parent=validate_parent_source(plan)
    save_plan(stage,plan)
    out=tmp_path/'bucket';result=run(stage,out)
    assert result.returncode == 0,result.stdout+result.stderr
    receipt=audit(stage,out,expected_plan_sha256=sha(stage/'plan.json'),expected_source_sha256=source['manifest_sha256'])
    counts=coverage(plan,receipt,parent)['families']['fixture.native']
    assert counts['windows'] == receipt['windows'] == 3
    assert counts['supervised_targets'] == receipt['supervised_targets']
    assert counts['masked_targets'] == receipt['masked_targets']
    assert counts['checked_documents'] == counts['selected_documents'] == counts['prepared_documents'] == 1
    assert counts['incomplete_window_remainder_tokens'] == (desc['length']-1)%plan['N']
    plan['documents'][0]['body_offset']=1
    with pytest.raises(ValueError,match='original whole TRAIN'):
        validate_parent_source(plan)
    plan['documents'][0]['body_offset']=0
    (root/'plan.json').write_text(json.dumps(original_plan,separators=(',',':'))+'\n')
    with pytest.raises(ValueError,match='raw plan inventory'):
        validate_parent_source(plan)
    (root/'plan.json').write_bytes((records/'plan.json').read_bytes())
    manifest['provenance']['plan_sha256']='0'*64
    (root/'manifest.json').write_text(json.dumps(manifest)+'\n')
    source['manifest_sha256']=sha(root/'manifest.json')
    monkeypatch.setitem(ref.SOURCE_PINS,'native-skill-v1',source['manifest_sha256'])
    with pytest.raises(ValueError,match='semantic plan provenance'):
        validate_parent_source(plan)
